import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import Dict, Any, List, Tuple
import logging
from .models import create_models
from ..utils.visualization import plot_attractor, plot_phase_space, plot_time_series
from ..utils.svg_gcode import save_svg, generate_gcode
from ..utils.data_handling import save_data

logger = logging.getLogger(__name__)

def fit_scaler(results: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Per-axis (center, half_range) mapping the data onto [-1, 1], the range of the generator's tanh."""
    all_data = np.concatenate(list(results.values()), axis=0)
    lo, hi = all_data.min(axis=0), all_data.max(axis=0)
    half_range = (hi - lo) / 2
    half_range[half_range == 0] = 1.0
    return (hi + lo) / 2, half_range


def preprocess_data(results: Dict[str, np.ndarray], seq_len: int = 64) -> torch.Tensor:
    """Scale to [-1, 1] and window each trajectory into overlapping segments.

    Returns (num_segments, seq_len, 3) with stride seq_len // 2. Trajectories are
    windowed one by one so no segment straddles two different systems.
    """
    center, half_range = fit_scaler(results)
    stride = seq_len // 2
    segments = []
    for data in results.values():
        scaled = (data - center) / half_range
        for start in range(0, len(scaled) - seq_len + 1, stride):
            segments.append(scaled[start:start + seq_len])
    if not segments:
        raise ValueError(f"No trajectory is at least seq_len={seq_len} points long")

    logger.info(f"Created {len(segments)} trajectory segments of length {seq_len}")
    return torch.FloatTensor(np.array(segments))


def train_gan(generator: nn.Module, discriminator: nn.Module, dataloader: DataLoader,
              num_epochs: int, latent_dim: int, device: torch.device
              ) -> Tuple[nn.Module, nn.Module, Dict[str, List[float]]]:
    """Train the GAN. Returns (generator, discriminator, per-step loss history)."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer_G = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    history: Dict[str, List[float]] = {'loss_d': [], 'loss_g': []}

    generator.train()
    discriminator.train()
    logger.info(f"Starting GAN training for {num_epochs} epochs")

    for epoch in range(num_epochs):
        for batch in dataloader:
            real_data = batch[0].to(device)
            batch_size = real_data.size(0)

            optimizer_D.zero_grad()
            label = torch.full((batch_size,), 1, dtype=torch.float, device=device)
            errD_real = criterion(discriminator(real_data).view(-1), label)
            errD_real.backward()

            noise = torch.randn(batch_size, latent_dim, device=device)
            fake_data = generator(noise)
            label.fill_(0)
            errD_fake = criterion(discriminator(fake_data.detach()).view(-1), label)
            errD_fake.backward()
            optimizer_D.step()

            optimizer_G.zero_grad()
            label.fill_(1)
            errG = criterion(discriminator(fake_data).view(-1), label)
            errG.backward()
            optimizer_G.step()

            history['loss_d'].append((errD_real + errD_fake).item())
            history['loss_g'].append(errG.item())

        logger.info(f"[Epoch {epoch+1}/{num_epochs}] Loss_D: {history['loss_d'][-1]:.4f}, Loss_G: {history['loss_g'][-1]:.4f}")

    logger.info("GAN training completed")
    return generator, discriminator, history


def fit_gan(results: Dict[str, np.ndarray], latent_dim: int = 100, seq_len: int = 64,
            batch_size: int = 64, num_epochs: int = 50,
            device: torch.device = torch.device('cpu')
            ) -> Tuple[nn.Module, nn.Module, Dict[str, List[float]]]:
    """Trajectories in, trained (generator, discriminator, loss history) out. No file output."""
    segments = preprocess_data(results, seq_len=seq_len)
    batch_size = min(batch_size, len(segments))
    if batch_size < 2:
        raise ValueError("Need at least 2 trajectory segments to train (BatchNorm)")
    # drop_last: a trailing batch of one sample crashes BatchNorm in training mode
    dataloader = DataLoader(TensorDataset(segments), batch_size=batch_size, shuffle=True, drop_last=True)

    generator, discriminator = create_models(latent_dim, seq_len=seq_len)
    return train_gan(generator.to(device), discriminator.to(device), dataloader,
                     num_epochs=num_epochs, latent_dim=latent_dim, device=device)


def generate_samples(generator: nn.Module, latent_dim: int, num_samples: int, device: torch.device) -> np.ndarray:
    """Generate trajectory segments and concatenate them into a continuous trajectory."""
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_samples, latent_dim, device=device)
        generated_segments = generator(noise).cpu().numpy()  # (num_samples, seq_len, 3)
    return generated_segments.reshape(-1, 3)


def train_gan_on_results(results: Dict[str, np.ndarray], device: torch.device, config: Dict[str, Any], output_dir: str) -> None:
    """Train GAN on the simulation results and generate new data."""
    logger.info("Starting GAN training on simulation results")
    gan_params = config['gan_params']

    generator, _, _ = fit_gan(
        results,
        latent_dim=gan_params['latent_dim'],
        seq_len=gan_params.get('seq_len', 64),
        batch_size=gan_params['batch_size'],
        num_epochs=gan_params['num_epochs'],
        device=device,
    )

    # 32 segments: SVG/G-code export time grows quadratically with the point count
    generated_data = generate_samples(generator, gan_params['latent_dim'], 32, device)
    center, half_range = fit_scaler(results)
    denormalized_data = generated_data * half_range + center

    logger.info("Saving GAN-generated data visualizations")
    plot_attractor("gan_generated", denormalized_data, output_dir, smooth=True)
    plot_phase_space("gan_generated", denormalized_data, output_dir, smooth=True)
    plot_time_series("gan_generated", denormalized_data, output_dir, smooth=True)

    save_svg(denormalized_data[:, :2], "gan_generated_attractor", output_dir)
    generate_gcode(denormalized_data, "gan_generated_attractor", output_dir)

    logger.info(f"GAN-generated data saved in the '{output_dir}' folder")
