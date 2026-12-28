"""GAN mini training: a few dozen CPU steps on a short Lorenz trajectory."""
import numpy as np
import pytest
import torch

from src.gan.training import fit_gan, fit_scaler, generate_samples, preprocess_data

LATENT_DIM = 16
SEQ_LEN = 32


def test_preprocess_scales_to_tanh_range_and_survives_constant_axis():
    t = np.linspace(0, 20, 500)
    flat = np.column_stack([np.sin(t), np.cos(t), np.zeros_like(t)])  # z constant, like the 2D maps
    segments = preprocess_data({'flat': flat}, seq_len=SEQ_LEN)
    assert torch.isfinite(segments).all()
    assert segments.min() >= -1 and segments.max() <= 1


def test_preprocess_does_not_window_across_trajectories():
    a = np.zeros((SEQ_LEN, 3))
    b = np.ones((SEQ_LEN, 3))
    segments = preprocess_data({'a': a, 'b': b}, seq_len=SEQ_LEN)
    assert len(segments) == 2
    assert all(len(torch.unique(s)) == 1 for s in segments)


@pytest.mark.slow
def test_gan_mini_training(lorenz_data):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    results = {'lorenz': lorenz_data[:1700]}  # 105 segments: 3 full batches of 32 + 9 left over

    generator, discriminator, history = fit_gan(
        results, latent_dim=LATENT_DIM, seq_len=SEQ_LEN, batch_size=32, num_epochs=12)

    loss_d, loss_g = np.array(history['loss_d']), np.array(history['loss_g'])
    assert len(loss_d) == len(loss_g) == 36
    assert np.isfinite(loss_d).all() and np.isfinite(loss_g).all()
    # The discriminator starts at chance (2 ln 2) and must end up better than that.
    assert np.ptp(loss_d) > 0.01
    assert loss_d[-5:].mean() < loss_d[:5].mean() < 2 * np.log(2) + 0.05

    samples = generate_samples(generator, LATENT_DIM, 10, torch.device('cpu'))
    assert samples.shape == (10 * SEQ_LEN, 3)
    assert np.isfinite(samples).all()
    assert not generator.training

    center, half_range = fit_scaler(results)
    restored = samples * half_range + center
    assert (restored >= results['lorenz'].min(axis=0) - 1e-6).all()
    assert (restored <= results['lorenz'].max(axis=0) + 1e-6).all()
