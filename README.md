# formCollapse

Strange attractor simulation studio. Generates artistic outputs from chaotic dynamical systems — 3D plots, phase portraits, SVG files, G-code for pen plotters, GAN-generated trajectories, and more.

```
     ____                     ______      ____
    / __/___  _________ ___  / ____/___  / / /___ _____  ________
   / /_/ __ \/ ___/ __ `__ \/ /   / __ \/ / / __ `/ __ \/ ___/ _ \
  / __/ /_/ / /  / / / / / / /___/ /_/ / / / /_/ / /_/ (__  )  __/
 /_/  \____/_/  /_/ /_/ /_/\____/\____/_/_/\__,_/ .___/____/\___/
                                                /_/
```

## Quick Start

```bash
uv sync                      # core dependencies + pytest
uv sync --group rl           # also gymnasium + stable-baselines3 (chaos control)

# Interactive mode (Rich CLI with menus)
python main.py

# Command-line mode
python main.py --attractor Lorenz --mode trajectory --preset
python main.py --attractor Lorenz --mode all --export both
python main.py --mode phase,timeseries --export svg
```

## Features

- **19 attractor systems**: 17 ODE systems (Lorenz, Aizawa, Rabinovich-Fabrikant, Chen, Halvorsen, Newton-Leipnik, Three-Scroll, Rossler, Anishchenko, Arnold, Burke-Shaw, Chen-Celikovsky, Finance, Qi-Chen, Rayleigh-Benard, TSUCS1, Liu-Chen) + 2 discrete maps (Henon, Ikeda)
- **9 visualization modes**: trajectory, phase, poincare, spectrum, bifurcation, timeseries, lyapunov, animation, all
- **Lyapunov exponent estimation**: Rosenstein nearest-neighbor method (proper MLE)
- **Attractor classification**: automatic detection of strange attractors, limit cycles, fixed points, divergent trajectories
- **Parameter sweep**: LHS-sampled sweeps with heatmap visualization (`--sweep N`)
- **Attractor discovery**: automated search for interesting parameter regimes (`--discover N`), ranked by a plot-quality score: `0.4*coverage + 0.2*lyapunov + 0.2*path_length + 0.2*(1 - overlap)` (voxel coverage, Lyapunov exponent, plottable xy path length, fraction of pen visits that retrace inked cells; each min-max normalised within the run)
- **3D projection controls**: elevation/azimuth angles or auto-optimized projection for plotter output
- **Plotter-quality export**: RDP simplification, pen-lift detection, feed rate control, canvas margins, TSP stroke reorder
- **Multi-attractor composition**: layer multiple attractors with transforms and tool changes (`--compose`)
- **Live preview**: Textual TUI with ASCII plots and real-time parameter exploration (`--live`)
- **Web gallery**: HTML gallery from all sessions with classification filtering (`--gallery`)
- **Session management**: timestamped output directories with `session.json` metadata
- **GAN training**: trajectory-segment generative model on attractor data; `fit_gan(results, ...)` in `src/gan/training.py` trains from a single call and returns the loss history
- **Chaos control (RL)**: Gymnasium environment `LorenzControlEnv` (`src/control/`) where an agent steers the Lorenz system with a small bounded force on dy/dt (default |force| <= 5, fixed-step RK4 between actions, random starts on the attractor). Tasks: `lobe` (stay on x > 0) and `fixed_point` (stay within 3 units of the unstable fixed point C+). Ships a do-nothing baseline, a proportional lobe-boundary controller, a saturated LQR-to-C+ controller, and PPO training/evaluation
- **Chaos control on other systems**: `ChaosControlEnv(system)` (`src/control/chaos_env.py`) runs the same task on `lorenz`, `chen` (stay on the x > 0 lobe) and `rossler` (stay near the unstable fixed point). The control interval and force limit are measured from an uncontrolled run, so the force stays a nudge on every system; add a system with one `SystemSpec` entry in `SYSTEMS`. `lqr_policy(env)` is the classical baseline
- **Plotter export of controlled chaos**: `python -m src.control.plot_export --system lorenz --models <folder with lorenz_hold.zip, lorenz_orbit.zip> --out plots --paper a4` writes one SVG in millimetres per rollout (free, hold, orbit) plus a triptych, with a PNG preview each. Black strokes are time on target and red are time off target, so a pipeline that splits by stroke colour gets two pen layers. Curves are spline-smoothed, and an ink cap (`--tip`, `--max-passes`) lifts the pen where the orbit would retrace the same line. `ChaosControlEnv(..., mode='orbit')` is the task that keeps the motion alive instead of parking on the fixed point
- **Drawing agent (experimental)**: `ChaosControlEnv(..., mode='draw')` has no target region. The paper is an ink grid (about 1 mm per cell on A4); the agent is paid per cell of clear paper it inks and charged for running beside an earlier line or retracing one, and it observes how inked the paper is here, ahead and to each side. Exporter flags: `--spacing MM` (minimum distance between passes, default three pen tips) and `--color-by pass|target|depth|force` with `--stripe N` (what the two pens mean; `pass` alternates pens every N loops)
- **Interactive CLI**: Rich-powered menus with pyfiglet banner, progress bars, result panels

## CLI Reference

### Interactive Mode

```bash
python main.py
```

No arguments launches the Rich interactive CLI. Pick attractors, modes, export options, and sweep count from menus.

### Command-Line Mode

```bash
python main.py [OPTIONS]
```

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | `config.yaml` | Path to configuration file |
| `--attractor` | all systems | Run a single attractor by name |
| `--mode` | `all` | Visualization mode(s), comma-separated |
| `--export` | none | Export format: `svg`, `gcode`, or `both` |
| `--preset` | off | Use known-good preset parameters |
| `--smooth` / `--no-smooth` | on | Trajectory smoothing |
| `--num_simulations` | 1 | Simulations per attractor |
| `--output_dir` | `results` | Base results directory |
| `--train_gan` | off | Train GAN on results |
| `--sweep N` | off | Run N LHS-sampled parameter sweeps |
| `--discover N` | off | Run attractor discovery with N candidates |
| `--live` | off | Launch Textual TUI live preview |
| `--compose A,B` | off | Compose multiple attractors into one output |
| `--gallery` | off | Generate HTML gallery from all sessions |
| `--elevation` | none | Elevation angle for 3D projection (degrees) |
| `--azimuth` | none | Azimuth angle for 3D projection (degrees) |
| `--auto-project` | off | Auto-find optimal projection angles |
| `--rdp-epsilon` | 0.01 | RDP simplification epsilon |
| `--feed-rate` | none | G-code feed rate (F value) |
| `--canvas-margin` | 0.05 | Canvas margin fraction |
| `--log_level` | `INFO` | Logging verbosity |
| `--log_file` | none | Log to file |

### Chaos Control

Needs the `rl` dependency group (`uv sync --group rl`).

```bash
python -m src.control.train [OPTIONS]
```

Trains PPO on the control environment, then prints time on target and mean |force| for PPO and the baselines on the same initial conditions, which were not used in training.

| Flag | Default | Description |
|------|---------|-------------|
| `--task` | `lobe` | `lobe` (stay on x > 0) or `fixed_point` (stay near C+) |
| `--timesteps` | 40000 | PPO training steps |
| `--seed` | 0 | Training seed |
| `--eval-episodes` | 50 | Evaluation episodes per policy (400 control steps each) |
| `--save` | none | Save the trained model to this path (`.zip`) |

### Modes

| Mode | Output |
|------|--------|
| `trajectory` | 3D attractor plot + 2D projections |
| `phase` | Phase space density (KDE) |
| `timeseries` | X/Y/Z vs time |
| `poincare` | Poincare sections (xy, yz, xz planes) |
| `spectrum` | Power spectral density |
| `bifurcation` | Bifurcation diagram (if param configured) |
| `lyapunov` | Lyapunov exponent spectrum plot |
| `animation` | 3D animation (requires ffmpeg) |
| `all` | All of the above |

### Examples

```bash
# Single attractor with preset parameters
python main.py --attractor Lorenz --mode trajectory --preset

# Multiple modes with SVG export
python main.py --attractor Chen --mode trajectory,phase,timeseries --export svg

# Parameter sweep with 20 LHS samples
python main.py --attractor Lorenz --sweep 20 --mode trajectory

# Discover interesting parameter regimes (top 25 from 500 candidates)
python main.py --attractor Lorenz --discover 500

# Export G-code with optimal projection and feed rate
python main.py --attractor Lorenz --preset --export gcode --auto-project --feed-rate 1000

# Compose two attractors into one SVG/G-code
python main.py --compose Lorenz,Rossler --preset --export both

# Live terminal preview
python main.py --live --attractor Lorenz --preset

# Generate HTML gallery from all past sessions
python main.py --gallery

# Discrete map
python main.py --attractor Henon --mode trajectory --preset

# Train PPO to keep Lorenz on one lobe and compare it with the baselines
python -m src.control.train --task lobe --timesteps 40000 --save results/ppo_lobe.zip
```

## Output Structure

Each run creates a timestamped session directory:

```
results/
  20260328_142417/
    session.json          # Metadata: params, classification, Lyapunov, file list
    png/                  # Plot images (trajectory, phase, heatmap, etc.)
    svg/                  # SVG vector files
    gcode/                # G-code for pen plotters
    data/                 # Raw trajectory CSV
    animations/           # MP4 animations
  gallery/
    index.html            # HTML gallery (generated with --gallery)
```

## Configuration

`config.yaml` defines attractor systems and their parameter ranges. See [docs/configuration.md](docs/configuration.md) for full details.

## Architecture

```
main.py                    # Entry point: CLI args, sweep, discover, compose, gallery
src/
  cli.py                   # Rich interactive CLI with sweep support
  router.py                # Mode enum, ModeRouter, draw_attractor() entry point
  session.py               # Session manager (timestamped dirs, session.json)
  discovery.py             # Attractor discovery engine with plot-quality score ranking
  composition.py           # Multi-attractor layer composition
  gallery.py               # HTML gallery generator
  tui.py                   # Textual TUI live preview
  attractors/
    attractors.py           # ODE system definitions (17 systems)
    maps.py                 # Discrete map definitions (Henon, Logistic, Standard, Ikeda)
    simulators.py           # Adaptive solver, fixed-step RK4, map iterator, Lyapunov, classification
  utils/
    config.py               # YAML config, param generation, LHS, presets (19 systems)
    visualization.py        # Matplotlib plots + parameter heatmaps
    svg_gcode.py            # SVG/G-code with RDP, pen-lifts, TSP reorder
    projection.py           # 3D-to-2D projection (elevation/azimuth/auto)
    animations.py           # 3D animation with curvature-based line thickness
    data_handling.py        # CSV data saving
    gan_interpolations.py   # Latent space interpolation
  gan/
    models.py               # Generator/Discriminator (Conv1d trajectory segments)
    training.py             # GAN training loop with segment windowing, fit_gan()
  control/
    lorenz_env.py           # Gymnasium chaos-control environment (Lorenz, lobe / fixed_point tasks)
    policies.py             # Baselines (do-nothing, lobe feedback, LQR to C+) and evaluate()
    train.py                # PPO training + comparison CLI
tests/
  test_core.py              # 14 tests: Lyapunov, classification, GAN shapes, maps, projection, RDP
  test_gan_training.py      # GAN preprocessing + mini training run
  test_discovery.py         # Discovery score metrics and ranking
  test_control.py           # Control environment, baselines, PPO mini training
```

## Requirements

```
numpy scipy matplotlib seaborn torch pyyaml svgwrite rich pyfiglet textual plotext
```

Dependency groups (`pyproject.toml`): `dev` (pytest), `rl` (gymnasium, stable-baselines3).

Optional: `ffmpeg` (for animation export)

## Tests

```bash
pytest tests/ -v
pytest tests/ -m "not slow"   # skip the GAN and PPO mini training runs
```

## Studio (pen-plotter prints)

`studio/` holds the Controlled Chaos prints: a brief per idea in `studio/ideas/<slug>.md`, and every version in
`studio/ideas/<slug>/rounds/rNN/`. `studio/STUDIO.md` has the working rules and `studio/kit/` the shared code.

```bash
python scripts/studio_render.py studio/ideas/<slug>/rounds/rNN/opus/piece.py   # SVG, preview, G-code, paper-safety check
python scripts/studio_gallery.py --no-open                                     # review page on http://127.0.0.1:8767
```

Previews and G-code are not committed. Islands also needs `curves.py` in its folder to be run once.

## License

MIT
