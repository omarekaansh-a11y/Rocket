# Rocket

Autonomous reinforcement learning (RL) rocket landing simulation on **`LunarLander-v3`** using **PPO** and reward shaping, paired with an interactive **Three.js WebGL2 live 3D viewer**, offline **Blender** cinematic scripts, and **ASD-STE100** technical documentation.

## Documentation

- **[ASD-STE100 Guide](docs/ASD_STE100_GUIDE.md)** — Complete Simplified Technical English explanation of the RL system, glossary, 8 observations, 4 actions, reward math, reward hacking, and run steps.
- **[System Architecture](docs/ARCHITECTURE.md)** — End-to-end Mermaid pipeline diagram, custom reward shaping formulas, and 3D visual architecture (PBR, elevated pad, ray-marched vapor, particles, reflections, spectrums).
- **[Google Doc Checklist](docs/GDOC_CHECKLIST.md)** — Item-by-item mapping from Hari's Google Doc (*"Training an AI to land a rocket with reward shaping"*) to repository files and artifacts.
- **[Blender Scene Guide](blender/README.md)** — GUI and headless CLI commands for building and animating the industrial rocket scene.

## Quick Start

### 1. Environment Setup

```bash
sudo apt-get update -qq && sudo apt-get install -y -qq swig ffmpeg
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Baseline Random Crash Capture

```bash
.venv/bin/python src/random_crash.py
```

Produces `artifacts/gifs/random_crash.gif`, `artifacts/videos/random_crash.mp4`, and `artifacts/trajectories/random_crash.json`.

### 3. Train PPO Models

```bash
# Baseline (no wrapper)
.venv/bin/python src/train.py --scenario baseline --timesteps 200000 --seed 42 --record-gif

# Time penalty wrapper
.venv/bin/python src/train.py --scenario time_penalty --timesteps 200000 --seed 42 --record-gif

# Break it: Hover reward hacking
.venv/bin/python src/train.py --scenario hover_hack --timesteps 200000 --seed 42 --record-gif

# Fix it: Potential-based shaping
.venv/bin/python src/train.py --scenario fixed_potential --timesteps 300000 --seed 42 --record-gif

# 3-Stage Curriculum chaining
.venv/bin/python src/train.py --scenario stage1_proximity --timesteps 150000 --seed 42 --record-gif
.venv/bin/python src/train.py --scenario stage2_upright --timesteps 150000 --seed 42 --load-model models/stage1_proximity_seed42.zip --record-gif
.venv/bin/python src/train.py --scenario stage3_mistakes --timesteps 150000 --seed 42 --load-model models/stage2_upright_seed42.zip --record-gif
```

### 4. Evaluate (Wrapper OFF — Authoritative Score)

All models are evaluated with wrappers **OFF** on raw `LunarLander-v3` over at least 10 deterministic episodes (default 20). Solved threshold: **mean reward >= 200**.

```bash
.venv/bin/python src/evaluate.py --model models/fixed_potential_seed42.zip --episodes 20
```

### 5. Launch the Live 3D Training Viewer

```bash
python3 web/server.py
```

Open `http://localhost:8080` to watch sequential PPO training runs (`Run 1 → 2 → 3 → ...`) on the **Hero Pad** view. The minimal HUD keeps ~95% of the viewport clear with only two overlays:
- **Top-left**: The live **8 Observations** card (`x`, `y`, `vx`, `vy`, `angle`, `omega`, `left_leg`, `right_leg`).
- **Top-right**: Oversized **Run Number** display with inline **Jump-to-Run-X** input to inspect any training episode.

The WebGL2 renderer implements 12 graphics techniques across modular files: **hydraulic erosion**, **geometry clipmaps**, **texture splatting**, **Rayleigh scattering**, **image-based lighting (IBL)**, **crepuscular rays**, **wingtip vortices**, **shock diamonds**, **vapor cone**, **Wave Function Collapse (WFC)**, **interior mapping**, and **quaternion rotation**.

### 6. Blender Cinematic Scene

```bash
blender --background --python blender/build_rocket_scene.py -- --out-blend artifacts/rocket_scene.blend
blender --background artifacts/rocket_scene.blend --python blender/import_trajectory.py -- --trajectory artifacts/trajectories/random_crash.json
```

## Results Summary

All trained models were evaluated with wrappers **OFF** on raw `LunarLander-v3` over **20 deterministic episodes** (except `random_crash`, which ran 3 random episodes).

| Scenario | Seed / Steps | Train Time | Mean Raw Reward | Std | Shaped Mean | Landing Rate | Hover Rate (1000 steps) | Crash Rate | Avg Steps | Solved (>=200) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random_crash` | random / 3 eps | — | `-160.76` | — | — | `0.0%` | `0.0%` | `100.0%` | `97.00` | No |
| `baseline` | seed 0 / 400k | `257.22s` | **`253.27`** | `52.25` | — | **`100.0%`** | `0.0%` | `0.0%` | `286.35` | **Yes (`true`)** |
| `baseline` | seed 1 / 350k | `225.23s` | `186.85` | `107.57` | — | `85.0%` | `0.0%` | `15.0%` | `324.30` | No (`false`) |
| `time_penalty` | seed 0 / 400k | `254.11s` | `130.87` | `114.84` | `109.64` | `90.0%` | `15.0%` | `10.0%` | `424.50` | No (`false`) |
| `hover_hack` | seed 0 / 300k | `213.87s` | **`-44.91`** | `26.36` | **`+910.50`** | `0.0%` | **`100.0%`** | `0.0%` | `1000.00` | No (`false`) |
| `fixed_potential` | seed 0 / 800k | `541.62s` | `132.32` | `115.01` | `186.95` | `85.0%` | `5.0%` | `15.0%` | `335.10` | No (`false`) |
| `stage1_proximity` | seed 0 / 200k | `135.34s` | `177.92` | `88.06` | `241.75` | `80.0%` | `5.0%` | `15.0%` | `414.10` | No (`false`) |
| `stage2_upright` | seed 0 / 200k | `134.17s` | `174.27` | `97.22` | `293.87` | **`95.0%`** | `5.0%` | `5.0%` | `346.95` | No (`false`) |
| `stage3_mistakes` | seed 0 / 250k | `165.55s` | `161.94` | `102.84` | `203.12` | `85.0%` | `5.0%` | `15.0%` | `364.60` | No (`false`) |

**Key takeaways:**
- **Single-seed variance ("single-run luck")**: `baseline` seed 0 solved at `253.27` (`100%` landing), while seed 1 scored `186.85` (`85%` landing) with max `288.77`.
- **Reward hacking verified**: `hover_hack` fooled the shaped metric to **`+910.50 ± 37.17`**, but raw wrapper-off score collapsed to **`-44.91 ± 26.36`** with **20/20 episodes hovering until step 1000**.
- **Potential-based fix verified**: `fixed_potential` eliminated hovering (`100% -> 5%`) and restored `85.0%` real landings.
- **Curriculum chaining**: `stage2_upright` reached **`95.0%` landing rate** (`5.0%` crash rate) in only 400k cumulative timesteps.

## Repository Layout

```text
Rocket/
├── README.md                  # Project overview, commands & measured results
├── requirements.txt           # Python RL dependencies
├── docs/
│   ├── ASD_STE100_GUIDE.md    # Simplified Technical English guide
│   ├── ARCHITECTURE.md        # Pipeline diagram, reward math & 12 3D techniques
│   └── GDOC_CHECKLIST.md      # Google Doc verification checklist
├── src/
│   ├── random_crash.py        # Random action baseline + GIF/MP4/JSON export
│   ├── wrappers.py            # Custom reward shaping & curriculum wrappers
│   ├── train.py               # Vectorized PPO trainer CLI (single-thread BLAS)
│   ├── evaluate.py            # Wrapper-off evaluator (>=10 episodes)
│   ├── export_web_data.py     # Bundles trajectories/metrics into web/data/
│   └── capture_training_runs.py # Sequential Run 1..N training capture for web viewer
├── web/
│   ├── index.html             # Minimal Hero-Pad live training viewer (2 HUD cards)
│   ├── styles.css             # Typography & minimal translucent overlays
│   ├── textures.js            # Procedural PBR CanvasTexture generators
│   ├── terrain.js             # Hydraulic erosion, clipmaps & texture splatting
│   ├── wfc_city.js            # Wave Function Collapse layout & interior mapping
│   ├── shaders.js             # Rayleigh sky, crepuscular rays, shock diamonds, vapor cone, vortices
│   ├── app.js                 # Quaternions, IBL, rocket, elevated pad & smoke/exhaust particles
│   └── server.py              # Zero-dep local preview server
├── blender/
│   ├── build_rocket_scene.py  # Industrial rocket & elevated circular pad builder
│   ├── import_trajectory.py   # Trajectory JSON -> 3D keyframe animator
│   └── README.md              # Blender GUI/CLI usage notes
├── models/                    # Saved PPO .zip checkpoints
└── artifacts/                 # Generated GIFs, MP4s, CSV curves, JSON metrics/trajectories
```
