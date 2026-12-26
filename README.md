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

### 5. Export Data & Launch the Live 3D Viewer

```bash
.venv/bin/python src/export_web_data.py
python3 web/server.py
```

Open `http://localhost:8080` to inspect all RL trajectories in real time, toggle visual layers (God Rays, Clouds, City, Ray-Marched Vapor, Reflections), switch camera presets, view the live 8-observation readout and blackbody spectrum analyzer, or fly manually with keyboard controls (`W`/`A`/`D`, Arrow keys, `Space`).

### 6. Blender Cinematic Scene

```bash
blender --background --python blender/build_rocket_scene.py -- --out-blend artifacts/rocket_scene.blend
blender --background artifacts/rocket_scene.blend --python blender/import_trajectory.py -- --trajectory artifacts/trajectories/random_crash.json
```

## Results Summary

> Ready to populate with final measured wrapper-off evaluation numbers (`>= 20` deterministic episodes) once training runs finish.

| Scenario | Wrapper | Mean Raw Reward | Std | Landing Rate | Hover Rate (1000 steps) | Crash Rate | Avg Steps | Solved (>=200) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Crash | None (random actions) | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | No |
| Baseline PPO | `none` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Time Penalty | `time_penalty` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Hover Hack | `hover_hack` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Fixed Potential | `fixed_potential` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Stage 1 Curriculum | `stage1_proximity` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Stage 2 Curriculum | `stage2_upright` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| Stage 3 Curriculum | `stage3_mistakes` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

## Repository Layout

```text
Rocket/
├── README.md                  # Project overview & quick start
├── requirements.txt           # Python RL dependencies
├── docs/
│   ├── ASD_STE100_GUIDE.md    # Simplified Technical English guide
│   ├── ARCHITECTURE.md        # Pipeline diagram, reward math & 3D architecture
│   └── GDOC_CHECKLIST.md      # Google Doc verification checklist
├── src/
│   ├── random_crash.py        # Random action baseline + GIF/MP4/JSON export
│   ├── wrappers.py            # Custom reward shaping & curriculum wrappers
│   ├── train.py               # Vectorized PPO trainer CLI
│   ├── evaluate.py            # Wrapper-off evaluator (>=10 episodes)
│   └── export_web_data.py     # Bundles trajectories/metrics into web/data/
├── web/
│   ├── index.html             # Three.js WebGL2 live viewer HUD
│   ├── styles.css             # Dark glassmorphic styling
│   ├── textures.js            # Procedural PBR CanvasTexture generators
│   ├── shaders.js             # GLSL ray-marched plume, clouds, god rays
│   ├── app.js                 # Scene, particles, playback & spectrum analyzer
│   └── server.py              # Zero-dep local preview server
├── blender/
│   ├── build_rocket_scene.py  # Industrial rocket & elevated circular pad builder
│   ├── import_trajectory.py   # Trajectory JSON -> 3D keyframe animator
│   └── README.md              # Blender GUI/CLI usage notes
├── models/                    # Saved PPO .zip checkpoints
└── artifacts/                 # Generated GIFs, MP4s, CSV curves, JSON metrics/trajectories
```
