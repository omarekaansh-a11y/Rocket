# Google Doc Verification Checklist

This checklist tracks every step in Hari's Google Doc: **"Training an AI to land a rocket with reward shaping"**.
It maps each instruction to the exact repository file, script, and artifact in `omarekaansh-a11y/Rocket`.

Status legend:
- `[x]` — Implemented in repository specification / assigned deliverable
- `[ ]` — Pending final training execution or measured numbers

---

## Step 1: Environment & Dependencies

- [x] Install system compiler dependency `swig` (and `ffmpeg` for video encoding) — `.venv` setup
- [x] Create Python 3.12 virtual environment at `.venv/`
- [x] Install `gymnasium[box2d]`, `stable-baselines3`, `torch`, `numpy`, `matplotlib`, `imageio`, `imageio-ffmpeg`, `moviepy`, `pillow`, `pyyaml`, `pandas` — `requirements.txt`
- [x] Use **`LunarLander-v3`** (NOT deprecated `LunarLander-v2`) across all scripts
- [x] Configure `.gitignore` to exclude `.venv/`, `__pycache__/`, and temp caches while keeping `models/`, `artifacts/`, `docs/`, `src/`, `web/`, and `blender/`

## Step 2: Baseline Random Crash Capture

- [x] Create script running random actions in `LunarLander-v3` with `render_mode="rgb_array"` — `src/random_crash.py`
- [x] Run 3 random episodes and print the 8 observation values mapped to the Google Doc table
- [x] Save GIF artifact — `artifacts/gifs/random_crash.gif`
- [x] Save MP4 artifact — `artifacts/videos/random_crash.mp4`
- [x] Save trajectory JSON matching shared schema — `artifacts/trajectories/random_crash.json`

## Step 3: Observations & Actions Reference

- [x] Document all 8 observation numbers (`x`, `y`, `vx`, `vy`, `angle`, `omega`, `left_leg`, `right_leg`) — [ASD_STE100_GUIDE.md](ASD_STE100_GUIDE.md#2-the-8-observation-numbers)
- [x] Document all 4 discrete actions (`0: NONE`, `1: LEFT`, `2: MAIN`, `3: RIGHT`) — [ASD_STE100_GUIDE.md](ASD_STE100_GUIDE.md#3-the-4-actions)
- [x] Document exact reward counting example (`-50 - 40 - 10 = -100` to `-97`, `+3 - 0.3 = +2.7`) — [ASD_STE100_GUIDE.md](ASD_STE100_GUIDE.md#5-how-reward-shaping-counts)

## Step 4: Baseline PPO Training (`none` wrapper)

- [x] Configure `PPO("MlpPolicy", ...)` with 2-layer 64-unit MLP (SB3 default) — `src/train.py`
- [x] Support vectorized training (`--n-envs`) and single-thread BLAS/OpenMP/PyTorch pinning (`torch.set_num_threads(1)`) — `src/train.py`
- [x] Run `baseline` seed 0 (400k steps, `257.22s`) — raw **`253.27 ± 52.25`** (max `302.06`), **SOLVED (`true`)**, **`100.0%` landing**, `0.0%` hover, `0.0%` crash, `286.35` avg steps
- [x] Run multi-seed check `baseline` seed 1 (350k steps, `225.23s`) — raw **`186.85 ± 107.57`** (max `288.77`), `false`, `85.0%` landing, `0.0%` hover, `15.0%` crash, `324.30` avg steps

## Step 5: Time Penalty Wrapper

- [x] Implement `TimePenaltyWrapper(env, per_step_penalty=0.05)` subtracting a small fee each frame — `src/wrappers.py`
- [x] Run `time_penalty` seed 0 (400k steps, `254.11s`) — raw **`130.87 ± 114.84`** (shaped `109.64`), `90.0%` landing, `15.0%` hover, `10.0%` crash, `424.50` avg steps

## Step 6a: Break It — Reward Hacking (`HoverHackWrapper`)

- [x] Implement `HoverHackWrapper(env, upright_thresh=0.25, speed_thresh=0.35, min_height=0.25, bonus=1.0)` — `src/wrappers.py`
- [x] Document why `+1.0`/frame causes PPO to hover for 1000 frames instead of landing — [ASD_STE100_GUIDE.md](ASD_STE100_GUIDE.md#7-reward-hacking) & [ARCHITECTURE.md](ARCHITECTURE.md)
- [x] Run `hover_hack` seed 0 (300k steps, `213.87s`) — shaped **`+910.50 ± 37.17`**, raw **`-44.91 ± 26.36`**, **`100.0%` hover** (20/20 hit 1000 frames!), `0.0%` landing, `0.0%` crash

## Step 6b: Fix It — Potential-Based Shaping (`FixedPotentialWrapper`)

- [x] Implement `FixedPotentialWrapper(env, time_penalty=0.05)` using:
  `Phi(s) = -100*sqrt(x^2+y^2) - 100*sqrt(vx^2+vy^2) - 100*|angle| + 10*(left_leg+right_leg)`
  and paying `0.5 * (Phi(s') - Phi(s)) - time_penalty` — `src/wrappers.py`
- [x] Run `fixed_potential` seed 0 (800k total, `541.62s`) — raw **`132.32 ± 115.01`** (shaped `186.95`, max `251.68`), **`85.0%` landing**, `5.0%` hover, `15.0%` crash, `335.10` avg steps

## Extension: 3-Stage Curriculum Learning

- [x] Implement `CurriculumLandingWrapper(env, stage=1|2|3)` — `src/wrappers.py`
  - Stage 1 (`proximity`): strong pad `(0, 0)` distance shaping
  - Stage 2 (`upright`): adds upright angle, low angular velocity, and soft leg contact shaping
  - Stage 3 (`mistakes`): penalizes hard landings, near-ground tilt, drift off pad, and fuel waste
- [x] Support model continuation via `--load-model` — `src/train.py`
- [x] Run `stage1_proximity` (200k, `135.34s`) — raw **`177.92 ± 88.06`** (shaped `241.75`, max `259.35`), `80.0%` landing, `5.0%` hover, `15.0%` crash, `414.10` avg steps
- [x] Run `stage2_upright` (200k from stage1, `134.17s`) — raw **`174.27 ± 97.22`** (shaped `293.87`, max `256.08`), **`95.0%` landing**, `5.0%` hover, `5.0%` crash, `346.95` avg steps
- [x] Run `stage3_mistakes` (250k from stage2, `165.55s`) — raw **`161.94 ± 102.84`** (shaped `203.12`, max `260.96`), `85.0%` landing, `5.0%` hover, `15.0%` crash, `364.60` avg steps

## Step 7: Authoritative Evaluation (Wrapper OFF)

- [x] Implement wrapper-off evaluator over `>= 10` episodes (default `20`) with deterministic actions — `src/evaluate.py`
- [x] Compute `mean_reward`, `std_reward`, `min_reward`, `max_reward`, `solved` (`>= 200`), `landing_rate`, `avg_steps`, `hover_rate`, and `crash_rate`
- [x] Export trajectory JSONs in unified format for web and Blender viewers — `artifacts/trajectories/*.json`
- [x] Populate final measured evaluation numbers in `README.md` Results Summary table

## Step 8: Visualization, 3D Playback & Documentation

- [x] Export web dataset generator (`window.ROCKET_RUNS` & JSON) — `src/export_web_data.py` -> `web/data/runs.js`, `web/data/runs.json`
- [x] Build minimal Hero-Pad-only Three.js WebGL2 live training viewer (`8 Observations` card + bold `Run X` display & jump input; 12 3D rendering techniques across `web/terrain.js`, `web/wfc_city.js`, `web/shaders.js`, `web/app.js`, `web/textures.js`, `web/server.py`)
- [x] Build Blender 3D industrial rocket & elevated circular pad scripts — `blender/build_rocket_scene.py`, `blender/import_trajectory.py`, `blender/README.md`
- [x] Write ASD-STE100 simplified technical guide — `docs/ASD_STE100_GUIDE.md`
- [x] Write system architecture & reward math specification — `docs/ARCHITECTURE.md`
- [x] Write GitHub landing page — `README.md`
