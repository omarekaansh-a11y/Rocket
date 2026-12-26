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
- [x] Support vectorized training (`--n-envs`, default `4`) and CLI args (`--scenario`, `--timesteps`, `--seed`, `--load-model`, `--record-gif`, `--eval-episodes`)
- [x] Log wall-clock training time and `ep_rew_mean` CSV curve — `artifacts/metrics/baseline_seed*_curve.csv`
- [ ] Run baseline PPO training and save final model `models/baseline_seed*.zip`, eval JSON, GIF/MP4, and trajectory JSON

## Step 5: Time Penalty Wrapper

- [x] Implement `TimePenaltyWrapper(env, per_step_penalty=0.05)` subtracting a small fee each frame — `src/wrappers.py`
- [ ] Run `time_penalty` training, wrapper-off evaluation, and capture artifacts

## Step 6a: Break It — Reward Hacking (`HoverHackWrapper`)

- [x] Implement `HoverHackWrapper(env, upright_thresh=0.25, speed_thresh=0.35, min_height=0.25, bonus=1.0)` — `src/wrappers.py`
- [x] Document why `+1.0`/frame causes PPO to hover for 1000 frames instead of landing — [ASD_STE100_GUIDE.md](ASD_STE100_GUIDE.md#7-reward-hacking) & [ARCHITECTURE.md](ARCHITECTURE.md)
- [ ] Run `hover_hack` training and verify elevated `hover_rate` (1000-step timeout) in `artifacts/metrics/hover_hack_seed*_eval.json`

## Step 6b: Fix It — Potential-Based Shaping (`FixedPotentialWrapper`)

- [x] Implement `FixedPotentialWrapper(env, time_penalty=0.05)` using:
  `Phi(s) = -100*sqrt(x^2+y^2) - 100*sqrt(vx^2+vy^2) - 100*|angle| + 10*(left_leg+right_leg)`
  and paying `0.5 * (Phi(s') - Phi(s)) - time_penalty` — `src/wrappers.py`
- [ ] Run `fixed_potential` training and verify wrapper-off score improves and `hover_rate` drops

## Extension: 3-Stage Curriculum Learning

- [x] Implement `CurriculumLandingWrapper(env, stage=1|2|3)` — `src/wrappers.py`
  - Stage 1 (`proximity`): strong pad `(0, 0)` distance shaping
  - Stage 2 (`upright`): adds upright angle, low angular velocity, and soft leg contact shaping
  - Stage 3 (`mistakes`): penalizes hard landings, near-ground tilt, drift off pad, and fuel waste
- [x] Support model continuation via `--load-model` — `src/train.py`
- [ ] Execute Stage 1 -> Stage 2 -> Stage 3 curriculum runs and record final eval metrics

## Step 7: Authoritative Evaluation (Wrapper OFF)

- [x] Implement wrapper-off evaluator over `>= 10` episodes (default `20`) with deterministic actions — `src/evaluate.py`
- [x] Compute `mean_reward`, `std_reward`, `min_reward`, `max_reward`, `solved` (`>= 200`), `landing_rate`, `avg_steps`, `hover_rate`, and `crash_rate`
- [x] Export trajectory JSONs in unified format for web and Blender viewers — `artifacts/trajectories/*.json`
- [ ] Populate final measured evaluation numbers in `README.md` Results Summary table

## Step 8: Visualization, 3D Playback & Documentation

- [x] Export web dataset generator (`window.ROCKET_RUNS` & JSON) — `src/export_web_data.py` -> `web/data/runs.js`, `web/data/runs.json`
- [x] Build interactive Three.js WebGL2 live viewer — `web/index.html`, `web/styles.css`, `web/textures.js`, `web/shaders.js`, `web/app.js`, `web/server.py`
- [x] Build Blender 3D industrial rocket & elevated circular pad scripts — `blender/build_rocket_scene.py`, `blender/import_trajectory.py`, `blender/README.md`
- [x] Write ASD-STE100 simplified technical guide — `docs/ASD_STE100_GUIDE.md`
- [x] Write system architecture & reward math specification — `docs/ARCHITECTURE.md`
- [x] Write GitHub landing page — `README.md`
