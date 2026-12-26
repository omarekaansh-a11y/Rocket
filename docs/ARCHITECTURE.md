# System Architecture

This document describes the end-to-end reinforcement learning pipeline, custom reward formulas, and 3D visualization architecture for `omarekaansh-a11y/Rocket`.

## 1. End-to-End RL Pipeline

```mermaid
flowchart TD
    ENV["LunarLander-v3 (Gymnasium Box2D)"] --> WRAP["Reward Shaping Wrappers (src/wrappers.py)"]
    WRAP --> VEC["Vectorized Envs (n_envs=4)"]
    VEC --> PPO["PPO Trainer (MlpPolicy, 2x64, src/train.py)"]
    PPO --> MODEL["Saved Model (models/*.zip)"]
    PPO --> CURVE["Training Curve CSV (artifacts/metrics/*_curve.csv)"]
    MODEL --> EVAL["Authoritative Evaluator - WRAPPER OFF (src/evaluate.py, >=10 eps)"]
    EVAL --> METRICS["Eval Metrics JSON (artifacts/metrics/*_eval.json)"]
    EVAL --> TRAJ["Trajectory JSON (artifacts/trajectories/*.json)"]
    EVAL --> MEDIA["GIF / MP4 Captures (artifacts/gifs/, artifacts/videos/)"]
    TRAJ --> EXPORT["Web Data Exporter (src/export_web_data.py)"]
    METRICS --> EXPORT
    EXPORT --> RUNS["web/data/runs.js & runs.json"]
    RUNS --> THREE["Three.js WebGL2 Live Viewer (web/index.html)"]
    TRAJ --> BLENDER["Blender Trajectory Importer (blender/import_trajectory.py)"]
    SCENE["Blender Scene Builder (blender/build_rocket_scene.py)"] --> BLENDER
```

### Pipeline Stages

1. **Environment**: `LunarLander-v3` provides an 8-dimensional continuous observation vector and 4 discrete thruster actions.
2. **Wrappers (`src/wrappers.py`)**: `make_env(wrapper_name, seed, render_mode)` wraps the base environment with one of 7 modes: `none`, `time_penalty`, `hover_hack`, `fixed_potential`, `stage1_proximity`, `stage2_upright`, or `stage3_mistakes`.
3. **Training (`src/train.py`)**: Runs `PPO("MlpPolicy", ...)` across vectorized environments (default `n_envs=4`), logs wall-clock time and `ep_rew_mean`, and saves `.zip` checkpoints.
4. **Evaluation (`src/evaluate.py`)**: Loads saved models with **all wrappers disabled** (raw `LunarLander-v3`) using deterministic actions over `>= 10` episodes (default `20`). The solved threshold is `mean_reward >= 200`.
5. **Export (`src/export_web_data.py`)**: Aggregates trajectories and eval JSON files into `web/data/runs.js` (`window.ROCKET_RUNS`) and `web/data/runs.json` so the browser viewer loads without CORS issues even from `file://`.
6. **Playback & Rendering**: Trajectory JSONs share one unified schema consumed by both the real-time Three.js WebGL2 viewer and the Blender animation importer.

### Shared Trajectory Schema

```json
{
  "scenario": "string",
  "episode_reward": 0.0,
  "raw_reward": 0.0,
  "steps": 0,
  "landed": false,
  "hovered": false,
  "frames": [
    {
      "t": 0,
      "x": 0.0,
      "y": 0.0,
      "vx": 0.0,
      "vy": 0.0,
      "angle": 0.0,
      "omega": 0.0,
      "left_leg": 0.0,
      "right_leg": 0.0,
      "action": 0,
      "reward": 0.0,
      "cum_reward": 0.0
    }
  ]
}
```

---

## 2. Custom Reward Formulas

All custom wrappers live in `src/wrappers.py`. Training may use any wrapper, while authoritative scoring always evaluates on the raw `LunarLander-v3` reward.

### 2.1 Baseline (`none`)

Uses the unmodified `LunarLander-v3` reward function:
- Shaped reward increases when moving closer to `(0, 0)`, slowing down, and keeping the hull level.
- Leg contact adds `+10` per leg.
- Firing main engine subtracts `-0.3`/frame; firing side engines subtracts `-0.03`/frame.
- Terminal reward adds `+100` for safe landing or `-100` for crashing.

### 2.2 Time Penalty (`TimePenaltyWrapper`)

Adds a constant per-frame urgency cost to discourage slow descents:

$$r'_t = r_t - c_{\text{time}}, \quad c_{\text{time}} = 0.05$$

### 2.3 Hover Hack (`HoverHackWrapper` — intentionally broken)

Rewards staying in a stable airborne state on every frame:

$$r'_t = r_t + \begin{cases} 1.0 & \text{if } |\theta| < 0.25 \;\land\; \sqrt{v_x^2 + v_y^2} < 0.35 \;\land\; y > 0.25 \\ 0 & \text{otherwise} \end{cases}$$

**Failure mode**: Because the agent receives `+1.0` per frame simply for *being* in a good airborne zone, PPO maximizes cumulative reward by hovering until the 1000-step truncation limit instead of landing.

### 2.4 Fixed Potential-Based Shaping (`FixedPotentialWrapper`)

Defines a state potential function:

$$\Phi(s) = -100\sqrt{x^2 + y^2} - 100\sqrt{v_x^2 + v_y^2} - 100|\theta| + 10(\text{left\_leg} + \text{right\_leg})$$

Pays only for the **change** in potential between consecutive frames minus a time penalty:

$$r'_t = r_t + 0.5\big(\Phi(s_{t+1}) - \Phi(s_t)\big) - c_{\text{time}}, \quad c_{\text{time}} = 0.05$$

**Why it works**: Hovering produces $\Phi(s_{t+1}) - \Phi(s_t) \approx 0$, so the `-0.05`/frame time penalty makes hovering strictly suboptimal.

### 2.5 3-Stage Curriculum (`CurriculumLandingWrapper`)

Supports progressive skill acquisition via `--load-model` chaining:

| Stage | Name | Shaping Focus |
| :--- | :--- | :--- |
| 1 | `proximity` | Strong potential bonus focused on reducing horizontal and vertical distance to the landing pad center `(0, 0)`. |
| 2 | `upright` | Adds shaping for upright hull angle (`|angle|`), low angular velocity (`|omega|`), and soft touchdown leg contact. |
| 3 | `mistakes` | Fine-tuning stage that penalizes hard vertical impact velocity, excessive tilt near the pad, horizontal drift off pad, and unnecessary fuel usage. |

---

## 3. 3D Visual Architecture

Both the interactive **Three.js WebGL2 viewer** (`web/`) and the offline **Blender scene scripts** (`blender/`) prioritize the rocket, the elevated circular landing platform, and realistic exhaust/smoke expulsion.

### 3.1 Industrial Rocket & PBR Materials
- **Procedural PBR Maps (`web/textures.js` & Blender nodes)**: Albedo, bump/normal, roughness, and metalness maps with riveted panel seams, heat-tinted stainless steel, carbon-fiber interstage, LOX frost band, soot/scorch gradients near the engine skirt, and hazard decals.
- **Mechanical Detail**: Corrugated/ribbed tank barrels, bolted interstage flanges, external cable raceway, COPV/pipe fairings, 4 hinged waffle grid fins, 4 articulated hydraulic landing legs deployed by altitude/contact, gimbaled regenerative-cooled engine bell, and RCS cold-gas side thruster pods.

### 3.2 Elevated Circular Landing Platform (Hero Centerpiece)
- Heavy reinforced circular concrete and steel deck supported on angled steel truss piers and concrete footings.
- Radial blast-deflector louvers and recessed exhaust trench.
- Painted landing bullseye, radial hazard chevrons, and central heat-scorch patina.
- Perimeter strobe beacons, service catwalk/railings, and reflective metallic/wet blast apron.

### 3.3 Exhaust, Shock Diamonds, Vapor Cone & Wingtip Vortices (`web/shaders.js`)
- **Shock Diamonds**: Multi-node supersonic **Mach shock diamond** standing wave pattern inside the ray-marched exhaust plume core driven by engine throttle and blackbody temperature ramp.
- **Vapor Cone**: Dynamic **Prandtl-Glauert condensation vapor cone** shell around the rocket body/interstage driven by speed.
- **Wingtip Vortices**: Swirling helical vortex filament ribbons and particles trailing off the **4 grid fins / wingtips** proportional to velocity and tilt.
- **Multi-Layer GPU Particles (`web/app.js`)**: High-velocity glowing sparks/embers, orange-white fire billows, expanding ground-effect smoke plumes curling radially across the circular deck, and white RCS side thruster puffs.
- **Blender FX (`blender/build_rocket_scene.py`)**: Volumetric plume mesh/shader with blackbody emission ramp plus particle-driven smoke rings and radial ground-wash dust.

### 3.4 Terrain, Procedural City, Lighting & Atmosphere (12 Techniques)
1. **Hydraulic Erosion (`web/terrain.js`)**: Real droplet-based hydraulic erosion pass (`erodeHeightmap`) over a ridged multifractal grid carving realistic gullies and depositing sediment.
2. **Geometry Clipmaps (`web/terrain.js`)**: Multi-ring nested terrain clipmap LOD mesh around the elevated circular pad seamlessly covering the horizon.
3. **Texture Splatting (`web/terrain.js`)**: Custom GLSL fragment shader blending 4 procedural PBR layers (scorched gravel, stratified cliff rock, eroded sediment silt, high-ridge alpine dust) by height, slope, and erosion deposition map.
4. **Wave Function Collapse (`web/wfc_city.js`)**: Real entropy-based WFC constraint solver generating the distant industrial launch-complex/city sector layout (roads, tank farms, cooling towers, high-rises, plazas).
5. **Interior Mapping (`web/wfc_city.js`)**: Custom GLSL ray-box parallax shader on tower facades revealing 3D recessed rooms, floor slabs, ceilings, and lit interiors as the view angles.
6. **Rayleigh Scattering (`web/shaders.js`)**: Physical Rayleigh + Mie atmospheric scattering sky dome shader (`β_R` / `β_M` phase functions, horizon haze, solar disc).
7. **Image-Based Lighting / IBL (`web/app.js`)**: `PMREMGenerator` environment map built directly from a mini-scene rendering the **Rayleigh scattering sky dome** so the weathered stainless-steel hull and pad deck reflect the real sky and sun.
8. **Crepuscular Rays (`web/shaders.js`)**: Atmospheric volumetric crepuscular light shafts from the low sun cutting behind the smoke plume and rocket silhouette.
9. **Wingtip Vortices** (see §3.3).
10. **Shock Diamonds** (see §3.3).
11. **Vapor Cone** (see §3.3).
12. **Quaternion Rotation (`web/app.js`)**: Strict `THREE.Quaternion` orientation (`setFromAxisAngle` / `multiply` / `slerp`) for the rocket root, gimbal nozzle, and fin/leg articulation — eliminating Euler gimbal lock.

### 3.5 Minimal Hero-Pad Live Training HUD (`web/index.html`)
- Locked cinematic **Hero Pad** camera framing the elevated circular platform, weathered rocket, and exhaust plume across ~95% of the viewport.
- Zero clutter: no manual fly mode, no FX layer toggles, no camera angle switcher, no scenario tabs, and no bottom playback scrubber.
- **Only two minimal HUD overlays**:
  1. **Top-left**: Live **8 Observations** card (`x`, `y`, `vx`, `vy`, `angle`, `omega`, `left_leg`, `right_leg`) with clean typographic hierarchy.
  2. **Top-right**: Dramatic oversized **Run Number** display with small sublabel and inline **Jump-to-Run-X** numeric input, auto-advancing sequentially through `window.TRAINING_RUNS` (`Run 1 → 2 → 3 → ...`).
