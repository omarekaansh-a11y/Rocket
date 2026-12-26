# Blender 3D Rocket Landing Environment

Procedural **Blender 3.x / 4.x** scripts (`bpy`) for building and animating the hero rocket landing scene:

- **Detailed industrial rocket**: corrugated/ribbed LOX & RP-1 tanks with weld rings and vertical stringers, external cable raceway, bolted carbon-fiber interstage flange with hex bolts, 4 hinged waffle grid fins, 4 articulated landing legs with hydraulic pistons and footpads, gimbaled bell nozzle with turbopump exhaust pipe, RCS thruster pods, antenna masts, and procedural weathered PBR materials (Noise + Voronoi + Ambient Occlusion + Bump + soot gradient).
- **Elevated circular landing platform**: thick reinforced deck elevated on 8 angled steel truss piers and concrete footers, radial blast deflector louvers, perimeter catwalk railings, amber floodlight/beacon stanchions, and procedural landing bullseye + hazard chevron deck shader with scorched center.
- **Smoke, exhaust & fire expulsion**: multi-stage mach-diamond core plume, volumetric exhaust envelope, expanding ground-wash smoke ring, smoke-puff and spark particle systems, turbulence force field, and engine glow light.
- **Supporting environment**: ridged multifractal terrain, distant procedural skyline blocks with emissive window grids, volumetric world clouds/haze, low warm sun, and volumetric god-ray cone.
- **Cameras**: `Camera_Hero` (active low-angle hero close-up), `Camera_Orbit`, and `Camera_Overview`.

## 1. Build the Hero Scene

### Headless CLI
```bash
blender --background --python blender/build_rocket_scene.py -- \
    --out-blend artifacts/blender/rocket_hero.blend \
    --render artifacts/blender/rocket_hero.png \
    --samples 64 \
    --res 1280x720
```

### Blender GUI
1. Open Blender 3.x or 4.x.
2. Switch to the **Scripting** workspace and open `blender/build_rocket_scene.py`.
3. Click **Run Script**.

## 2. Import & Animate an RL Trajectory JSON

Any JSON file from `artifacts/trajectories/*.json` (produced by `src/random_crash.py` or `src/evaluate.py`) can be imported as 3D keyframes:

```bash
blender --background --python blender/import_trajectory.py -- \
    --json artifacts/trajectories/stage3_mistakes.json \
    --blend artifacts/blender/rocket_hero.blend \
    --out-blend artifacts/blender/rocket_stage3.blend \
    --fps 30 \
    --frame-step 1 \
    --scale 6.5
```

Omit `--blend` to automatically build the hero scene before importing keyframes. Add `--render-dir artifacts/blender/frames_stage3` to render the animated PNG sequence.

### Animated channels
| Trajectory field | Blender target |
|---|---|
| `x`, `y`, `angle` | `Rocket_Root` location & Y-tilt |
| `left_leg`, `right_leg`, `y` | `Leg_Pivot_0..3` deployment angle |
| `action == 2` (main engine) | `Exhaust_Core_Plume`, `Exhaust_Outer_Volume`, emission strength, `Engine_Glow_Light` energy |
| `action == 1` / `3` (RCS left/right) | `Engine_Gimbal` deflection + `RCS_Left_Puff` / `RCS_Right_Puff` scale |
| `y`, `action` | `Exhaust_GroundWash_Ring` radial scale |

## Notes
- Compatible with Blender 3.x and 4.x (`Principled BSDF` socket names are handled dynamically).
- In the **Scene Properties** tab, switch between `Camera_Hero`, `Camera_Orbit`, and `Camera_Overview`.
