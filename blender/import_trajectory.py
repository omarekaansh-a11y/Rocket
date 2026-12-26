#!/usr/bin/env python3
"""
import_trajectory.py — Animate a LunarLander-v3 RL trajectory JSON in Blender.

Reads any trajectory JSON exported by `src/random_crash.py` or `src/evaluate.py`
(`artifacts/trajectories/*.json`) and keyframes:
  - Rocket_Root world position (x, y) and tilt angle
  - Leg_Pivot_0..3 deployment angle driven by altitude and leg contact flags
  - Engine_Gimbal deflection + exhaust plume scale + emission intensity
  - RCS_Left_Puff / RCS_Right_Puff scale keyframes from discrete actions (1 / 3)
  - Engine_Glow_Light energy and smoke ground-wash scale

Expected JSON schema:
    {
      "scenario": "stage3_mistakes",
      "episode_reward": 265.4,
      "steps": 312,
      "landed": true,
      "frames": [
        {
          "t": 0, "x": 0.01, "y": 1.40, "vx": 0.1, "vy": -0.3,
          "angle": 0.02, "omega": -0.01,
          "left_leg": 0.0, "right_leg": 0.0,
          "action": 2, "reward": 0.5, "cum_reward": 0.5
        }
      ]
    }

Usage (headless CLI):
    blender --background --python blender/import_trajectory.py -- \
        --json artifacts/trajectories/stage3_mistakes.json \
        --blend artifacts/blender/rocket_hero.blend \
        --out-blend artifacts/blender/rocket_stage3.blend \
        --fps 30 --frame-step 1 --scale 6.5

If `--blend` is omitted (or `Rocket_Root` is not in the open scene), the script
automatically imports `build_rocket_scene` from the same folder and builds the
hero scene first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional

import bpy


# Default pad deck height (matches build_rocket_scene.py)
DEFAULT_PLATFORM_DECK_Z = 3.4
DEFAULT_SCALE = 6.5


def _ensure_scene_loaded(blend_path: str) -> None:
    """Open an existing .blend file or build the hero scene from scratch."""
    if blend_path and os.path.exists(blend_path):
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(blend_path))
        return

    if bpy.data.objects.get("Rocket_Root") is not None:
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import build_rocket_scene  # type: ignore

    build_rocket_scene.build_scene()


def _clear_object_animation(obj: Optional[bpy.types.Object]) -> None:
    if obj is not None and obj.animation_data is not None:
        obj.animation_data_clear()


def _get_exhaust_emission_node(mat_name: str, node_name: str):
    mat = bpy.data.materials.get(mat_name)
    if mat is None or not mat.use_nodes:
        return None
    return mat.node_tree.nodes.get(node_name)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def apply_trajectory(
    data: dict,
    scale: float = DEFAULT_SCALE,
    fps: int = 30,
    frame_step: int = 1,
    deck_z: float = DEFAULT_PLATFORM_DECK_Z,
) -> int:
    frames: List[dict] = data.get("frames", [])
    if not frames:
        raise ValueError("Trajectory JSON contains no 'frames' entries.")

    scene = bpy.context.scene
    scene.render.fps = fps

    rocket_root = bpy.data.objects.get("Rocket_Root")
    if rocket_root is None:
        raise RuntimeError("Scene is missing 'Rocket_Root'. Run build_rocket_scene.py first.")

    gimbal = bpy.data.objects.get("Engine_Gimbal")
    plume_core = bpy.data.objects.get("Exhaust_Core_Plume")
    plume_vol = bpy.data.objects.get("Exhaust_Outer_Volume")
    ground_wash = bpy.data.objects.get("Exhaust_GroundWash_Ring")
    glow_light = bpy.data.objects.get("Engine_Glow_Light")
    rcs_left = bpy.data.objects.get("RCS_Left_Puff")
    rcs_right = bpy.data.objects.get("RCS_Right_Puff")
    smoke_emitter = bpy.data.objects.get("Exhaust_Smoke_Emitter")
    leg_pivots = [bpy.data.objects.get(f"Leg_Pivot_{i}") for i in range(4)]

    # Clear previous animations
    for obj in [rocket_root, gimbal, plume_core, plume_vol, ground_wash, glow_light, rcs_left, rcs_right, *leg_pivots]:
        _clear_object_animation(obj)

    core_emit = _get_exhaust_emission_node("Mat_Exhaust_Core", "Exhaust_Emission")
    vol_node = _get_exhaust_emission_node("Mat_Exhaust_Volume", "Exhaust_Volume_Node")

    # Configure particle emission frame range if present
    total_frames = max(1, (len(frames) + frame_step - 1) // frame_step)
    scene.frame_start = 1
    scene.frame_end = total_frames
    if smoke_emitter is not None:
        for mod in smoke_emitter.modifiers:
            if mod.type == "PARTICLE_SYSTEM":
                mod.particle_system.settings.frame_start = 1
                mod.particle_system.settings.frame_end = total_frames

    # Keyframe every `frame_step` sample
    sampled = frames[:: max(1, frame_step)]
    for kf_idx, f in enumerate(sampled, start=1):
        x = float(f.get("x", 0.0))
        y = float(f.get("y", 0.0))
        angle = float(f.get("angle", 0.0))
        left_leg = float(f.get("left_leg", 0.0))
        right_leg = float(f.get("right_leg", 0.0))
        action = int(f.get("action", 0))

        main_on = action == 2
        rcs_l_on = action == 1
        rcs_r_on = action == 3

        # 1. Rocket transform in X-Z landing plane
        world_x = x * scale
        world_z = deck_z + max(0.0, y * scale)
        rocket_root.location = (world_x, 0.0, world_z)
        rocket_root.rotation_euler = (0.0, -angle, 0.0)
        rocket_root.keyframe_insert(data_path="location", frame=kf_idx)
        rocket_root.keyframe_insert(data_path="rotation_euler", frame=kf_idx)

        # 2. Landing leg deployment (fold slightly at high altitude, extend on approach/contact)
        proximity = 1.0 - _smoothstep(0.25, 0.95, y)
        for i, pivot in enumerate(leg_pivots):
            if pivot is None:
                continue
            contact = left_leg if i in (1, 2) else right_leg
            deploy = max(proximity, 1.0 if contact > 0.5 else 0.0)
            fold_angle = math.radians((1.0 - deploy) * -62.0)
            base_yaw = math.radians(i * 90)
            pivot.rotation_euler = (0.0, fold_angle, base_yaw)
            pivot.keyframe_insert(data_path="rotation_euler", frame=kf_idx)

        # 3. Engine gimbal deflection & main exhaust plume
        gimbal_y = math.radians(8.5) if rcs_l_on else (math.radians(-8.5) if rcs_r_on else 0.0)
        if gimbal is not None:
            gimbal.rotation_euler = (0.0, gimbal_y, 0.0)
            gimbal.keyframe_insert(data_path="rotation_euler", frame=kf_idx)

        # Slight high-frequency flicker when engine is on
        flicker = 1.0 + 0.14 * math.sin(kf_idx * 1.9)
        plume_scale = (1.0, 1.0, 1.15 * flicker) if main_on else (0.01, 0.01, 0.01)
        for plume_obj in (plume_core, plume_vol):
            if plume_obj is not None:
                plume_obj.scale = plume_scale
                plume_obj.keyframe_insert(data_path="scale", frame=kf_idx)

        if core_emit is not None:
            core_emit.inputs["Strength"].default_value = 46.0 * flicker if main_on else 0.0
            core_emit.inputs["Strength"].keyframe_insert(data_path="default_value", frame=kf_idx)

        if vol_node is not None and "Emission Strength" in vol_node.inputs:
            vol_node.inputs["Emission Strength"].default_value = 4.2 * flicker if main_on else 0.0
            vol_node.inputs["Emission Strength"].keyframe_insert(data_path="default_value", frame=kf_idx)

        if glow_light is not None and glow_light.data is not None:
            glow_light.data.energy = 7800.0 * flicker if main_on else 0.0
            glow_light.data.keyframe_insert(data_path="energy", frame=kf_idx)

        # 4. RCS cold-gas thruster puffs
        if rcs_left is not None:
            rcs_left.scale = (1.15 * flicker, 1.0, 1.0) if rcs_l_on else (0.01, 0.01, 0.01)
            rcs_left.keyframe_insert(data_path="scale", frame=kf_idx)
        if rcs_right is not None:
            rcs_right.scale = (1.15 * flicker, 1.0, 1.0) if rcs_r_on else (0.01, 0.01, 0.01)
            rcs_right.keyframe_insert(data_path="scale", frame=kf_idx)

        # 5. Ground-wash smoke ring intensifies when thrusting near deck
        near_deck = 1.0 - _smoothstep(0.05, 0.9, y)
        wash_strength = near_deck * (1.25 if main_on else 0.35)
        if ground_wash is not None:
            s = max(0.01, wash_strength)
            ground_wash.location = (world_x, 0.0, 0.0)
            ground_wash.scale = (0.6 + 0.9 * s, 0.6 + 0.9 * s, 0.4 + 0.8 * s)
            ground_wash.keyframe_insert(data_path="location", frame=kf_idx)
            ground_wash.keyframe_insert(data_path="scale", frame=kf_idx)

    scene.frame_set(1)
    return len(sampled)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Import an RL rocket trajectory JSON into Blender.")
    parser.add_argument("--json", type=str, required=True, help="Path to trajectory JSON.")
    parser.add_argument("--blend", type=str, default="", help="Optional base .blend file to open.")
    parser.add_argument("--out-blend", type=str, default="", help="Optional output animated .blend path.")
    parser.add_argument("--render-dir", type=str, default="", help="Optional directory to render PNG sequence.")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE, help="LunarLander -> meters scale.")
    parser.add_argument("--fps", type=int, default=30, help="Timeline FPS.")
    parser.add_argument("--frame-step", type=int, default=1, help="Subsample every N trajectory steps.")
    return parser.parse_args(argv)


def main() -> None:
    args = _parse_args()
    if not os.path.exists(args.json):
        raise FileNotFoundError(f"Trajectory JSON not found: {args.json}")

    with open(args.json, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    _ensure_scene_loaded(args.blend)
    n_kf = apply_trajectory(data, scale=args.scale, fps=args.fps, frame_step=args.frame_step)
    scenario = data.get("scenario", "unknown")
    print(f"[import_trajectory] Applied {n_kf} keyframes for scenario '{scenario}' from {args.json}")

    if args.out_blend:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_blend)), exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out_blend))
        print(f"[import_trajectory] Saved animated blend file: {args.out_blend}")

    if args.render_dir:
        os.makedirs(os.path.abspath(args.render_dir), exist_ok=True)
        bpy.context.scene.render.filepath = os.path.join(os.path.abspath(args.render_dir), f"{scenario}_")
        bpy.ops.render.render(animation=True)
        print(f"[import_trajectory] Rendered animation frames to: {args.render_dir}")


if __name__ == "__main__":
    main()
