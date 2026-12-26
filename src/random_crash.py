"""Baseline random-action crash capture for LunarLander-v3.

Runs 3 episodes with random actions, prints the 8 observation values mapped to
the Google Doc table, and exports:
- artifacts/gifs/random_crash.gif
- artifacts/videos/random_crash.mp4
- artifacts/trajectories/random_crash.json
"""

from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

OBS_LABELS = [
    ("1", "x", "x pos left/right of pad"),
    ("2", "y", "y height above pad"),
    ("3", "vx", "vx sideways speed"),
    ("4", "vy", "vy up/down speed"),
    ("5", "angle", "angle tilt rad"),
    ("6", "omega", "angular speed"),
    ("7", "left_leg", "left leg contact"),
    ("8", "right_leg", "right leg contact"),
]

ACTION_NAMES = {
    0: "NONE",
    1: "LEFT",
    2: "MAIN",
    3: "RIGHT",
}


def format_obs_table(obs: np.ndarray) -> str:
    lines = ["  Obs # | Key       | Description             | Value"]
    lines.append("  ------+-----------+-------------------------+----------")
    for idx, (num, key, desc) in enumerate(OBS_LABELS):
        lines.append(f"  {num:<5} | {key:<9} | {desc:<23} | {float(obs[idx]):+.4f}")
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    gif_path = root / "artifacts" / "gifs" / "random_crash.gif"
    mp4_path = root / "artifacts" / "videos" / "random_crash.mp4"
    traj_path = root / "artifacts" / "trajectories" / "random_crash.json"

    for p in (gif_path, mp4_path, traj_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    n_episodes = 3
    all_rgb_frames: list[np.ndarray] = []
    episode_records: list[dict] = []

    print(f"Running {n_episodes} random episodes in LunarLander-v3...")
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        terminated = False
        truncated = False
        step = 0
        cum_reward = 0.0
        frames_data: list[dict] = []

        print(f"\n=== Episode {ep + 1} (Initial Observation) ===")
        print(format_obs_table(obs))

        # Capture initial frame
        rgb = env.render()
        if rgb is not None:
            all_rgb_frames.append(rgb)

        while not (terminated or truncated):
            action = int(env.action_space.sample())
            next_obs, reward, terminated, truncated, _ = env.step(action)
            reward_f = float(reward)
            cum_reward += reward_f

            frames_data.append(
                {
                    "t": step,
                    "x": float(next_obs[0]),
                    "y": float(next_obs[1]),
                    "vx": float(next_obs[2]),
                    "vy": float(next_obs[3]),
                    "angle": float(next_obs[4]),
                    "omega": float(next_obs[5]),
                    "left_leg": float(next_obs[6]),
                    "right_leg": float(next_obs[7]),
                    "action": action,
                    "reward": reward_f,
                    "cum_reward": float(cum_reward),
                }
            )

            rgb = env.render()
            if rgb is not None:
                all_rgb_frames.append(rgb)

            obs = next_obs
            step += 1

        landed = bool(
            (obs[6] > 0.5 and obs[7] > 0.5 and abs(obs[2]) < 0.2 and abs(obs[3]) < 0.2)
            or cum_reward >= 200.0
        )
        print(
            f"\nEpisode {ep + 1} finished: steps={step}, "
            f"reward={cum_reward:.2f}, landed={landed}"
        )
        print("Final Observation:")
        print(format_obs_table(obs))

        episode_records.append(
            {
                "scenario": "random_crash",
                "episode_reward": float(cum_reward),
                "steps": step,
                "landed": landed,
                "frames": frames_data,
            }
        )

    env.close()

    # Save representative episode (episode 1) trajectory JSON in required schema
    # Use the first episode (or worst crash if preferred; episode 1 is deterministic seed=0)
    chosen = episode_records[0]
    traj_path.write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print(f"\nSaved trajectory JSON: {traj_path} (steps={chosen['steps']}, reward={chosen['episode_reward']:.2f})")

    # Save GIF (subsample slightly if very long to keep size reasonable)
    gif_frames = all_rgb_frames[::2] if len(all_rgb_frames) > 250 else all_rgb_frames
    imageio.mimsave(str(gif_path), gif_frames, fps=25, loop=0)
    print(f"Saved GIF: {gif_path} ({len(gif_frames)} frames, {gif_path.stat().st_size / 1024:.1f} KB)")

    # Save MP4 using imageio-ffmpeg
    with imageio.get_writer(
        str(mp4_path),
        fps=50,
        codec="libx264",
        macro_block_size=1,
    ) as writer:
        for frame in all_rgb_frames:
            writer.append_data(frame)
    print(f"Saved MP4: {mp4_path} ({len(all_rgb_frames)} frames, {mp4_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
