"""Evaluate saved PPO models on raw LunarLander-v3 (wrapper OFF).

The Google Doc guide emphasizes two critical evaluation rules:
1. Always evaluate with the reward wrapper turned OFF so scores reflect the
   true task rather than inflated shaped rewards.
2. Always average across at least 10 episodes (default: 20) because a single
   lucky landing can hide an unstable policy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from src.wrappers import make_env


def _save_video_and_gif(
    frames: List[np.ndarray],
    gif_path: Optional[Path] = None,
    video_path: Optional[Path] = None,
    fps: int = 30,
) -> None:
    """Save RGB frames as GIF and/or MP4 when imageio is available."""
    if not frames:
        return
    try:
        import imageio.v2 as imageio
    except ImportError:
        try:
            import imageio
        except ImportError:
            print("[evaluate] Warning: imageio not installed; skipping GIF/MP4 export.")
            return

    if gif_path is not None:
        gif_path.parent.mkdir(parents=True, exist_ok=True)
        # Subsample every 2nd frame for reasonable GIF file size.
        gif_frames = frames[::2] if len(frames) > 200 else frames
        imageio.mimsave(str(gif_path), gif_frames, fps=max(1, fps // 2), loop=0)

    if video_path is not None:
        video_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            imageio.mimsave(str(video_path), frames, fps=fps, macro_block_size=1)
        except Exception as exc:
            print(f"[evaluate] Warning: could not write MP4 {video_path}: {exc}")


def _is_landed(obs: np.ndarray, raw_reward: float) -> bool:
    """Determine if an episode ended in a successful landing."""
    left_leg = float(obs[6])
    right_leg = float(obs[7])
    speed = math.hypot(float(obs[2]), float(obs[3]))
    both_legs_slow = left_leg > 0.5 and right_leg > 0.5 and speed < 0.35
    return bool(both_legs_slow or raw_reward >= 200.0)


def _run_episode(
    model: Optional[PPO],
    env: gym.Env,
    seed: int,
    record_frames: bool = False,
) -> Tuple[Dict[str, Any], List[np.ndarray]]:
    """Run a single evaluation episode and return trajectory record + RGB frames."""
    obs, _info = env.reset(seed=seed)
    done = False
    truncated = False
    t = 0
    cum_reward = 0.0
    traj_frames: List[Dict[str, Any]] = []
    rgb_frames: List[np.ndarray] = []

    if record_frames:
        frame = env.render()
        if frame is not None:
            rgb_frames.append(frame)

    last_obs = obs
    while not (done or truncated):
        if model is None:
            action = int(env.action_space.sample())
        else:
            action_arr, _state = model.predict(obs, deterministic=True)
            action = int(action_arr)

        next_obs, reward, done, truncated, _info = env.step(action)
        reward_f = float(reward)
        cum_reward += reward_f

        x, y, vx, vy, angle, omega, left_leg, right_leg = (float(v) for v in next_obs)
        traj_frames.append(
            {
                "t": t,
                "x": round(x, 5),
                "y": round(y, 5),
                "vx": round(vx, 5),
                "vy": round(vy, 5),
                "angle": round(angle, 5),
                "omega": round(omega, 5),
                "left_leg": round(left_leg, 3),
                "right_leg": round(right_leg, 3),
                "action": action,
                "reward": round(reward_f, 4),
                "cum_reward": round(cum_reward, 4),
            }
        )

        if record_frames:
            frame = env.render()
            if frame is not None:
                rgb_frames.append(frame)

        obs = next_obs
        last_obs = next_obs
        t += 1

    landed = _is_landed(last_obs, cum_reward)
    hovered = bool(truncated)
    crashed = bool(done and not landed)

    ep_data = {
        "episode_reward": round(cum_reward, 4),
        "raw_reward": round(cum_reward, 4),
        "steps": t,
        "landed": landed,
        "hovered": hovered,
        "crashed": crashed,
        "seed": seed,
        "frames": traj_frames,
    }
    return ep_data, rgb_frames


def _evaluate_shaped_reward(
    model: Optional[PPO],
    wrapper_name: str,
    n_episodes: int,
    seed: int,
) -> Dict[str, Any]:
    """Optional pass measuring shaped reward with the training wrapper ON."""
    env = make_env(wrapper_name, seed=seed, render_mode=None)
    shaped_rewards: List[float] = []
    raw_rewards: List[float] = []
    try:
        for ep in range(n_episodes):
            obs, _info = env.reset(seed=seed + ep)
            done = False
            truncated = False
            s_total = 0.0
            r_total = 0.0
            while not (done or truncated):
                if model is None:
                    action = int(env.action_space.sample())
                else:
                    action_arr, _state = model.predict(obs, deterministic=True)
                    action = int(action_arr)
                obs, reward, done, truncated, info = env.step(action)
                s_total += float(reward)
                r_total += float(info.get("raw_reward", reward))
            shaped_rewards.append(s_total)
            raw_rewards.append(r_total)
    finally:
        env.close()

    return {
        "shaped_wrapper": wrapper_name,
        "shaped_mean_reward": round(float(np.mean(shaped_rewards)), 3),
        "shaped_std_reward": round(float(np.std(shaped_rewards)), 3),
        "shaped_pass_raw_mean_reward": round(float(np.mean(raw_rewards)), 3),
    }


def _select_representative(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pick the best episode matching the dominant outcome mode."""
    landed = [e for e in episodes if e["landed"]]
    hovered = [e for e in episodes if e["hovered"]]
    crashed = [e for e in episodes if e["crashed"]]

    if len(landed) >= len(hovered) and len(landed) >= len(crashed) and landed:
        return max(landed, key=lambda e: e["raw_reward"])
    if len(hovered) >= len(crashed) and hovered:
        return max(hovered, key=lambda e: e["steps"])
    if crashed:
        return max(crashed, key=lambda e: e["raw_reward"])
    return max(episodes, key=lambda e: e["raw_reward"])


def evaluate_model(
    model_path: Optional[str],
    scenario: str,
    n_episodes: int = 20,
    seed: int = 42,
    wrapper_name: Optional[str] = None,
    output_json: Optional[str] = None,
    trajectory_json: Optional[str] = None,
    record_gif: bool = False,
    gif_path: Optional[str] = None,
    video_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a PPO model (or random policy if ``model_path`` is None).

    Always runs the authoritative evaluation with the wrapper OFF on raw
    ``LunarLander-v3``.
    """
    if n_episodes < 10:
        print(
            f"[evaluate] Warning: n_episodes={n_episodes} < 10. "
            "Google Doc recommends at least 10 episodes."
        )

    model: Optional[PPO] = None
    if model_path is not None:
        model = PPO.load(model_path)

    # Authoritative raw evaluation (wrapper OFF).
    raw_env = make_env("none", seed=seed, render_mode=None)
    episodes: List[Dict[str, Any]] = []
    try:
        for ep in range(n_episodes):
            ep_data, _ = _run_episode(
                model=model,
                env=raw_env,
                seed=seed + ep,
                record_frames=False,
            )
            episodes.append(ep_data)
    finally:
        raw_env.close()

    rewards = np.array([e["raw_reward"] for e in episodes], dtype=np.float64)
    steps_arr = np.array([e["steps"] for e in episodes], dtype=np.float64)
    n_landed = sum(1 for e in episodes if e["landed"])
    n_hovered = sum(1 for e in episodes if e["hovered"])
    n_crashed = sum(1 for e in episodes if e["crashed"])

    mean_reward = float(np.mean(rewards))
    metrics: Dict[str, Any] = {
        "scenario": scenario,
        "model_path": str(model_path) if model_path is not None else "random",
        "wrapper_evaluated_with": "none",
        "n_episodes": int(n_episodes),
        "mean_reward": round(mean_reward, 3),
        "std_reward": round(float(np.std(rewards)), 3),
        "min_reward": round(float(np.min(rewards)), 3),
        "max_reward": round(float(np.max(rewards)), 3),
        "solved": bool(mean_reward >= 200.0),
        "landing_rate": round(100.0 * n_landed / n_episodes, 2),
        "hover_rate": round(100.0 * n_hovered / n_episodes, 2),
        "crash_rate": round(100.0 * n_crashed / n_episodes, 2),
        "avg_steps": round(float(np.mean(steps_arr)), 2),
        "episode_rewards": [round(float(r), 3) for r in rewards],
        "episode_steps": [int(s) for s in steps_arr],
    }

    if wrapper_name is not None and wrapper_name not in ("none", "baseline"):
        shaped_stats = _evaluate_shaped_reward(
            model=model,
            wrapper_name=wrapper_name,
            n_episodes=n_episodes,
            seed=seed,
        )
        metrics.update(shaped_stats)

    best_ep = _select_representative(episodes)
    trajectory_payload = {
        "scenario": scenario,
        "episode_reward": best_ep["episode_reward"],
        "raw_reward": best_ep["raw_reward"],
        "steps": best_ep["steps"],
        "landed": best_ep["landed"],
        "hovered": best_ep["hovered"],
        "frames": best_ep["frames"],
    }

    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if trajectory_json is not None:
        traj_path = Path(trajectory_json)
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        traj_path.write_text(json.dumps(trajectory_payload), encoding="utf-8")

    if record_gif and (gif_path is not None or video_path is not None):
        render_env = make_env("none", seed=best_ep["seed"], render_mode="rgb_array")
        try:
            _ep_render, rgb_frames = _run_episode(
                model=model,
                env=render_env,
                seed=best_ep["seed"],
                record_frames=True,
            )
        finally:
            render_env.close()
        _save_video_and_gif(
            frames=rgb_frames,
            gif_path=Path(gif_path) if gif_path is not None else None,
            video_path=Path(video_path) if video_path is not None else None,
            fps=30,
        )

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PPO LunarLander-v3 model with wrapper OFF."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to saved SB3 PPO .zip model. Omit for random policy.",
    )
    parser.add_argument(
        "--scenario",
        type=str,
        required=True,
        help="Scenario label for output metrics and trajectory.",
    )
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=20,
        help="Number of evaluation episodes (recommended >= 10, default 20).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base evaluation seed.")
    parser.add_argument(
        "--wrapper",
        type=str,
        default=None,
        help="Optional wrapper name to also measure shaped reward (wrapper ON).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Path to write evaluation metrics JSON.",
    )
    parser.add_argument(
        "--trajectory-json",
        type=str,
        default=None,
        help="Path to write representative trajectory JSON.",
    )
    parser.add_argument(
        "--record-gif",
        action="store_true",
        help="Record representative episode as GIF and MP4.",
    )
    parser.add_argument("--gif-path", type=str, default=None, help="Output GIF path.")
    parser.add_argument("--video-path", type=str, default=None, help="Output MP4 path.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    metrics = evaluate_model(
        model_path=args.model,
        scenario=args.scenario,
        n_episodes=args.n_episodes,
        seed=args.seed,
        wrapper_name=args.wrapper,
        output_json=args.output_json,
        trajectory_json=args.trajectory_json,
        record_gif=args.record_gif,
        gif_path=args.gif_path,
        video_path=args.video_path,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("episode_rewards", "episode_steps")}, indent=2))


if __name__ == "__main__":
    main()
