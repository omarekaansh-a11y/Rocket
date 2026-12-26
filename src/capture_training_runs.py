"""Capture sequential PPO training runs in LunarLander-v3 for the live 3D viewer.

Trains PPO (MlpPolicy, 2x64) on a single LunarLander-v3 environment so episode
numbering is exact and sequential. Samples ~180 episodes densely early and
evenly through late training, outputting:
- web/data/training_runs.json
- web/data/training_runs.js  (window.TRAINING_RUNS = {...};)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

# Pin threading before importing torch/numpy to avoid OpenMP spinning on tiny MLPs
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

torch.set_num_threads(1)


class EpisodeRecorderWrapper(gym.Wrapper):
    """Records every completed sequential episode during single-env training."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.episodes: list[dict[str, Any]] = []
        self._ep_num = 0
        self._frames: list[list[float | int]] = []
        self._reward_sum = 0.0
        self._last_obs: np.ndarray | None = None

    def reset(self, **kwargs: Any):
        obs, info = self.env.reset(**kwargs)
        self._frames = []
        self._reward_sum = 0.0
        self._last_obs = obs
        return obs, info

    def step(self, action: Any):
        act_int = int(action) if np.ndim(action) == 0 else int(np.asarray(action).item())
        next_obs, reward, terminated, truncated, info = self.env.step(act_int)
        rew_f = float(reward)
        self._reward_sum += rew_f

        # Compact frame tuple: [x, y, vx, vy, angle, omega, left_leg, right_leg, action, reward]
        self._frames.append(
            [
                round(float(next_obs[0]), 3),
                round(float(next_obs[1]), 3),
                round(float(next_obs[2]), 3),
                round(float(next_obs[3]), 3),
                round(float(next_obs[4]), 3),
                round(float(next_obs[5]), 3),
                round(float(next_obs[6]), 3),
                round(float(next_obs[7]), 3),
                act_int,
                round(rew_f, 3),
            ]
        )
        self._last_obs = next_obs

        if terminated or truncated:
            self._ep_num += 1
            obs = next_obs
            landed = bool(
                (obs[6] > 0.5 and obs[7] > 0.5 and abs(obs[2]) < 0.25 and abs(obs[3]) < 0.25)
                or self._reward_sum >= 200.0
            )
            self.episodes.append(
                {
                    "run": self._ep_num,
                    "reward": round(self._reward_sum, 3),
                    "steps": len(self._frames),
                    "landed": landed,
                    "frames": self._frames,
                }
            )
            self._frames = []
            self._reward_sum = 0.0

        return next_obs, reward, terminated, truncated, info


def select_indices(total: int, target: int = 180) -> list[int]:
    """Keep early episodes densely, then evenly sample up to the end."""
    if total <= target:
        return list(range(total))

    # Dense start: first 25 episodes (or ~14% of target)
    early_n = min(25, total // 5)
    # Keep last 15 episodes densely to showcase final landings
    late_n = min(15, max(5, target // 12))
    mid_target = max(1, target - early_n - late_n)

    early = list(range(early_n))
    late_start = max(early_n, total - late_n)
    late = list(range(late_start, total))

    mid_pool = list(range(early_n, late_start))
    if len(mid_pool) <= mid_target:
        mid = mid_pool
    else:
        # Use nonlinear spacing slightly biased toward earlier transitions
        lin = np.linspace(0.0, 1.0, mid_target)
        # Mild power curve keeps slightly more episodes during learning takeoff
        idx_rel = np.unique(np.round((lin ** 1.1) * (len(mid_pool) - 1)).astype(int))
        mid = [mid_pool[i] for i in idx_rel]

    chosen = sorted(set(early + mid + late))
    return chosen


def estimate_size_bytes(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


def downsample_frames(frames: list[list[float | int]], stride: int) -> list[list[float | int]]:
    if stride <= 1 or len(frames) <= 2:
        return frames
    out = frames[::stride]
    if out[-1] is not frames[-1]:
        out.append(frames[-1])
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_json = root / "web" / "data" / "training_runs.json"
    out_js = root / "web" / "data" / "training_runs.js"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    timesteps = 300_000
    seed = 0
    max_bytes = 3_900_000  # stay safely under 4 MB

    base_env = gym.make("LunarLander-v3")
    recorder = EpisodeRecorderWrapper(base_env)

    print(f"[capture] Training PPO on single LunarLander-v3 env for {timesteps:,} timesteps (seed={seed})...")
    t0 = time.perf_counter()
    model = PPO(
        "MlpPolicy",
        recorder,
        seed=seed,
        verbose=0,
        policy_kwargs=dict(net_arch=[64, 64]),
    )
    model.learn(total_timesteps=timesteps)
    elapsed = time.perf_counter() - t0
    recorder.close()

    all_eps = recorder.episodes
    total_runs = len(all_eps)
    print(f"[capture] Finished in {elapsed:.1f}s ({timesteps / elapsed:.0f} fps). Total sequential runs: {total_runs}")

    if total_runs == 0:
        raise RuntimeError("No completed episodes captured.")

    # Save the trained model too (non-conflicting name)
    model_path = root / "models" / "capture_sequential_seed0.zip"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    # Build compact sampled dataset under 4 MB
    chosen_idxs = select_indices(total_runs, target=180)
    sampled = [all_eps[i] for i in chosen_idxs]

    payload: dict[str, Any] = {
        "total_runs": total_runs,
        "timesteps": timesteps,
        "runs": sampled,
    }

    size_b = estimate_size_bytes(payload)
    if size_b > max_bytes:
        print(f"[capture] Initial JSON size {size_b / 1024 / 1024:.2f} MB > 3.9 MB; downsampling frames 2x...")
        sampled_ds = [
            {
                "run": r["run"],
                "reward": r["reward"],
                "steps": r["steps"],
                "landed": r["landed"],
                "frames": downsample_frames(r["frames"], 2),
            }
            for r in sampled
        ]
        payload["runs"] = sampled_ds
        size_b = estimate_size_bytes(payload)

    if size_b > max_bytes:
        print(f"[capture] Still {size_b / 1024 / 1024:.2f} MB; reducing sample count to 150...")
        chosen_idxs = select_indices(total_runs, target=150)
        payload["runs"] = [
            {
                "run": all_eps[i]["run"],
                "reward": all_eps[i]["reward"],
                "steps": all_eps[i]["steps"],
                "landed": all_eps[i]["landed"],
                "frames": downsample_frames(all_eps[i]["frames"], 2),
            }
            for i in chosen_idxs
        ]
        size_b = estimate_size_bytes(payload)

    if size_b > max_bytes:
        print(f"[capture] Still {size_b / 1024 / 1024:.2f} MB; downsampling frames 3x...")
        payload["runs"] = [
            {
                "run": r["run"],
                "reward": r["reward"],
                "steps": r["steps"],
                "landed": r["landed"],
                "frames": downsample_frames(all_eps[i]["frames"], 3),
            }
            for i, r in zip(chosen_idxs, payload["runs"])
        ]
        size_b = estimate_size_bytes(payload)

    json_str = json.dumps(payload, separators=(",", ":"))
    out_json.write_text(json_str, encoding="utf-8")
    js_str = f"window.TRAINING_RUNS = {json_str};\n"
    out_js.write_text(js_str, encoding="utf-8")

    # Report progression summary
    early_rews = [e["reward"] for e in all_eps[:10]]
    mid_start = total_runs // 2
    mid_rews = [e["reward"] for e in all_eps[max(0, mid_start - 5):mid_start + 5]]
    late_rews = [e["reward"] for e in all_eps[-10:]]
    late_landed = sum(1 for e in all_eps[-10:] if e["landed"])
    sampled_landed = sum(1 for r in payload["runs"] if r["landed"])

    print(f"[capture] Saved {out_json} ({out_json.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[capture] Saved {out_js} ({out_js.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"[capture] Sampled runs: {len(payload['runs'])} / {total_runs} (landed in sample: {sampled_landed})")
    print(f"[capture] Early 10 runs mean reward: {np.mean(early_rews):+.1f}")
    print(f"[capture] Mid 10 runs mean reward:   {np.mean(mid_rews):+.1f}")
    print(f"[capture] Late 10 runs mean reward:  {np.mean(late_rews):+.1f} (landed: {late_landed}/10)")


if __name__ == "__main__":
    main()
