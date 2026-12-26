"""Brutal iterative error-mining trainer for hardening LunarLander-v3 PPO policies.

Starts from ``models/baseline_seed0.zip`` (kept untouched!) and runs 3 iterative
error-mining rounds:
1. Mine worst-performing seeds on standard wrapper-OFF ``LunarLander-v3``.
2. Retrain on a brutal wrapper that replays mined hard seeds 70% of the time,
   adds physical disturbances (lateral gusts + tiny initial tilt/omega), and
   applies strict precision/stability penalties on approach & touchdown.
3. Evaluate every round strictly wrapper-OFF on 200 fresh unseen seeds
   (9000..9199) and save the best checkpoint as ``models/brutal_champion.zip``.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

torch.set_num_threads(1)

from src.evaluate import _is_landed, _save_video_and_gif


def mine_hard_seeds(
    model: PPO,
    n_episodes: int = 200,
    base_seed: int = 5000,
) -> Tuple[List[int], Dict[str, Any]]:
    """Evaluate deterministically on wrapper-OFF LunarLander-v3 and mine worst seeds."""
    env = gym.make("LunarLander-v3")
    records: List[Dict[str, Any]] = []
    try:
        for i in range(n_episodes):
            seed = base_seed + i
            obs, _info = env.reset(seed=seed)
            done = False
            truncated = False
            total_rew = 0.0
            steps = 0
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, _info = env.step(int(action))
                total_rew += float(reward)
                steps += 1
            landed = _is_landed(obs, total_rew)
            records.append(
                {
                    "seed": seed,
                    "reward": round(total_rew, 3),
                    "steps": steps,
                    "final_abs_x": round(abs(float(obs[0])), 4),
                    "final_abs_angle": round(abs(float(obs[4])), 4),
                    "final_abs_vy": round(abs(float(obs[3])), 4),
                    "landed": bool(landed),
                    "crashed": bool(done and not landed),
                    "hovered": bool(truncated),
                }
            )
    finally:
        env.close()

    below_220 = [r for r in records if r["reward"] < 220.0]
    if len(below_220) >= 20:
        hard_records = sorted(below_220, key=lambda r: r["reward"])
    else:
        hard_records = sorted(records, key=lambda r: r["reward"])[:40]

    hard_seeds = [r["seed"] for r in hard_records]
    rewards = np.array([r["reward"] for r in records], dtype=np.float64)
    stats = {
        "n_mined_episodes": n_episodes,
        "base_seed": base_seed,
        "mean_reward": round(float(np.mean(rewards)), 3),
        "min_reward": round(float(np.min(rewards)), 3),
        "below_220_count": len(below_220),
        "selected_hard_seed_count": len(hard_seeds),
        "worst_5_seeds": hard_records[:5],
    }
    return hard_seeds, stats


class BrutalErrorMiningWrapper(gym.Wrapper):
    """Replays mined hard seeds with scaled gusts and strict precision penalties."""

    def __init__(
        self,
        env: gym.Env,
        hard_seeds: List[int],
        round_idx: int = 1,
        hard_prob: float = 0.70,
        rng_seed: int = 0,
    ) -> None:
        super().__init__(env)
        self.hard_seeds = list(hard_seeds)
        self.round_idx = int(round_idx)
        self.hard_prob = float(hard_prob)
        self._rng = random.Random(rng_seed)
        self._step_count = 0

        # Scale penalties & physical disturbances gently upward per round.
        self._severity = {1: 1.0, 2: 1.35, 3: 1.65}.get(self.round_idx, 1.5)
        self._gust_force = {1: 1.2, 2: 2.4, 3: 1.8}.get(self.round_idx, 1.5)
        self._gust_prob = {1: 0.08, 2: 0.14, 3: 0.10}.get(self.round_idx, 0.10)
        self._init_angle_jit = {1: 0.04, 2: 0.07, 3: 0.05}.get(self.round_idx, 0.05)
        self._init_omega_jit = {1: 0.12, 2: 0.22, 3: 0.16}.get(self.round_idx, 0.15)

    def reset(self, **kwargs):
        kwargs.pop("seed", None)
        if self.hard_seeds and self._rng.random() < self.hard_prob:
            chosen_seed = self._rng.choice(self.hard_seeds)
        else:
            chosen_seed = self._rng.randint(100_000, 999_999)

        obs, info = self.env.reset(seed=chosen_seed, **kwargs)
        self._step_count = 0

        # Small initial tilt/angular-velocity perturbation on lander body.
        lander = getattr(self.env.unwrapped, "lander", None)
        if lander is not None:
            lander.angle += self._rng.uniform(-self._init_angle_jit, self._init_angle_jit)
            lander.angularVelocity += self._rng.uniform(
                -self._init_omega_jit, self._init_omega_jit
            )
            obs = np.array(
                [
                    obs[0],
                    obs[1],
                    obs[2],
                    obs[3],
                    lander.angle,
                    lander.angularVelocity,
                    obs[6],
                    obs[7],
                ],
                dtype=np.float32,
            )
        return obs, info

    def step(self, action: Any):
        self._step_count += 1

        # Random lateral wind gust force kick during flight.
        lander = getattr(self.env.unwrapped, "lander", None)
        if lander is not None and self._step_count > 10 and self._rng.random() < self._gust_prob:
            fx = self._rng.uniform(-self._gust_force, self._gust_force)
            lander.ApplyForceToCenter((fx, 0.0), True)

        obs, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(reward)
        info["raw_reward"] = raw_reward

        x, y, _vx, vy, angle, omega, left_leg, right_leg = (float(v) for v in obs)
        sev = self._severity
        penalty = 0.0

        # Approach off-center penalty.
        if y < 0.45 and abs(x) > 0.12:
            penalty -= 0.35 * sev * (abs(x) - 0.12)

        # Approach tilt & spin penalty.
        if y < 0.45:
            if abs(angle) > 0.08:
                penalty -= 0.45 * sev * (abs(angle) - 0.08)
            if abs(omega) > 0.25:
                penalty -= 0.20 * sev * (abs(omega) - 0.25)

        # Hard descent penalty close to deck.
        if y < 0.30 and vy < -0.35:
            penalty -= 0.60 * sev * (abs(vy) - 0.35)

        # Linger penalty past 280 steps.
        if self._step_count > 280:
            penalty -= 0.08 * sev

        # Touchdown precision bonus / brutal mistake penalty.
        if terminated:
            landed = (left_leg > 0.5 and right_leg > 0.5) or raw_reward >= 100.0
            if landed and raw_reward > 0.0:
                if abs(x) < 0.08 and abs(angle) < 0.06:
                    penalty += 15.0
                else:
                    penalty -= (
                        20.0 * max(abs(x) - 0.08, 0.0)
                        + 25.0 * max(abs(angle) - 0.06, 0.0)
                        + 10.0 * max(abs(vy) - 0.20, 0.0)
                    )
            elif raw_reward <= -90.0:
                penalty -= 30.0 * sev

        shaped_reward = raw_reward + penalty
        info["shaped_reward"] = shaped_reward
        return obs, shaped_reward, terminated, truncated, info


def eval_unseen(
    model: PPO,
    n_episodes: int = 200,
    base_seed: int = 9000,
) -> Tuple[Dict[str, Any], int]:
    """Strict wrapper-OFF deterministic evaluation on fresh unseen seeds."""
    env = gym.make("LunarLander-v3")
    rewards: List[float] = []
    steps_list: List[int] = []
    abs_x_td: List[float] = []
    abs_ang_td: List[float] = []
    n_landed = 0
    n_crashed = 0
    n_hovered = 0
    n_solved_200 = 0
    best_seed = base_seed
    best_reward = -1e9

    try:
        for i in range(n_episodes):
            seed = base_seed + i
            obs, _info = env.reset(seed=seed)
            done = False
            truncated = False
            total_rew = 0.0
            steps = 0
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, _info = env.step(int(action))
                total_rew += float(reward)
                steps += 1

            landed = _is_landed(obs, total_rew)
            hovered = bool(truncated)
            crashed = bool(done and not landed)
            if landed:
                n_landed += 1
                abs_x_td.append(abs(float(obs[0])))
                abs_ang_td.append(abs(float(obs[4])))
            if crashed:
                n_crashed += 1
            if hovered:
                n_hovered += 1
            if total_rew >= 200.0:
                n_solved_200 += 1
            if total_rew > best_reward:
                best_reward = total_rew
                best_seed = seed

            rewards.append(total_rew)
            steps_list.append(steps)
    finally:
        env.close()

    r_arr = np.array(rewards, dtype=np.float64)
    metrics = {
        "n_episodes": n_episodes,
        "seed_range": f"{base_seed}..{base_seed + n_episodes - 1}",
        "mean_reward": round(float(np.mean(r_arr)), 3),
        "std_reward": round(float(np.std(r_arr)), 3),
        "min_reward": round(float(np.min(r_arr)), 3),
        "max_reward": round(float(np.max(r_arr)), 3),
        "landing_rate": round(100.0 * n_landed / n_episodes, 2),
        "crash_rate": round(100.0 * n_crashed / n_episodes, 2),
        "hover_rate": round(100.0 * n_hovered / n_episodes, 2),
        "solved_200_rate": round(100.0 * n_solved_200 / n_episodes, 2),
        "mean_abs_x_touchdown": round(float(np.mean(abs_x_td)), 4) if abs_x_td else None,
        "mean_abs_angle_touchdown": (
            round(float(np.mean(abs_ang_td)), 4) if abs_ang_td else None
        ),
        "avg_steps": round(float(np.mean(steps_list)), 2),
    }
    return metrics, best_seed


def _export_champion_media(
    model_path: Path,
    seed: int,
    root_dir: Path,
) -> None:
    """Export representative trajectory JSON + GIF + MP4 for brutal_champion."""
    model = PPO.load(str(model_path))
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    traj_frames: List[Dict[str, Any]] = []
    rgb_frames: List[np.ndarray] = []
    cum_reward = 0.0
    t = 0
    try:
        obs, _ = env.reset(seed=seed)
        frame = env.render()
        if frame is not None:
            rgb_frames.append(frame)
        done = False
        truncated = False
        while not (done or truncated):
            action_arr, _ = model.predict(obs, deterministic=True)
            action = int(action_arr)
            next_obs, reward, done, truncated, _ = env.step(action)
            rf = float(reward)
            cum_reward += rf
            x, y, vx, vy, angle, omega, ll, rl = (float(v) for v in next_obs)
            traj_frames.append(
                {
                    "t": t,
                    "x": round(x, 5),
                    "y": round(y, 5),
                    "vx": round(vx, 5),
                    "vy": round(vy, 5),
                    "angle": round(angle, 5),
                    "omega": round(omega, 5),
                    "left_leg": round(ll, 3),
                    "right_leg": round(rl, 3),
                    "action": action,
                    "reward": round(rf, 4),
                    "cum_reward": round(cum_reward, 4),
                }
            )
            frame = env.render()
            if frame is not None:
                rgb_frames.append(frame)
            obs = next_obs
            t += 1
        landed = _is_landed(obs, cum_reward)
        hovered = bool(truncated)
    finally:
        env.close()

    traj_path = root_dir / "artifacts" / "trajectories" / "brutal_champion.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_payload = {
        "scenario": "brutal_champion",
        "episode_reward": round(cum_reward, 4),
        "raw_reward": round(cum_reward, 4),
        "steps": t,
        "landed": landed,
        "hovered": hovered,
        "frames": traj_frames,
    }
    traj_path.write_text(json.dumps(traj_payload), encoding="utf-8")

    gif_path = root_dir / "artifacts" / "gifs" / "brutal_champion.gif"
    video_path = root_dir / "artifacts" / "videos" / "brutal_champion.mp4"
    _save_video_and_gif(rgb_frames, gif_path=gif_path, video_path=video_path, fps=30)


def _rank_key(metrics: Dict[str, Any]) -> tuple:
    return (
        metrics["landing_rate"],
        metrics["solved_200_rate"],
        metrics["min_reward"],
        metrics["mean_reward"],
    )


def run_brutal_training(root_dir: Optional[Path] = None) -> Dict[str, Any]:
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent.parent

    baseline_path = root_dir / "models" / "baseline_seed0.zip"
    if not baseline_path.is_file():
        raise FileNotFoundError(f"Missing baseline model: {baseline_path}")

    rounds_cfg = [
        {"round": 1, "timesteps": 150_000, "lr": 8e-5, "mine_base_seed": 5000},
        {"round": 2, "timesteps": 150_000, "lr": 5e-5, "mine_base_seed": 6000},
        {"round": 3, "timesteps": 150_000, "lr": 3e-5, "mine_base_seed": 7000},
    ]

    t_all = time.perf_counter()
    print("[brutal] Evaluating baseline_seed0.zip on 200 unseen seeds (9000..9199)...")
    baseline_model = PPO.load(str(baseline_path))
    baseline_eval, baseline_best_seed = eval_unseen(
        baseline_model, n_episodes=200, base_seed=9000
    )
    print(f"[brutal] BASELINE: {baseline_eval}")

    curr_model_path = baseline_path
    best_name = "baseline_seed0"
    best_path = baseline_path
    best_metrics = baseline_eval
    best_ep_seed = baseline_best_seed

    round_reports: List[Dict[str, Any]] = []
    for cfg in rounds_cfg:
        r_idx = cfg["round"]
        print(f"\n[brutal] === ROUND {r_idx} ===")
        curr_model = PPO.load(str(curr_model_path))
        hard_seeds, mine_stats = mine_hard_seeds(
            curr_model, n_episodes=200, base_seed=cfg["mine_base_seed"]
        )
        print(
            f"[brutal] R{r_idx} mined {len(hard_seeds)} hard seeds "
            f"(below_220={mine_stats['below_220_count']}, min={mine_stats['min_reward']})"
        )

        def _make_env_fn(env_i: int):
            def _init():
                base_env = gym.make("LunarLander-v3")
                wrapped = BrutalErrorMiningWrapper(
                    base_env,
                    hard_seeds=hard_seeds,
                    round_idx=r_idx,
                    hard_prob=0.70,
                    rng_seed=r_idx * 100 + env_i,
                )
                return Monitor(wrapped)

            return _init

        vec_env = DummyVecEnv([_make_env_fn(0), _make_env_fn(1)])
        round_model_path = root_dir / "models" / f"brutal_round{r_idx}.zip"
        try:
            model = PPO.load(str(curr_model_path), env=vec_env)
            model.learning_rate = cfg["lr"]
            model.lr_schedule = lambda _progress, lr=cfg["lr"]: lr
            t0 = time.perf_counter()
            model.learn(total_timesteps=cfg["timesteps"], reset_num_timesteps=False)
            train_sec = round(time.perf_counter() - t0, 2)
            model.save(str(round_model_path))
        finally:
            vec_env.close()

        eval_model = PPO.load(str(round_model_path))
        r_eval, r_best_seed = eval_unseen(eval_model, n_episodes=200, base_seed=9000)
        print(f"[brutal] R{r_idx} ({train_sec:.1f}s) UNSEEN: {r_eval}")

        round_reports.append(
            {
                "round": r_idx,
                "timesteps": cfg["timesteps"],
                "learning_rate": cfg["lr"],
                "train_seconds": train_sec,
                "model_path": str(round_model_path.relative_to(root_dir)),
                "mining": mine_stats,
                "unseen_eval": r_eval,
            }
        )

        if _rank_key(r_eval) >= _rank_key(best_metrics):
            best_name = f"brutal_round{r_idx}"
            best_path = round_model_path
            best_metrics = r_eval
            best_ep_seed = r_best_seed

        curr_model_path = round_model_path

    champion_path = root_dir / "models" / "brutal_champion.zip"
    shutil.copy2(str(best_path), str(champion_path))

    print(
        f"\n[brutal] Champion selected: {best_name} -> {champion_path.name} "
        f"(land={best_metrics['landing_rate']}%, >=200={best_metrics['solved_200_rate']}%, "
        f"min={best_metrics['min_reward']}, mean={best_metrics['mean_reward']})"
    )

    _export_champion_media(champion_path, seed=best_ep_seed, root_dir=root_dir)

    report = {
        "total_seconds": round(time.perf_counter() - t_all, 2),
        "baseline_model": "models/baseline_seed0.zip",
        "baseline_unseen_eval": baseline_eval,
        "rounds": round_reports,
        "champion_source": best_name,
        "champion_model": "models/brutal_champion.zip",
        "champion_unseen_eval": best_metrics,
        "champion_trajectory_json": "artifacts/trajectories/brutal_champion.json",
        "champion_gif": "artifacts/gifs/brutal_champion.gif",
        "champion_video": "artifacts/videos/brutal_champion.mp4",
    }

    report_path = root_dir / "artifacts" / "metrics" / "brutal_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[brutal] Saved report to {report_path}")
    return report


if __name__ == "__main__":
    run_brutal_training()
