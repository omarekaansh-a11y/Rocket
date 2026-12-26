"""Train PPO agents on LunarLander-v3 with selectable reward wrappers.

Usage example:
    python -m src.train --scenario fixed_potential --timesteps 300000 --seed 0 --record-gif
    python -m src.train --scenario stage2_upright --timesteps 200000 --load-model models/stage1_proximity_seed0.zip
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Callable, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

torch.set_num_threads(1)

from src.evaluate import evaluate_model
from src.wrappers import make_env

SCENARIO_TO_WRAPPER = {
    "none": "none",
    "baseline": "none",
    "time_penalty": "time_penalty",
    "hover_hack": "hover_hack",
    "fixed_potential": "fixed_potential",
    "stage1_proximity": "stage1_proximity",
    "stage2_upright": "stage2_upright",
    "stage3_mistakes": "stage3_mistakes",
}


class CurveLoggerCallback(BaseCallback):
    """Records rolling mean episode reward and length to CSV during training."""

    def __init__(
        self,
        csv_path: Path,
        start_time: float,
        log_interval_steps: int = 2048,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.csv_path = csv_path
        self.start_time = start_time
        self.log_interval_steps = int(log_interval_steps)
        self._last_logged = 0
        self._rows: List[tuple] = []

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timesteps", "ep_rew_mean", "ep_len_mean", "elapsed_sec"])

    def _record_row(self) -> None:
        buf = self.model.ep_info_buffer
        if not buf:
            return
        ep_rew_mean = float(np.mean([ep["r"] for ep in buf]))
        ep_len_mean = float(np.mean([ep["l"] for ep in buf]))
        elapsed = time.perf_counter() - self.start_time
        row = (
            int(self.num_timesteps),
            round(ep_rew_mean, 4),
            round(ep_len_mean, 2),
            round(elapsed, 2),
        )
        self._rows.append(row)
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_logged >= self.log_interval_steps:
            self._last_logged = int(self.num_timesteps)
            self._record_row()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps > self._last_logged:
            self._record_row()


def _make_monitored_env_fn(wrapper_name: str, seed: int) -> Callable:
    def _init():
        env = make_env(wrapper_name=wrapper_name, seed=seed, render_mode=None)
        return Monitor(env)

    return _init


def _build_vec_env(
    wrapper_name: str,
    n_envs: int,
    seed: int,
    vec_env_type: str,
):
    env_fns = [_make_monitored_env_fn(wrapper_name, seed + i) for i in range(n_envs)]
    if vec_env_type == "subproc" and n_envs > 1:
        return SubprocVecEnv(env_fns)
    return DummyVecEnv(env_fns)


def train_scenario(
    scenario: str,
    timesteps: int = 200_000,
    seed: int = 0,
    wrapper_override: Optional[str] = None,
    load_model: Optional[str] = None,
    n_envs: int = 4,
    vec_env_type: str = "dummy",
    learning_rate: float = 3e-4,
    eval_episodes: int = 20,
    record_gif: bool = False,
    root_dir: Optional[Path] = None,
) -> dict:
    """Train, save, and evaluate a PPO model on a single scenario."""
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent.parent

    wrapper_name = (
        wrapper_override
        if wrapper_override is not None
        else SCENARIO_TO_WRAPPER.get(scenario, "none")
    )

    models_dir = root_dir / "models"
    metrics_dir = root_dir / "artifacts" / "metrics"
    traj_dir = root_dir / "artifacts" / "trajectories"
    gif_dir = root_dir / "artifacts" / "gifs"
    video_dir = root_dir / "artifacts" / "videos"

    for d in (models_dir, metrics_dir, traj_dir, gif_dir, video_dir):
        d.mkdir(parents=True, exist_ok=True)

    stem = f"{scenario}_seed{seed}"
    model_path = models_dir / f"{stem}.zip"
    curve_csv = metrics_dir / f"{stem}_curve.csv"
    eval_json = metrics_dir / f"{stem}_eval.json"
    traj_json = traj_dir / f"{scenario}.json"
    gif_path = gif_dir / f"{scenario}.gif" if record_gif else None
    video_path = video_dir / f"{scenario}.mp4" if record_gif else None

    print(
        f"[train] scenario={scenario} wrapper={wrapper_name} "
        f"timesteps={timesteps} seed={seed} n_envs={n_envs} "
        f"load_model={load_model}"
    )

    vec_env = _build_vec_env(
        wrapper_name=wrapper_name,
        n_envs=n_envs,
        seed=seed,
        vec_env_type=vec_env_type,
    )

    try:
        if load_model is not None:
            model = PPO.load(load_model, env=vec_env)
            model.learning_rate = learning_rate
            model.set_random_seed(seed)
            reset_num_timesteps = False
        else:
            # SB3 MlpPolicy default is a 2-layer 64-unit MLP (net_arch=[64, 64]).
            model = PPO(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=learning_rate,
                n_steps=max(256, 2048 // max(1, n_envs)),
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                policy_kwargs={"net_arch": [64, 64]},
                seed=seed,
                verbose=0,
            )
            reset_num_timesteps = True

        t_start = time.perf_counter()
        callback = CurveLoggerCallback(
            csv_path=curve_csv,
            start_time=t_start,
            log_interval_steps=max(1024, n_envs * 512),
        )
        model.learn(
            total_timesteps=timesteps,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
        )
        train_seconds = round(time.perf_counter() - t_start, 2)
        model.save(str(model_path))
    finally:
        vec_env.close()

    print(f"[train] Finished {stem} in {train_seconds:.2f}s. Evaluating wrapper OFF...")

    metrics = evaluate_model(
        model_path=str(model_path),
        scenario=scenario,
        n_episodes=eval_episodes,
        seed=seed + 1000,
        wrapper_name=wrapper_name,
        output_json=str(eval_json),
        trajectory_json=str(traj_json),
        record_gif=record_gif,
        gif_path=str(gif_path) if gif_path is not None else None,
        video_path=str(video_path) if video_path is not None else None,
    )

    metrics["train_seconds"] = train_seconds
    metrics["timesteps"] = int(timesteps)
    metrics["seed"] = int(seed)
    metrics["wrapper"] = wrapper_name
    metrics["load_model"] = str(load_model) if load_model is not None else None
    metrics["curve_csv"] = str(curve_csv.relative_to(root_dir))
    metrics["trajectory_json"] = str(traj_json.relative_to(root_dir))

    eval_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"[train] {scenario}: raw mean={metrics['mean_reward']:.1f} "
        f"(std={metrics['std_reward']:.1f}), solved={metrics['solved']}, "
        f"land={metrics['landing_rate']:.0f}%, hover={metrics['hover_rate']:.0f}%, "
        f"crash={metrics['crash_rate']:.0f}%"
    )
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train PPO on LunarLander-v3 with reward-shaping wrappers."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        required=True,
        choices=list(SCENARIO_TO_WRAPPER.keys()),
        help="Training scenario / wrapper preset.",
    )
    parser.add_argument(
        "--wrapper",
        type=str,
        default=None,
        help="Optional wrapper override (defaults to scenario name).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=200_000,
        help="Total environment timesteps to train.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--load-model",
        type=str,
        default=None,
        help="Path to existing PPO .zip checkpoint for curriculum continuation.",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of vectorized environments (default: 4).",
    )
    parser.add_argument(
        "--vec-env",
        type=str,
        choices=("dummy", "subproc"),
        default="dummy",
        help="Vectorized env backend (default: dummy; subproc for multi-process).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="PPO learning rate (default: 3e-4).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=20,
        help="Number of wrapper-OFF evaluation episodes (default: 20).",
    )
    parser.add_argument(
        "--record-gif",
        action="store_true",
        help="Also render GIF and MP4 of the representative landing episode.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    train_scenario(
        scenario=args.scenario,
        timesteps=args.timesteps,
        seed=args.seed,
        wrapper_override=args.wrapper,
        load_model=args.load_model,
        n_envs=args.n_envs,
        vec_env_type=args.vec_env,
        learning_rate=args.learning_rate,
        eval_episodes=args.eval_episodes,
        record_gif=args.record_gif,
    )


if __name__ == "__main__":
    main()
