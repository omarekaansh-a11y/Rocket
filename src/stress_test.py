"""Brutal 5-condition stress test benchmark for LunarLander-v3 PPO models.

Evaluates any saved PPO .zip model (wrapper OFF, deterministic) across 5
conditions on 100 fresh seeds each (default: 12000..12099):
1. standard       - default LunarLander-v3
2. heavy_wind     - enable_wind=True, wind_power=15.0, turbulence_power=1.5
3. heavy_gravity  - gravity=-11.5
4. light_gravity  - gravity=-8.0
5. midair_shove   - default env + deterministic lateral impulse kick at step 60

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        .venv/bin/python src/stress_test.py \
        --model models/baseline_seed0.zip \
        --out artifacts/metrics/stress_test_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO

torch.set_num_threads(1)

CONDITIONS: list[tuple[str, dict[str, Any]]] = [
    ("standard", {}),
    ("heavy_wind", {"enable_wind": True, "wind_power": 15.0, "turbulence_power": 1.5}),
    ("heavy_gravity", {"gravity": -11.5}),
    ("light_gravity", {"gravity": -8.0}),
    ("midair_shove", {}),
]


def evaluate_condition(
    model: PPO,
    cond_name: str,
    env_kwargs: dict[str, Any],
    base_seed: int,
    n_episodes: int,
    shove_step: int = 60,
    shove_impulse: float = 12.0,
) -> dict[str, Any]:
    env = gym.make("LunarLander-v3", **env_kwargs)
    rewards: list[float] = []
    steps_list: list[int] = []
    landed_flags: list[bool] = []
    hover_flags: list[bool] = []
    crash_flags: list[bool] = []
    abs_x_final: list[float] = []
    abs_ang_final: list[float] = []

    t0 = time.perf_counter()
    for i in range(n_episodes):
        seed = base_seed + i
        obs, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        step = 0
        cum_rew = 0.0

        # Deterministic shove direction per seed so models are compared identically
        shove_dir = 1.0 if (seed % 2 == 0) else -1.0

        while not (terminated or truncated):
            if cond_name == "midair_shove" and step == shove_step:
                lander = getattr(env.unwrapped, "lander", None)
                if lander is not None:
                    lander.ApplyLinearImpulse(
                        (shove_dir * shove_impulse, 0.0),
                        lander.worldCenter,
                        True,
                    )
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            cum_rew += float(reward)
            step += 1

        hovered = bool(truncated and not terminated)
        # Match project landing definition: both legs down & low speed, or reward >= 200
        landed = bool(
            (not hovered)
            and (
                (obs[6] > 0.5 and obs[7] > 0.5 and abs(obs[2]) < 0.25 and abs(obs[3]) < 0.25)
                or cum_rew >= 200.0
            )
        )
        crashed = bool((not landed) and (not hovered))

        rewards.append(cum_rew)
        steps_list.append(step)
        landed_flags.append(landed)
        hover_flags.append(hovered)
        crash_flags.append(crashed)
        abs_x_final.append(abs(float(obs[0])))
        abs_ang_final.append(abs(float(obs[4])))

    env.close()
    elapsed = time.perf_counter() - t0
    arr = np.asarray(rewards, dtype=np.float64)
    return {
        "condition": cond_name,
        "env_kwargs": env_kwargs,
        "n_episodes": n_episodes,
        "base_seed": base_seed,
        "land_pct": round(100.0 * float(np.mean(landed_flags)), 1),
        "crash_pct": round(100.0 * float(np.mean(crash_flags)), 1),
        "hover_pct": round(100.0 * float(np.mean(hover_flags)), 1),
        "solved_200_pct": round(100.0 * float(np.mean(arr >= 200.0)), 1),
        "mean_reward": round(float(np.mean(arr)), 2),
        "std_reward": round(float(np.std(arr)), 2),
        "min_reward": round(float(np.min(arr)), 2),
        "max_reward": round(float(np.max(arr)), 2),
        "avg_steps": round(float(np.mean(steps_list)), 1),
        "mean_abs_x": round(float(np.mean(abs_x_final)), 3),
        "mean_abs_angle": round(float(np.mean(abs_ang_final)), 3),
        "elapsed_s": round(elapsed, 2),
    }


def format_table(results: list[dict[str, Any]]) -> str:
    header = (
        f"{'Condition':<15} | {'Land%':>6} | {'Crash%':>6} | {'Hover%':>6} | "
        f"{'>=200%':>6} | {'Mean':>7} | {'Min':>7} | {'Max':>7} | {'Steps':>5}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results:
        lines.append(
            f"{r['condition']:<15} | {r['land_pct']:>5.1f}% | {r['crash_pct']:>5.1f}% | "
            f"{r['hover_pct']:>5.1f}% | {r['solved_200_pct']:>5.1f}% | "
            f"{r['mean_reward']:>7.2f} | {r['min_reward']:>7.2f} | {r['max_reward']:>7.2f} | "
            f"{r['avg_steps']:>5.1f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-condition LunarLander-v3 stress test")
    parser.add_argument("--model", required=True, help="Path to saved PPO .zip model")
    parser.add_argument("--out", required=True, help="Output JSON report path")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per condition")
    parser.add_argument("--base-seed", type=int, default=12000, help="Starting seed")
    parser.add_argument("--shove-step", type=int, default=60, help="Step to inject lateral shove")
    parser.add_argument(
        "--shove-impulse",
        type=float,
        default=12.0,
        help="Lateral impulse magnitude in Box2D units",
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[stress_test] Loading {model_path}...")
    model = PPO.load(str(model_path), device="cpu")

    results: list[dict[str, Any]] = []
    for cond_name, kwargs in CONDITIONS:
        print(f"[stress_test] Running {cond_name} ({args.episodes} eps, seeds {args.base_seed}..{args.base_seed + args.episodes - 1})...")
        res = evaluate_condition(
            model=model,
            cond_name=cond_name,
            env_kwargs=kwargs,
            base_seed=args.base_seed,
            n_episodes=args.episodes,
            shove_step=args.shove_step,
            shove_impulse=args.shove_impulse,
        )
        results.append(res)

    table = format_table(results)
    print(f"\n=== Stress Test: {model_path.name} ({args.episodes} eps/cond, wrapper OFF) ===")
    print(table)

    report = {
        "model": str(model_path),
        "n_episodes_per_condition": args.episodes,
        "base_seed": args.base_seed,
        "shove_step": args.shove_step,
        "shove_impulse": args.shove_impulse,
        "conditions": results,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[stress_test] Saved report to {out_path}")


if __name__ == "__main__":
    main()
