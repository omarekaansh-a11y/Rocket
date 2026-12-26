"""Aggregate RL trajectories and metrics for the Three.js live web viewer.

Writes both:
- ``web/data/runs.json`` (standard JSON for HTTP serving)
- ``web/data/runs.js``   (``window.ROCKET_RUNS = ...;`` for zero-CORS ``file://`` loading)
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

SCENARIO_ORDER = [
    "random_crash",
    "baseline",
    "none",
    "time_penalty",
    "stage1_proximity",
    "stage2_upright",
    "stage3_mistakes",
    "hover_hack",
    "fixed_potential",
]


def _load_curve_csv(path: Path) -> List[Dict[str, float]]:
    points: List[Dict[str, float]] = []
    if not path.is_file():
        return points
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                points.append(
                    {
                        "timesteps": int(float(row["timesteps"])),
                        "ep_rew_mean": float(row["ep_rew_mean"]),
                        "ep_len_mean": float(row.get("ep_len_mean", 0.0)),
                        "elapsed_sec": float(row.get("elapsed_sec", 0.0)),
                    }
                )
            except (KeyError, ValueError):
                continue
    return points


def _order_key(name: str) -> tuple:
    if name in SCENARIO_ORDER:
        return (0, SCENARIO_ORDER.index(name), name)
    return (1, len(SCENARIO_ORDER), name)


def export_web_data(root_dir: Path | None = None) -> Dict[str, Any]:
    """Read artifacts and write ``web/data/runs.json`` and ``web/data/runs.js``."""
    if root_dir is None:
        root_dir = Path(__file__).resolve().parent.parent

    traj_dir = root_dir / "artifacts" / "trajectories"
    metrics_dir = root_dir / "artifacts" / "metrics"
    out_dir = root_dir / "web" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    trajectories: Dict[str, Dict[str, Any]] = {}
    if traj_dir.is_dir():
        for path in sorted(traj_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                scenario = str(data.get("scenario", path.stem))
                trajectories[scenario] = data
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[export_web_data] Skipping bad trajectory {path}: {exc}")

    metrics_by_scenario: Dict[str, Dict[str, Any]] = {}
    if metrics_dir.is_dir():
        for path in sorted(metrics_dir.glob("*_eval.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                scenario = str(data.get("scenario", path.stem.replace("_eval", "")))
                # Keep the most recent / highest mean_reward if multiple seeds exist.
                prev = metrics_by_scenario.get(scenario)
                if prev is None or data.get("mean_reward", -1e9) > prev.get("mean_reward", -1e9):
                    metrics_by_scenario[scenario] = data
            except (OSError, json.JSONDecodeError) as exc:
                print(f"[export_web_data] Skipping bad metrics {path}: {exc}")

    curves_by_scenario: Dict[str, List[Dict[str, float]]] = {}
    if metrics_dir.is_dir():
        for path in sorted(metrics_dir.glob("*_curve.csv")):
            stem = path.stem.replace("_curve", "")
            # Strip trailing _seed<N> when matching scenario name.
            if "_seed" in stem:
                scenario = stem.rsplit("_seed", 1)[0]
            else:
                scenario = stem
            curve = _load_curve_csv(path)
            if curve and scenario not in curves_by_scenario:
                curves_by_scenario[scenario] = curve

    all_names = sorted(
        set(trajectories.keys()) | set(metrics_by_scenario.keys()),
        key=_order_key,
    )

    runs: List[Dict[str, Any]] = []
    for name in all_names:
        traj = trajectories.get(name, {})
        metric = metrics_by_scenario.get(name, {})
        curve = curves_by_scenario.get(name, [])

        runs.append(
            {
                "scenario": name,
                "metrics": metric,
                "curve": curve,
                "trajectory": traj,
            }
        )

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "env": "LunarLander-v3",
        "scenarios": [r["scenario"] for r in runs],
        "runs": runs,
    }

    runs_json_path = out_dir / "runs.json"
    runs_js_path = out_dir / "runs.js"

    serialized = json.dumps(payload, separators=(",", ":"))
    runs_json_path.write_text(serialized, encoding="utf-8")
    runs_js_path.write_text(
        f"window.ROCKET_RUNS = {serialized};\n",
        encoding="utf-8",
    )

    print(
        f"[export_web_data] Exported {len(runs)} scenario(s) to "
        f"{runs_json_path} and {runs_js_path}"
    )
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate RL trajectories and metrics into web/data/runs.{json,js}."
    )
    parser.add_argument(
        "--root-dir",
        type=str,
        default=None,
        help="Optional repository root directory override.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    root = Path(args.root_dir) if args.root_dir else None
    export_web_data(root_dir=root)


if __name__ == "__main__":
    main()
