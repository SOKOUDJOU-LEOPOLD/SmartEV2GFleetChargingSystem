"""How does an agent hedge? (proposal Deliverable 1, item 7)

Hedging = keeping a safety margin because a car MIGHT leave before its announced
time. A hedging agent should (a) bring cars to their target EARLIER in their stay and
(b) sell less energy from a car late in its stay, when early leavers drive off.

To compare cars with different stays we put all of them on one clock:
    stay_fraction = (now − arrival) / (announced departure − arrival)
0 = just arrived, 1 = announced departure. Our early leavers cut 10–50 % of their
announced stay, so they leave between stay_fraction 0.5 and 0.9: the "risk window".

Input: the per-step trajectories written by `scripts/evaluate_model.py --trajectories`
(eval/metrics.py TrajectoryRecorder). Every number is first computed per trained agent
(seed), then averaged over seeds, so the spread shows seed-to-seed variation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RISK_WINDOW = (0.5, 0.9)  # where early leavers leave (cut 10–50 % of the stay)
N_BINS = 10


def load_trajectories(run_dirs: list[Path], p_early: float, split: str = "test") -> pd.DataFrame:
    """Trajectories of several trained agents in one test world, with a `run` column."""
    return load_world_trajectories(run_dirs, "eval", f"{split}_p{p_early:g}")


def load_world_trajectories(run_dirs: list[Path], folder: str, tag: str) -> pd.DataFrame:
    """Same for any test world: <run>/<folder>/<tag>_trajectories.csv.gz, e.g. folder
    "eval_acn", tag "test_acn1" for real ACN departures (Phase 6)."""
    frames = []
    for run in run_dirs:
        # A run folder, or directly one of its eval folders (e.g. eval_safety-d0.5).
        sub = Path(run) if Path(run).name.startswith("eval") else Path(run) / folder
        path = sub / f"{tag}_trajectories.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f"{path} (run evaluate_model.py --trajectories first)")
        df = pd.read_csv(path)
        df.insert(0, "run", sub.parent.name)  # the run, not the eval folder
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _add_columns(traj: pd.DataFrame) -> pd.DataFrame:
    traj = traj.copy()
    traj["sold_kwh"] = (-traj["energy_kwh"]).clip(lower=0)  # energy taken out of the car
    traj["selling"] = traj["energy_kwh"] < -0.02  # same threshold as TradeTracker
    frac = traj["stay_fraction"].clip(0, 0.999)
    traj["stay_bin"] = (frac * N_BINS).astype(int) / N_BINS + 0.5 / N_BINS  # bin centre
    return traj


def profile(traj: pd.DataFrame) -> pd.DataFrame:
    """Per run and stay-fraction bin: mean margin above target, kWh sold, share selling."""
    traj = _add_columns(traj)
    return (
        traj.groupby(["run", "stay_bin"])
        .agg(
            margin=("margin", "mean"),
            sold_kwh=("sold_kwh", "mean"),
            share_selling=("selling", "mean"),
            car_steps=("margin", "size"),
        )
        .reset_index()
    )


def risk_window_summary(traj: pd.DataFrame) -> pd.DataFrame:
    """Per run: behaviour inside the risk window (stay fraction 0.5–0.9).

    - margin: mean battery level above (+) / below (−) the target;
    - pct_at_target: share of car-steps already at or above the target;
    - sold_kwh: mean energy sold per car-step.
    """
    traj = _add_columns(traj)
    lo, hi = RISK_WINDOW
    w = traj[(traj["stay_fraction"] >= lo) & (traj["stay_fraction"] < hi)]
    return (
        w.groupby("run")
        .agg(
            margin=("margin", "mean"),
            pct_at_target=("margin", lambda m: 100 * float(np.mean(m >= -1e-3))),
            sold_kwh=("sold_kwh", "mean"),
            car_steps=("margin", "size"),
        )
        .reset_index()
    )


def over_seeds(per_run: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Mean and std over runs (seeds) of every numeric column."""
    numeric = [c for c in per_run.columns if c not in ("run", *(by or []))]
    if by:
        return per_run.groupby(by)[numeric].agg(["mean", "std"])
    return per_run[numeric].agg(["mean", "std"])


def first_at_target(prof: pd.DataFrame) -> pd.DataFrame:
    """Per run: the first stay-fraction bin where the mean battery reaches the target
    (margin ≥ 0), i.e. how early in the stay the agent fills cars. NaN = never."""
    rows = []
    for run, g in prof.sort_values("stay_bin").groupby("run"):
        reached = g.loc[g["margin"] >= 0, "stay_bin"]
        peak = g.loc[g["margin"].idxmax()]
        rows.append({"run": run, "first_at_target": float(reached.iloc[0]) if len(reached)
                     else float("nan"), "peak_margin": float(peak["margin"]),
                     "peak_at": float(peak["stay_bin"])})  # fmt: skip
    return pd.DataFrame(rows)


def margin_by_arrival(
    traj: pd.DataFrame,
    groups: dict[str, tuple[int, int]],
    stay_window: tuple[float, float],
    start_minute: int,
    step_minutes: int,
) -> pd.DataFrame:
    """Per run and arrival group: mean margin inside `stay_window` of the stay.

    groups: name -> [first hour, last hour + 1) of the car's plug-in clock time, e.g.
    {"morning": (5, 10), "afternoon": (14, 19)}. Steps become clock hours with the episode
    start and step length (EV2Gym config), as in ACNDepartureModel. Used to check whether
    an agent hedges more for arrivals whose real early-leave rate is higher (Phase 6).
    """
    hour = ((start_minute + traj["arrival_step"] * step_minutes) // 60) % 24
    lo, hi = stay_window
    inside = (traj["stay_fraction"] >= lo) & (traj["stay_fraction"] < hi)
    rows = []
    for name, (h0, h1) in groups.items():
        sel = traj[inside & (hour >= h0) & (hour < h1)]
        for run, g in sel.groupby("run"):
            rows.append({"run": run, "group": name, "margin": float(g["margin"].mean()),
                         "car_steps": len(g)})  # fmt: skip
    return pd.DataFrame(rows)
