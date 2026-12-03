"""Tests for the Phase 6 hedging helpers (eval/hedging.py) and scripts/analyze_p6_hedging.py."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from smartev2g.envs.make_env import REPO_ROOT
from smartev2g.eval.hedging import (
    first_at_target,
    load_world_trajectories,
    margin_by_arrival,
    profile,
)
from smartev2g.eval.plots import plot_hedging

_spec = importlib.util.spec_from_file_location(
    "p6h", REPO_ROOT / "scripts" / "analyze_p6_hedging.py"
)
p6h = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p6h)


def _traj(run: str, margins: list[float], arrival_step: int = 0) -> pd.DataFrame:
    """One car whose margin follows `margins` over ten equal parts of its stay."""
    n = len(margins)
    return pd.DataFrame(
        {
            "run": run,
            "arrival_step": arrival_step,
            "stay_fraction": [(i + 0.5) / n for i in range(n)],
            "margin": margins,
            "energy_kwh": [0.0] * n,
        }
    )


def test_first_at_target_and_peak() -> None:
    early = _traj("early", [-0.2, -0.1, 0.0, 0.05, 0.08, 0.06, 0.03, 0.01, 0.0, 0.0])
    never = _traj("never", [-0.3] * 10)
    out = first_at_target(profile(pd.concat([early, never]))).set_index("run")
    assert out.loc["early", "first_at_target"] == pytest.approx(0.25)  # third tenth of the stay
    assert out.loc["early", "peak_margin"] == pytest.approx(0.08)
    assert math.isnan(out.loc["never", "first_at_target"])


def test_margin_by_arrival_uses_the_episode_clock() -> None:
    # Episodes start at 05:00 with 15-min steps: step 0 = 05:00, step 40 = 15:00.
    morning = _traj("r", [0.1] * 10, arrival_step=0)
    afternoon = _traj("r", [-0.1] * 10, arrival_step=40)
    out = margin_by_arrival(
        pd.concat([morning, afternoon]),
        {"morning": (5, 10), "afternoon": (14, 19)},
        (0.3, 0.7),
        start_minute=300,
        step_minutes=15,
    )
    got = out.set_index("group")["margin"]
    assert got["morning"] == pytest.approx(0.1) and got["afternoon"] == pytest.approx(-0.1)
    assert set(out["car_steps"]) == {4}  # stay fractions 0.35, 0.45, 0.55, 0.65


def test_load_world_trajectories_reads_eval_acn(tmp_path: Path) -> None:
    run = tmp_path / "20990101-000000_x_s0"
    (run / "eval_acn").mkdir(parents=True)
    _traj("ignored", [0.0] * 3).drop(columns="run").to_csv(
        run / "eval_acn" / "test_acn1_trajectories.csv.gz", index=False
    )
    traj = load_world_trajectories([run], "eval_acn", "test_acn1")
    assert len(traj) == 3 and set(traj["run"]) == {run.name}
    with pytest.raises(FileNotFoundError):
        load_world_trajectories([run], "eval", "test_p0.2")


def test_acn_window_from_the_fitted_cut_sizes(tmp_path: Path) -> None:
    fit = tmp_path / "fit.yaml"
    fit.write_text(
        yaml.safe_dump(
            {"cut_quantiles": {"levels": [0.0, 0.1, 0.9, 1.0], "values": [0.0, 0.1, 0.8, 0.95]}}
        )
    )
    # Big cut = leaves early: 90th percentile cut 0.8 -> leaves at 0.2 of the stay.
    assert p6h.acn_window(str(fit), [0.1, 0.9]) == (0.2, 0.9)


def test_paired_by_arrival_removes_what_the_reference_does() -> None:
    rows = []
    for seed in range(3):
        for agent, morning, afternoon in (("Ref", 0.0, -0.2), ("A", 0.1, -0.05)):
            rows += [
                {"agent": agent, "seed": seed, "group": "morning", "margin": morning},
                {"agent": agent, "seed": seed, "group": "afternoon", "margin": afternoon},
            ]
    out = p6h.paired_by_arrival(pd.DataFrame(rows), ["Ref", "A"]).iloc[0]
    assert out["extra_morning"] == pytest.approx(0.1)
    assert out["extra_afternoon"] == pytest.approx(0.15)
    assert out["second_minus_first"] == pytest.approx(0.05)  # A hedges a bit more for afternoons


def test_hedging_plot_with_a_custom_window(tmp_path: Path) -> None:
    prof = profile(_traj("r_s0", [-0.1, 0.0, 0.1, 0.0, 0.0])).assign(agent="A")
    path = tmp_path / "h.png"
    plot_hedging(prof, ["A"], float("nan"), path, window=(0.17, 0.92), world="real ACN")
    assert path.stat().st_size > 0
