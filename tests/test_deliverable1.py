"""Tests for the Deliverable 1 tables (src/smartev2g/eval/deliverable1.py).

Small hand-made report folders with numbers that are easy to check by hand.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from smartev2g.eval import deliverable1 as d1
from smartev2g.eval.plots import plot_train_test_heatmaps


def _write_report(folder: Path) -> Path:
    """Trusting / RiskAware / Oracle in two test worlds (0 % and 20 % early)."""
    folder.mkdir(parents=True, exist_ok=True)
    summary = []
    for agent, ret0, ret2 in (("PPO-Trusting", -40.0, -60.0),
                              ("RiskAware p0.2", -42.0, -50.0),
                              ("Oracle p0.2", -41.0, -40.0)):  # fmt: skip
        for p, ret in ((0.0, ret0), (0.2, ret2)):
            row = {"agent": agent, "test_p_early": p, "n_seeds": 10}
            for metric, _, _ in d1.TABLE_METRICS:
                if metric == "pct_early_below_70":
                    continue  # lives in drivers.csv
                row[f"{metric}_mean"], row[f"{metric}_std"], row[f"{metric}_ci95"] = 1.0, 0.1, 0.2
            row["return_mean"] = ret
            if p == 0.0:  # no early leavers in the 0 % world
                row["pct_early_met_target_mean"] = row["mean_shortfall_early_mean"] = math.nan
            summary.append(row)
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
    drivers = pd.DataFrame([
        {"agent": "PPO-Trusting", "test_p_early": 0.2, "pct_early_below_70_mean": 30.0,
         "pct_early_below_70_ci95": 2.0},
        {"agent": "RiskAware p0.2", "test_p_early": 0.2, "pct_early_below_70_mean": 15.0,
         "pct_early_below_70_ci95": 1.0},
        {"agent": "Oracle p0.2", "test_p_early": 0.2, "pct_early_below_70_mean": 0.0,
         "pct_early_below_70_ci95": 0.5},
        # Reference policy only in drivers.csv: must not create a new row.
        {"agent": "AFAP-target", "test_p_early": 0.2, "pct_early_below_70_mean": 0.6,
         "pct_early_below_70_ci95": math.nan},
    ])  # fmt: skip
    drivers.to_csv(folder / "drivers.csv", index=False)
    return folder


def test_load_report_joins_drivers_without_extra_agents(tmp_path: Path) -> None:
    df = d1.load_report(_write_report(tmp_path / "r"))
    assert sorted(df["agent"].unique()) == ["Oracle p0.2", "PPO-Trusting", "RiskAware p0.2"]
    assert d1.value(df, "RiskAware p0.2", 0.2, "pct_early_below_70_mean") == 15.0


def test_heatmap_matrix_difference_to_trusting(tmp_path: Path) -> None:
    df = d1.load_report(_write_report(tmp_path / "r"))
    rows = {"PPO-Trusting": 0.0, "RiskAware p0.2": 0.2}
    diff = d1.heatmap_matrix(df, rows, "return", [0.0, 0.2], relative_to="PPO-Trusting")
    assert diff.loc[0.0].tolist() == [0.0, 0.0]  # reference row is zero by definition
    assert diff.loc[0.2].tolist() == [-2.0, 10.0]  # pays 2 when safe, gains 10 when risky


def test_gap_closed_score_and_below70(tmp_path: Path) -> None:
    df = d1.load_report(_write_report(tmp_path / "r"))
    gap = d1.gap_closed(df, "RiskAware p0.2", "Oracle p0.2", "PPO-Trusting", [0.2]).iloc[0]
    # Score: Trusting −60, RiskAware −50, Oracle −40 -> half the gap.
    assert gap["score_gap_closed_pct"] == pytest.approx(50.0)
    # Below 70 %: 30 -> 15 -> 0, lower is better, still half the gap.
    assert gap["below70_gap_closed_pct"] == pytest.approx(50.0)


def test_results_table_and_markdown(tmp_path: Path) -> None:
    df = d1.load_report(_write_report(tmp_path / "r"))
    table = d1.results_table({500.0: df}, ["PPO-Trusting", "Missing agent"], [0.0, 0.2])
    assert len(table) == 2  # missing agent skipped, two test worlds
    md = d1.results_markdown(table)
    assert "| 500 | PPO-Trusting | -60.0 ± 0.2 |" in md
    assert "—" in md  # early-leaver metrics are empty in the 0 % world


def test_heatmap_figure_is_written(tmp_path: Path) -> None:
    df = d1.load_report(_write_report(tmp_path / "r"))
    rows = {"PPO-Trusting": 0.0, "RiskAware p0.2": 0.2}
    diff = d1.heatmap_matrix(df, rows, "return", [0.0, 0.2], relative_to="PPO-Trusting")
    base = d1.heatmap_matrix(df, rows, "return", [0.0, 0.2]).iloc[0]
    panel = {"title": "Score", "diff": {500: diff}, "base": {500: base},
             "higher_is_better": True, "fmt": "{:+.1f}"}  # fmt: skip
    path = tmp_path / "heatmaps.png"
    plot_train_test_heatmaps([panel], [500], path)
    assert path.stat().st_size > 0
