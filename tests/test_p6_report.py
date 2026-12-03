"""End-to-end test of scripts/make_p6_report.py on fake run folders shaped like the real
p6_acn sweep output (eval/ + eval_acn/), with numbers that are easy to check by hand."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from smartev2g.envs.make_env import REPO_ROOT

# Score per day in the ACN 1× world by agent (seed s adds s, the same for every agent,
# so paired differences are exact): Trusting −60, RiskAware p0.2 −55, ACN −50, Oracle −40.
SCORE = {"trusting": -60.0, "riskaware-p0.2": -55.0, "riskaware-acn": -50.0, "oracle-acn": -40.0}
# Share of early leavers below 70 % (%), ACN 1× world.
BELOW = {"trusting": 30.0, "riskaware-p0.2": 20.0, "riskaware-acn": 15.0, "oracle-acn": 0.0}


def _evs(below_pct: float) -> pd.DataFrame:
    """100 early cars, `below_pct` of them leaving at 0.6 (below 70 %), the rest at 0.8."""
    n_low = int(below_pct)
    soc = [0.6] * n_low + [0.8] * (100 - n_low)
    return pd.DataFrame({"early": True, "soc_final": soc, "below_target": [s < 0.78 for s in soc]})


def _fake_run(root: Path, agent: str, seed: int) -> None:
    run = root / f"20990101-000000_p6-acn-lam500-{agent}_s{seed}"
    (run / "eval").mkdir(parents=True)
    (run / "eval_acn").mkdir()
    (run / "config_resolved.yaml").write_text(yaml.safe_dump({"agent": agent}))
    metrics = {"total_profits": -35.0, "reward_departure_penalty": 10.0,
               "pct_evs_met_target": 45.0, "mean_shortfall": 0.02,
               "pct_early_met_target": 50.0, "mean_shortfall_early": 0.04,
               "total_energy_discharged": 180.0}  # fmt: skip
    synth = [{"test_p_early": p, "return": SCORE[agent] + seed + 5, **metrics} for p in (0, 0.2)]
    pd.DataFrame(synth).to_csv(run / "eval" / "test_summary.csv", index=False)
    _evs(BELOW[agent] + 5).to_csv(run / "eval" / "test_p0.2_evs.csv", index=False)
    acn = [{"test_acn_scale": s, "return": SCORE[agent] + seed + (10 if s == 0.5 else 0),
            **metrics} for s in (0.5, 1.0)]  # fmt: skip
    pd.DataFrame(acn).to_csv(run / "eval_acn" / "test_acn_summary.csv", index=False)
    for s in (0.5, 1.0):
        _evs(BELOW[agent]).to_csv(run / "eval_acn" / f"test_acn{s:g}_evs.csv", index=False)


def test_p6_report_end_to_end(tmp_path: Path) -> None:
    results = tmp_path / "results"
    for agent in SCORE:
        for seed in range(3):
            _fake_run(results, agent, seed)
    out = tmp_path / "report"
    groups = [("PPO-Trusting", "trusting"), ("RiskAware p0.2", "riskaware-p0.2"),
              ("RiskAware-ACN", "riskaware-acn"), ("Oracle-ACN", "oracle-acn")]  # fmt: skip
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "make_p6_report.py"),
           "--oracle", "Oracle-ACN", "--out", str(out),
           "--compare", "RiskAware-ACN=RiskAware p0.2"]  # fmt: skip
    for label, variant in groups:
        cmd += ["--group", f"{label}={results}/*_p6-acn-lam500-{variant}_s?"]
    subprocess.run(cmd, check=True, cwd=REPO_ROOT, capture_output=True)

    for name in ("per_run.csv", "summary.csv", "paired.csv", "gap_to_oracle.csv",
                 "results.md", "comparison.png", "run_info.json"):  # fmt: skip
        assert (out / name).stat().st_size > 0, name

    summary = pd.read_csv(out / "summary.csv").set_index(["agent", "world"])
    assert set(summary.index.get_level_values("world")) == {
        "synthetic 0%", "synthetic 20%", "ACN 0.5×", "ACN 1×"}  # fmt: skip
    assert summary.loc[("PPO-Trusting", "ACN 1×"), "return_mean"] == pytest.approx(-59.0)
    assert summary.loc[("RiskAware-ACN", "ACN 1×"), "pct_early_below_70_mean"] == 15.0

    pairs = pd.read_csv(out / "paired.csv")
    row = pairs[
        (pairs["world"] == "ACN 1×") & (pairs["comparison"] == "RiskAware-ACN − PPO-Trusting")
    ]
    assert row["diff_mean"].item() == pytest.approx(10.0) and row["wins"].item() == 3
    extra = pairs[(pairs["world"] == "ACN 1×")
                  & (pairs["comparison"] == "RiskAware-ACN − RiskAware p0.2")]  # fmt: skip
    assert extra["diff_mean"].item() == pytest.approx(5.0)  # −50 vs −55, same seed offset

    gaps = pd.read_csv(out / "gap_to_oracle.csv").set_index(["agent", "world"])
    # Score: Trusting −60, RiskAware-ACN −50, Oracle −40 (+ the same seed offset) -> 50 %.
    assert gaps.loc[("RiskAware-ACN", "ACN 1×"), "score_gap_closed_pct"] == pytest.approx(50.0)
    # Below 70 %: 30 -> 15 -> 0 -> 50 %; RiskAware p0.2: 30 -> 20 -> 0 -> 33 %.
    assert gaps.loc[("RiskAware-ACN", "ACN 1×"), "below70_gap_closed_pct"] == pytest.approx(50.0)
    assert gaps.loc[("RiskAware p0.2", "ACN 1×"), "below70_gap_closed_pct"] == pytest.approx(
        100 / 3
    )
    assert "Oracle-ACN" not in gaps.index.get_level_values("agent")


def test_references_from_evaluate_optimum(tmp_path: Path) -> None:
    """--optimum: AFAP-target / perfect plans read from an evaluate_optimum.py folder,
    in both a synthetic and an ACN world, with early leavers below 70 % from the car files."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p6r", REPO_ROOT / "scripts" / "make_p6_report.py"
    )
    p6r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p6r)
    summary = pd.DataFrame(
        [
            {
                "policy": "AFAP-target",
                "test_p_early": 0.2,
                "test_acn_scale": float("nan"),
                "return": -48.0,
                "total_profits": -47.0,
            },
            {
                "policy": "AFAP-target",
                "test_p_early": float("nan"),
                "test_acn_scale": 1.0,
                "return": -52.0,
                "total_profits": -47.0,
            },
        ]
    )
    summary.to_csv(tmp_path / "test_summary.csv", index=False)
    _evs(0).assign(policy="AFAP-target").to_csv(tmp_path / "test_p0.2_evs.csv", index=False)
    _evs(5).assign(policy="AFAP-target").to_csv(tmp_path / "test_acn1_evs.csv", index=False)
    refs = p6r.references(tmp_path).set_index("world")
    assert set(refs.index) == {"synthetic 20%", "ACN 1×"}
    assert refs.loc["ACN 1×", "agent"] == "AFAP-target (reference)"
    assert refs.loc["ACN 1×", "return_mean"] == -52.0
    assert refs.loc["ACN 1×", "pct_early_below_70_mean"] == 5.0
    assert refs.loc["synthetic 20%", "pct_early_below_70_mean"] == 0.0
