"""Tests for scripts/make_safety_acn.py (safety layer on real ACN departures)."""

from __future__ import annotations

import importlib.util

import pandas as pd
import pytest

from smartev2g.envs.make_env import REPO_ROOT

_spec = importlib.util.spec_from_file_location("msa", REPO_ROOT / "scripts" / "make_safety_acn.py")
msa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(msa)


def test_afap_reference_scales_only_the_departure_penalty(tmp_path):
    """AFAP-target ignores λ: at λ 1000 its departure penalty doubles, money and
    overload stay. λ 500: money −47, departure penalty 5, score −52.5 -> overload 0.5;
    λ 1000: −47 − 10 − 0.5 = −57.5."""
    ref = tmp_path / "references.csv"
    pd.DataFrame([{"agent": "AFAP-target (reference)", "world": "ACN 1×", "return_mean": -52.5,
                   "total_profits_mean": -47.0, "reward_departure_penalty_mean": 5.0,
                   "pct_early_below_70_mean": 4.9}]).to_csv(ref, index=False)  # fmt: skip
    afap = msa.afap_scores(ref, [500, 1000]).set_index("lambda_dep")
    assert afap.loc[500, "afap_score"] == pytest.approx(-52.5)
    assert afap.loc[1000, "afap_score"] == pytest.approx(-57.5)


def test_summary_counts_seeds_beating_afap():
    """Three seeds at −50, −53, −51 against AFAP-target −52 -> 2 of 3 beat it."""
    per_seed = pd.DataFrame({
        "agent": "A", "lambda_dep": 500, "layer": "d0.1-cap0.03", "world": "ACN 1×",
        "run": ["s0", "s1", "s2"], "score": [-50.0, -53.0, -51.0], "money": -45.0,
        "overload_penalty": 0.1, "departure_penalty": 5.0, "pct_early_below_70": 4.9,
    })  # fmt: skip
    afap = pd.DataFrame([{"world": "ACN 1×", "lambda_dep": 500, "afap_score": -52.0,
                          "afap_money": -47.0, "afap_below_70": 4.9}])  # fmt: skip
    row = msa.summarise(per_seed, afap).iloc[0]
    assert row["seeds_beating_afap"] == 2
    assert row["score_mean"] == pytest.approx(-51.333, abs=1e-3)
