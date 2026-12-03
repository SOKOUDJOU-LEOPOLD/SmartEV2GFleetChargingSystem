"""Tests for ACNDepartureModel (envs/departure_models.py, Phase 6, ADR-0009)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from smartev2g.envs.departure_models import (
    ACN_FIT_DEFAULT,
    ACNDepartureModel,
    make_departure_model,
)
from smartev2g.envs.make_env import make_env, resolve_path

FIT = yaml.safe_load(resolve_path(ACN_FIT_DEFAULT).read_text(encoding="utf-8"))
N = 40_000  # draws per check: enough for ±1 percentage point


def _draws(model: ACNDepartureModel, arrival: int, announced: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    return [model.sample(arrival, announced, rng) for _ in range(N)]


def test_hour_of_step_follows_the_episode_clock() -> None:
    m = ACNDepartureModel.from_file(resolve_path(ACN_FIT_DEFAULT))
    assert m.hour_of(0) == 5  # episodes start at 05:00
    assert m.hour_of(4) == 6  # 4 steps of 15 min later
    assert m.hour_of(76) == 0  # 05:00 + 19 h = midnight (episodes run 28 h)


def test_overall_early_rate_matches_the_data() -> None:
    m = ACNDepartureModel.from_file(resolve_path(ACN_FIT_DEFAULT), by_hour=False)
    early = np.mean([r is not None for r in _draws(m, arrival=10, announced=50)])
    assert early == pytest.approx(FIT["p_early"], abs=0.01)


def test_by_hour_rates_follow_the_plug_in_hour() -> None:
    m = ACNDepartureModel.from_file(resolve_path(ACN_FIT_DEFAULT))
    morning = np.mean([r is not None for r in _draws(m, arrival=4, announced=40)])  # 06:00
    afternoon = np.mean([r is not None for r in _draws(m, arrival=40, announced=70)])  # 15:00
    assert morning == pytest.approx(FIT["p_early_by_hour"][6], abs=0.01)
    assert afternoon == pytest.approx(FIT["p_early_by_hour"][15], abs=0.01)
    assert afternoon > morning + 0.2  # the real pattern: afternoon arrivals leave early far more


def test_cut_sizes_follow_the_real_spread() -> None:
    m = ACNDepartureModel.from_file(resolve_path(ACN_FIT_DEFAULT), p_scale=1 / FIT["p_early"],
                                    by_hour=False)  # fmt: skip
    arrival, announced = 0, 1000  # long stay: rounding to whole steps barely matters
    cuts = np.array([(announced - r) / 1000 for r in _draws(m, arrival, announced)])
    q = dict(zip(FIT["cut_quantiles"]["levels"], FIT["cut_quantiles"]["values"], strict=True))
    for level in (0.1, 0.5, 0.9):
        assert np.quantile(cuts, level) == pytest.approx(q[level], abs=0.02)
    assert (cuts > 0.5).mean() > 0.3  # big cuts happen; the uniform 10–50 % rule never does this


def test_real_departure_always_inside_the_stay() -> None:
    m = ACNDepartureModel.from_file(resolve_path(ACN_FIT_DEFAULT), p_scale=3.0)
    for arrival, announced in ((0, 2), (5, 9), (20, 100)):
        for real in _draws(m, arrival, announced):
            if real is not None:
                assert arrival < real < announced


def test_early_sets_are_nested_across_risk_levels() -> None:
    """Same random numbers: every early leaver at half the risk is also early at full risk,
    at the same step (the property ADR-0002 needs to compare worlds on the same days)."""
    path = resolve_path(ACN_FIT_DEFAULT)
    low, high = (ACNDepartureModel.from_file(path, p_scale=s) for s in (0.5, 1.0))
    for a, b in zip(_draws(low, 30, 70), _draws(high, 30, 70), strict=True):
        if a is not None:
            assert b == a


def test_bad_parameters_are_refused() -> None:
    with pytest.raises(ValueError):
        ACNDepartureModel(0.3, cut_levels=[0, 1], cut_values=[0.5, 0.1])  # decreasing
    with pytest.raises(ValueError):
        ACNDepartureModel(0.3, cut_levels=[0.1, 1], cut_values=[0.1, 0.5])  # misses level 0
    with pytest.raises(ValueError):
        ACNDepartureModel(0.3, [0, 1], [0.1, 0.5], p_early_by_hour=[0.3] * 23)


def test_config_hook_builds_both_models() -> None:
    assert make_departure_model({"model": "acn"}).hour_of(0) == 5
    synthetic = make_departure_model({"p_early": 0.1})
    assert synthetic is not None and not isinstance(synthetic, ACNDepartureModel)


def test_acn_departures_in_the_simulator() -> None:
    """End to end: the EV2Gym environment uses the ACN model and early cars leave early."""
    env = make_env(seed=1_000_000, charging_target=0.8, departures={"model": "acn"})
    early, cars = 0, 0
    for day in range(1_000_000, 1_000_020):
        env.reset(seed=day)
        cars += len(env.EVs_profiles)
        for announced, real in env.departure_plan.values():
            assert real < announced
        early += len(env.departure_plan)
    # Between the morning and afternoon rates of the data (cars with very short stays
    # can never leave early, so the share is a bit below the hourly rates).
    assert 0.15 < early / cars < 0.55


def test_acn_test_world_runs_a_policy() -> None:
    """evaluate_model --acn-scale path: the ACN world config plays full days with a policy."""
    from smartev2g.agents.baselines import RandomPolicy
    from smartev2g.agents.train import env_kwargs, load_config
    from smartev2g.eval.evaluate import acn_world_config, evaluate_policy

    cfg = load_config("configs/experiments/p4_arrival.yaml")
    world = acn_world_config(cfg, p_scale=1.0)
    assert world["env"]["departures"] == {"model": "acn", "by_hour": True, "p_scale": 1.0}
    assert cfg["env"]["departures"] is None  # the original config is left untouched
    episodes, cars = evaluate_policy(RandomPolicy(seed=0), [1_000_000, 1_000_001],
                                     env_kwargs(world))  # fmt: skip
    assert episodes["n_early"].sum() > 0
    half = acn_world_config(cfg, p_scale=0.5)
    fewer, _ = evaluate_policy(RandomPolicy(seed=0), [1_000_000, 1_000_001], env_kwargs(half))
    assert fewer["n_early"].sum() <= episodes["n_early"].sum()  # nested: never more early cars


def test_warm_start_teacher_data_with_acn_departures(tmp_path, monkeypatch):
    """The imitation warm start of the real Phase 6 runs (configs/sweeps/p6_acn.yaml):
    the teacher plays days with ACN departures, for RiskAware-ACN (trusts announced
    departures) and for Oracle-ACN (knows real ones, Oracle observation)."""
    from smartev2g.agents import imitation
    from smartev2g.agents.train import env_kwargs, load_config

    monkeypatch.setattr(imitation, "CACHE_DIR", tmp_path)
    acn = {"model": "acn", "by_hour": True, "p_scale": 1.0}
    riskaware = load_config("configs/experiments/p4_arrival.yaml")
    riskaware["env"]["departures"] = acn
    oracle = load_config("configs/experiments/p4_arrival.yaml")
    oracle["env"]["departures"] = acn
    oracle["env"]["state_function"] = "V2G_profit_max_laxity_dayahead_oracle"

    announced = imitation.collect_expert_data(env_kwargs(riskaware), days=2, first_day=900_000,
                                              workers=2)  # fmt: skip
    real = imitation.collect_expert_data(env_kwargs(oracle), days=2, first_day=900_000,
                                         workers=2, expert="optimum-real")  # fmt: skip
    assert len(list(tmp_path.glob("*.npz"))) == 2  # separate caches, no mix-up
    for data in (announced, real):
        assert len(data["rewards"]) > 0
        assert all(np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f")
    # Knowing who really leaves early is worth reward on the same days.
    assert real["rewards"].sum() > announced["rewards"].sum()
