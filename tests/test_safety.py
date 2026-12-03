"""Tests for the safety layer (agents/safety.py): hard driver protection on top of any policy."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from smartev2g.agents.baselines import AFAPToTargetPolicy
from smartev2g.agents.safety import SafetyLayer
from smartev2g.agents.train import env_kwargs, load_config
from smartev2g.envs.make_env import resolve_path
from smartev2g.eval.evaluate import evaluate_policy, world_config

DAYS = [2_000_000, 2_000_001, 2_000_002]


class Constant:
    """Worst-case "agent": the same action for every charger at every step."""

    def __init__(self, value: float) -> None:
        self.value, self.name = value, f"const{value:g}"

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs, env):
        return np.full(env.action_space.shape, self.value)


def world(p_early: float) -> dict:
    cfg = load_config(resolve_path("configs/experiments/p4_arrival.yaml"))
    return env_kwargs(world_config(cfg, p_early))


def test_seller_behind_the_layer_still_protects_early_leavers():
    """An agent that sells every car all day leaves early leavers nearly empty; behind
    the layer (deadline = half the announced stay) they leave at target like AFAP-target,
    because early leavers cut at most 50 % of their stay."""
    kw = world(0.5)
    _, raw = evaluate_policy(Constant(-1.0), DAYS, kw)
    _, safe = evaluate_policy(SafetyLayer(Constant(-1.0), deadline=0.5), DAYS, kw)
    _, afap = evaluate_policy(AFAPToTargetPolicy(), DAYS, kw)
    early = lambda df: df[df["early"].astype(bool)]  # noqa: E731
    assert len(early(safe)) > 0
    assert early(raw)["soc_final"].mean() < 0.5
    # Every early leaver that AFAP-target gets to target also reaches it behind the layer.
    reached = early(afap)["soc_final"].to_numpy() >= 0.8 - 1e-3
    assert (early(safe)["soc_final"].to_numpy()[reached] >= 0.8 - 0.01).all()


def test_cap_stops_buying_far_above_target():
    kw = world(0.0)
    _, cars = evaluate_policy(SafetyLayer(Constant(1.0), deadline=1.0, cap=0.03), DAYS, kw)
    assert (cars["soc_final"] <= 0.8 + 0.03 + 0.03).all()  # + EV2Gym's step rounding
    _, free = evaluate_policy(Constant(1.0), DAYS, kw)
    assert free["soc_final"].mean() > cars["soc_final"].mean() + 0.05


def test_deadline_uses_only_the_announced_departure():
    """Car announced 10 → 50 leaves really at 30: the deadline is still from 10 → 50."""
    ev = SimpleNamespace(time_of_arrival=10, time_of_departure=50, location=0)
    env = SimpleNamespace(departure_plan={(0, 10): (50, 30)})
    layer = SafetyLayer(Constant(0.0), deadline=0.5)
    assert layer.deadline_step(ev, env) == 10 + math.ceil(0.5 * 40)


def test_invalid_deadline():
    with pytest.raises(ValueError):
        SafetyLayer(Constant(0.0), deadline=0.0)


def write_fit(tmp_path, p_by_hour):
    """Tiny ACN-style fit: cut uniform on [0, 1) (quantile u -> cut u)."""
    import yaml

    fit = {"p_early_by_hour": p_by_hour,
           "cut_quantiles": {"levels": [0.0, 1.0], "values": [0.0, 0.999]}}  # fmt: skip
    path = tmp_path / "fit.yaml"
    path.write_text(yaml.safe_dump(fit), encoding="utf-8")
    return path


def test_deadlines_from_risk_matches_hand_computed_values(tmp_path):
    """p 0.5, cut uniform: P(leave before share x) = 0.5 × x ≤ 0.05 -> x = 0.1;
    p 0.25 -> x = 0.2; p 0.02 below the risk -> no deadline needed (1.0)."""
    from smartev2g.agents.safety import deadlines_from_risk

    d = deadlines_from_risk(write_fit(tmp_path, [0.5] * 8 + [0.25] * 8 + [0.02] * 8), 0.05)
    assert d[0] == pytest.approx(0.1, abs=1e-3)
    assert d[8] == pytest.approx(0.2, abs=1e-3)
    assert d[16] == 1.0


def test_riskier_hours_get_earlier_deadlines_with_the_acn_fit():
    """Real data: afternoon arrivals leave early about twice as often as morning ones,
    so their deadline must come earlier in the stay."""
    from smartev2g.agents.safety import deadlines_from_risk

    d = deadlines_from_risk(resolve_path("configs/departures/acn_fitted.yaml"), 0.03)
    assert max(d[14:18]) < min(d[5:10])


def test_layer_uses_the_plug_in_hour():
    """Env starts 05:00 with 15-min steps: a car arriving at step 4 plugs in at 06:00,
    one arriving at step 40 at 15:00; each gets its own hour's deadline."""
    import datetime

    by_hour = [1.0] * 24
    by_hour[6], by_hour[15] = 0.5, 0.25
    layer = SafetyLayer(Constant(0.0), deadline_by_hour=by_hour, tag="test")
    env = SimpleNamespace(sim_starting_date=datetime.datetime(2022, 1, 3, 5, 0), timescale=15)
    morning = SimpleNamespace(time_of_arrival=4, time_of_departure=44, location=0)
    afternoon = SimpleNamespace(time_of_arrival=40, time_of_departure=80, location=1)
    assert layer.deadline_step(morning, env) == 4 + 20  # half of a 40-step stay
    assert layer.deadline_step(afternoon, env) == 40 + 10  # a quarter
    assert layer.name == "const0+safety-test"
