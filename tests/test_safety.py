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


def test_risk_deadline_matches_hand_computed_values(tmp_path):
    """Cut fraction uniform on [0, 1), stay 20 steps: leaving before step D has chance
    p × (D − 0.5) / 20. Risk 0.05: p 0.5 -> D = 2; p 0.25 -> D = 4; p 0.02 (below the
    risk) -> no deadline before the announced departure (D = 20)."""
    from smartev2g.agents.safety import RiskDeadline

    rd = RiskDeadline(write_fit(tmp_path, [0.5] * 8 + [0.25] * 8 + [0.02] * 8), 0.05)
    assert rd.steps(0, 20) == 2
    assert rd.steps(8, 20) == 4
    assert rd.steps(16, 20) == 20


def test_risk_deadline_respects_the_bound_at_short_stays():
    """Regression (PR #24 review): ACN fit, risk 0.03, 15:00 arrival, 20-step stay.
    Rounding a share up gave arrival + 3 (3.9 % chance of leaving before it); the
    deadline must be arrival + 2, and the chance must match ACNDepartureModel's own
    draws."""
    from smartev2g.agents.safety import RiskDeadline
    from smartev2g.envs.departure_models import ACNDepartureModel

    fit = resolve_path("configs/departures/acn_fitted.yaml")
    rd = RiskDeadline(fit, 0.03)
    assert rd.steps(15, 20) == 2
    assert rd.leave_before(15, 20, 2) <= 0.03 < rd.leave_before(15, 20, 3)
    model = ACNDepartureModel.from_file(fit)
    arrival = 40  # 05:00 + 40 × 15 min = 15:00
    rng = np.random.default_rng(0)
    real = [model.sample(arrival, arrival + 20, rng) for _ in range(200_000)]
    before = np.mean([r is not None and r < arrival + 3 for r in real])
    assert before == pytest.approx(rd.leave_before(15, 20, 3), abs=0.003)


def test_riskier_hours_get_earlier_deadlines_with_the_acn_fit():
    """Real data: afternoon arrivals leave early about twice as often as morning ones,
    so their deadline must come earlier in the stay (8-hour stay = 32 steps)."""
    from smartev2g.agents.safety import RiskDeadline

    rd = RiskDeadline(resolve_path("configs/departures/acn_fitted.yaml"), 0.03)
    assert max(rd.steps(h, 32) for h in range(14, 18)) < min(rd.steps(h, 32) for h in range(5, 10))


def test_layer_uses_the_plug_in_hour():
    """Env starts 05:00 with 15-min steps: a car arriving at step 4 plugs in at 06:00,
    one arriving at step 40 at 15:00; each gets its own hour's deadline."""
    import datetime

    class ByHour:  # stand-in for RiskDeadline: deadline = hour steps after plug-in
        def steps(self, hour, stay):
            return hour

    layer = SafetyLayer(Constant(0.0), risk_deadline=ByHour(), tag="test")
    env = SimpleNamespace(sim_starting_date=datetime.datetime(2022, 1, 3, 5, 0), timescale=15)
    morning = SimpleNamespace(time_of_arrival=4, time_of_departure=44, location=0)
    afternoon = SimpleNamespace(time_of_arrival=40, time_of_departure=80, location=1)
    assert layer.deadline_step(morning, env) == 4 + 6
    assert layer.deadline_step(afternoon, env) == 40 + 15
    assert layer.name == "const0+safety-test"
