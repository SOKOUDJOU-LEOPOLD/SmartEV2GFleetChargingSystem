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
