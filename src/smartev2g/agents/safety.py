"""Safety layer ("action shield") on top of any policy (Phase 5 quick test).

The learning agent decides every step as usual; a simple rule then corrects its
action for each car, using ONLY what the agent may know (the ANNOUNCED departure,
never the hidden real one):

1. Deadline: every car must reach its target by `deadline` × its announced stay
   (e.g. 0.5 = halfway). If charging at full power from now on would only just make
   it, the layer forces charging (least-laxity rule [R1]).
2. After the deadline the agent may not sell a car below its target (selling only the
   part above target), so a car that leaves early is still at target.
3. Optional cap: no charging above target + `cap` (SoC fraction), so no energy is
   bought that the driver takes away unused (PPO overcharged to ~89 % at λ 2000).

Why: PPO's protection is "soft" (learned habits), so a few drivers still slip
through; this makes it "hard" like AFAP-target, while PPO keeps choosing WHEN to buy
before the deadline and how to trade above target. This is the action-shielding idea
of safe RL [R24]. Scenario: car arrives 9:00, announces 17:00, deadline 0.5 → it is at
80 % by 13:00 whatever PPO does; a driver who leaves at 14:00 without warning is safe.
"""

from __future__ import annotations

import math

import numpy as np

from smartev2g.envs.state import departure_seen, steps_to_target


def kwh_per_unit_action(cs, timescale_min: float, selling: bool = False) -> float:
    """Battery kWh moved in one step per 1.0 of action, at most (efficiency ≤ 1).

    EV2Gym turns an action fraction into a current of the CHARGER (fraction × charger
    maximum); the car may then accept less. So the charger's power converts a wanted
    amount of energy into an action that never moves more than that amount."""
    kw = abs(cs.get_min_power()) if selling else cs.get_max_power()
    return kw * timescale_min / 60


class SafetyLayer:
    """Wrap a policy (same `reset` / `act` shape as every policy in this project)."""

    def __init__(self, policy, deadline: float = 0.5, cap: float | None = None,
                 slack_steps: float = 1.0) -> None:  # fmt: skip
        if not 0 < deadline <= 1:
            raise ValueError("deadline must be a share of the announced stay in (0, 1]")
        self.policy = policy
        self.deadline = deadline
        self.cap = cap
        self.slack = slack_steps  # start forcing this many steps early (rounding, losses)
        self.margin = 0.1  # extra share of a full-power step when forcing the last bit
        tag = f"d{deadline:g}" + (f"-cap{cap:g}" if cap is not None else "")
        self.name = f"{policy.name}+safety-{tag}"
        self.n_corrected = 0  # how many actions the layer changed (for the report)

    def reset(self, seed: int) -> None:
        self.policy.reset(seed)

    def deadline_step(self, ev, env) -> int:
        """Step by which the car must be at target: share of its ANNOUNCED stay."""
        stay = departure_seen(env, ev) - ev.time_of_arrival
        return ev.time_of_arrival + math.ceil(self.deadline * stay)

    def act(self, obs: np.ndarray, env) -> np.ndarray:
        action = np.array(self.policy.act(obs, env), dtype=float).reshape(-1)
        base = env.unwrapped
        t, i = base.current_step, 0
        for cs in base.charging_stations:  # same port order as the action vector
            for ev in cs.evs_connected:
                if ev is not None:
                    action[i] = self.correct(action[i], ev, cs, base, t)
                i += 1
        return action

    def correct(self, a: float, ev, cs, env, t: int) -> float:
        before = a
        needed = steps_to_target(ev, cs, env.timescale)  # full-power steps to target
        left = self.deadline_step(ev, env) - t  # steps until the deadline
        if needed > 0 and needed >= left - self.slack:
            # rule 1: must charge now (the rest + a little: EV2Gym delivers slightly less
            # than asked for small currents, see AFAPToTargetPolicy)
            a = max(a, min(1.0, needed + self.margin))
        excess = ev.current_capacity - ev.desired_capacity  # kWh above target
        if a < 0 and left <= 0:  # rule 2: after the deadline sell only what is above target
            a = max(a, -max(0.0, excess) / kwh_per_unit_action(cs, env.timescale, selling=True))
        if self.cap is not None and a > 0:  # rule 3: no buying far above target
            room = ev.desired_capacity + self.cap * ev.battery_capacity - ev.current_capacity
            a = min(a, max(0.0, room) / kwh_per_unit_action(cs, env.timescale))
        if a != before:
            self.n_corrected += 1
        return float(np.clip(a, -1.0, 1.0))
