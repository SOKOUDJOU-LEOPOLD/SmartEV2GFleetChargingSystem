"""Who leaves early, and when: models of hidden early departures (Phase 2, ADR-0002).

A departure model looks at one car (its arrival and ANNOUNCED departure) and
returns the step at which it will REALLY leave, or None if it leaves on time.
The agent never sees this; it only sees the announced time (POMDP [R10]).

`SyntheticDepartureModel` (Deliverable 1): with probability `p_early` a car leaves
early; it then cuts a random fraction of its announced stay, uniformly between
`cut_min` and `cut_max` (e.g. 10–50 %). Example: arrives at step 20, announces
step 52 (stay 32 steps), fraction 0.375 -> leaves at step 52 − 12 = 40.
These numbers are PROVISIONAL; Phase 6 replaces them with a model fitted to
ACN-Data (requested vs actual departure times) [R2].

`ACNDepartureModel` (Phase 6, ADR-0009): the same idea with numbers measured from
45,480 real weekday charging sessions: the share of drivers who leave early (overall or
by plug-in hour) and the real spread of how much of the stay they cut.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml


class SyntheticDepartureModel:
    def __init__(self, p_early: float, cut_min: float = 0.1, cut_max: float = 0.5) -> None:
        if not 0 <= p_early <= 1:
            raise ValueError("p_early must be in [0, 1]")
        if not 0 < cut_min <= cut_max < 1:
            raise ValueError("need 0 < cut_min <= cut_max < 1")
        self.p_early = p_early
        self.cut_min, self.cut_max = cut_min, cut_max

    def sample(self, arrival: int, announced: int, rng: np.random.Generator) -> int | None:
        """Hidden real departure step (arrival < real < announced), or None (on time).

        Both random numbers are always drawn, so whether car k leaves early does not
        change the random numbers used for the other cars (same days for every p_early
        given the same generator).
        """
        u_early, u_cut = rng.random(), rng.random()
        stay = announced - arrival
        if u_early >= self.p_early or stay < 2:  # a car must stay at least one step
            return None
        fraction = self.cut_min + u_cut * (self.cut_max - self.cut_min)
        cut = max(1, round(fraction * stay))
        return max(arrival + 1, announced - cut)


class ACNDepartureModel:
    """Hidden early departures with ACN-Data's real numbers [R2] (Phase 6, ADR-0009).

    Same interface and same random draws as SyntheticDepartureModel (two numbers per car,
    always), so it plugs into the environment unchanged. The differences:
    - p_early comes from real drivers: one value for every car, or (by_hour) the value of
      the car's plug-in hour, since afternoon arrivals leave early about twice as often
      as morning arrivals in the data;
    - the cut is read from the real distribution ("inverse transform sampling": the
      uniform number u_cut becomes the cut at quantile u_cut), so small cuts and very
      large ones (a quarter of early leavers cut more than 61 % of their stay) both
      happen, unlike the uniform 10–50 % rule.
    - `p_scale` multiplies every p_early (e.g. 0.5 = half as many early leavers) to test
      the same real behaviour at other risk levels; early sets stay nested across scales.

    Steps are turned into clock hours with the episode start time and step length of the
    EV2Gym config (default 05:00 and 15 min).
    """

    def __init__(
        self,
        p_early: float,
        cut_levels: list[float],
        cut_values: list[float],
        p_early_by_hour: list[float] | None = None,
        p_scale: float = 1.0,
        start_minute: int = 5 * 60,
        step_minutes: int = 15,
    ) -> None:
        if len(cut_levels) != len(cut_values) or cut_levels[0] != 0 or cut_levels[-1] != 1:
            raise ValueError("cut quantiles must cover levels 0..1 with one value per level")
        if np.any(np.diff(cut_values) < 0) or not 0 <= cut_values[0] <= cut_values[-1] < 1:
            raise ValueError("cut values must be increasing and inside [0, 1)")
        if p_early_by_hour is not None and len(p_early_by_hour) != 24:
            raise ValueError("p_early_by_hour needs 24 values (local hours 0..23)")
        hourly = np.full(24, p_early) if p_early_by_hour is None else np.asarray(p_early_by_hour)
        self.p_by_hour = np.clip(hourly * p_scale, 0.0, 1.0)
        self.cut_levels, self.cut_values = np.asarray(cut_levels), np.asarray(cut_values)
        self.start_minute, self.step_minutes = start_minute, step_minutes

    def hour_of(self, step: int) -> int:
        """Clock hour (0..23) of a simulator step."""
        return int((self.start_minute + step * self.step_minutes) // 60) % 24

    def sample(self, arrival: int, announced: int, rng: np.random.Generator) -> int | None:
        """Hidden real departure step (arrival < real < announced), or None (on time)."""
        u_early, u_cut = rng.random(), rng.random()  # always both, as in the synthetic model
        stay = announced - arrival
        if u_early >= self.p_by_hour[self.hour_of(arrival)] or stay < 2:
            return None
        fraction = float(np.interp(u_cut, self.cut_levels, self.cut_values))
        cut = max(1, round(fraction * stay))
        return max(arrival + 1, announced - cut)

    @classmethod
    def from_file(cls, path: str | Path, by_hour: bool = True, p_scale: float = 1.0,
                  **clock: int) -> ACNDepartureModel:  # fmt: skip
        """Build from the YAML written by scripts/analyze_acn.py."""
        fit = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        q = fit["cut_quantiles"]
        return cls(p_early=fit["p_early"], cut_levels=q["levels"], cut_values=q["values"],
                   p_early_by_hour=fit["p_early_by_hour"] if by_hour else None,
                   p_scale=p_scale, **clock)  # fmt: skip


def make_departure_model(
    spec: dict | None, clock: dict | None = None
) -> SyntheticDepartureModel | ACNDepartureModel | None:
    """Departure model from the `env.departures` config section (None = all leave on time).

    `model: synthetic` (default) uses p_early / cut_min / cut_max. `model: acn` uses the
    fitted file (`fit`, default configs/departures/acn_fitted.yaml), with `by_hour`
    (default true) and `p_scale` (default 1). `clock` = {"start_minute", "step_minutes"}
    from the EV2Gym config, needed to know the hour of each step.
    """
    if not spec:
        return None
    if spec.get("model", "synthetic") == "acn":
        from smartev2g.envs.make_env import resolve_path  # local import: avoids a cycle

        return ACNDepartureModel.from_file(
            resolve_path(spec.get("fit", ACN_FIT_DEFAULT)),
            by_hour=spec.get("by_hour", True),
            p_scale=spec.get("p_scale", 1.0),
            **(clock or {}),
        )
    return SyntheticDepartureModel(
        p_early=spec["p_early"], cut_min=spec.get("cut_min", 0.1), cut_max=spec.get("cut_max", 0.5)
    )


ACN_FIT_DEFAULT = "configs/departures/acn_fitted.yaml"
