"""ACN-Data sessions: from raw API records to "how early do drivers really leave?" (Phase 6).

ACN-Data [R2] logs every charging session at three Caltech/JPL sites. Drivers who used
the mobile app also typed when they planned to leave (`requestedDeparture`). Comparing
that with when they really unplugged (`disconnectTime`) is exactly the "announced vs real
departure" gap our UnexpectedDepartureWrapper simulates, so it lets us replace the
made-up early-departure rule with one measured from real drivers.

Times in the API are strings like "Wed, 25 Apr 2018 11:08:04 GMT" (UTC). We keep them in
UTC and add the local hour (each site's own time zone) for time-of-day patterns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TIME_FORMAT = "%a, %d %b %Y %H:%M:%S GMT"  # RFC 1123, always GMT in ACN-Data


def _utc(values) -> pd.Series:
    """Parse ACN-Data time strings to UTC timestamps (missing -> NaT)."""
    return pd.to_datetime(pd.Series(values), format=TIME_FORMAT, utc=True, errors="coerce")


def _last_input(inputs: list[dict]) -> dict:
    """The driver's most recent app entry (an entry without `modifiedAt` counts as oldest)."""

    def edited_at(u: dict) -> int:
        t = _utc([u.get("modifiedAt")]).iloc[0]
        return -1 if pd.isna(t) else t.value  # .value = nanoseconds since 1970

    return max(inputs, key=edited_at, default={})


def flatten_sessions(records: list[dict]) -> pd.DataFrame:
    """One row per session with the fields we need.

    A driver can edit their request in the app, so `userInputs` is a list; we keep the
    LAST edit (latest `modifiedAt`), which is what the site knew most recently.
    """
    rows = []
    for r in records:
        inputs = r.get("userInputs") or []
        last = _last_input(inputs)
        rows.append({
            "site": r.get("site"),
            "session_id": r.get("sessionID"),
            "user_id": r.get("userID"),
            "timezone": r.get("timezone"),
            "connection_time": r.get("connectionTime"),
            "disconnect_time": r.get("disconnectTime"),
            "done_charging_time": r.get("doneChargingTime"),
            "kwh_delivered": r.get("kWhDelivered"),
            "requested_departure": last.get("requestedDeparture"),
            "minutes_available": last.get("minutesAvailable"),
            "kwh_requested": last.get("kWhRequested"),
            "n_user_inputs": len(inputs),
        })  # fmt: skip
    df = pd.DataFrame(rows)
    for col in ("connection_time", "disconnect_time", "done_charging_time", "requested_departure"):
        df[col] = _utc(df[col]).to_numpy()
    return df


def departure_gaps(df: pd.DataFrame) -> pd.DataFrame:
    """Sessions with a requested departure, plus how early (or late) each driver left.

    - announced_stay_min: plug-in -> the time the driver said they would leave
    - actual_stay_min:    plug-in -> the time they really unplugged
    - early_min:          announced − real departure (> 0 = left EARLY, < 0 = stayed longer)
    - cut_fraction:       early_min / announced_stay_min, the share of the announced stay
                          cut short; the same quantity SyntheticDepartureModel draws
                          uniformly in [cut_min, cut_max]
    Sessions with impossible times (unplug before plug-in, announced stay <= 0) are dropped.
    """
    d = df.dropna(subset=["connection_time", "disconnect_time", "requested_departure"]).copy()
    minutes = pd.Timedelta(minutes=1)
    d["announced_stay_min"] = (d["requested_departure"] - d["connection_time"]) / minutes
    d["actual_stay_min"] = (d["disconnect_time"] - d["connection_time"]) / minutes
    d = d[(d["announced_stay_min"] > 0) & (d["actual_stay_min"] > 0)]
    d["early_min"] = d["announced_stay_min"] - d["actual_stay_min"]
    d["cut_fraction"] = d["early_min"] / d["announced_stay_min"]
    # Plug-in time in the site's own time zone: hour of day (does the early-departure
    # risk depend on the time of day?), weekday and calendar day.
    local = [t.tz_convert(tz) for t, tz in zip(d["connection_time"], d["timezone"], strict=True)]
    d["arrival_hour_local"] = [t.hour for t in local]
    d["weekday_local"] = [t.dayofweek for t in local]  # 0 = Monday ... 6 = Sunday
    d["day_local"] = [t.date() for t in local]
    return d.reset_index(drop=True)


def weekday_only(gaps: pd.DataFrame) -> pd.DataFrame:
    """Keep sessions that start on a local weekday (the simulator only plays weekdays)."""
    return gaps[gaps["weekday_local"] < 5].reset_index(drop=True)


def early_summary(gaps: pd.DataFrame, threshold_min: float) -> dict:
    """Headline numbers: how often real drivers leave early, and by how much.

    `p_early` and the cut fractions of early leavers are the two things
    SyntheticDepartureModel invents (p_early, uniform cut in [0.1, 0.5]); here they are
    measured. Late leavers (stayed longer than announced) are reported but are not part
    of our risk: a car that stays longer only has more time to charge.
    """
    early = gaps["early_min"] >= threshold_min
    late = gaps["early_min"] <= -threshold_min
    cut = gaps.loc[early, "cut_fraction"]
    return {
        "n_sessions": int(len(gaps)),
        "p_early": float(early.mean()),
        "p_on_time": float((~early & ~late).mean()),
        "p_late": float(late.mean()),
        "early_min_median": float(gaps.loc[early, "early_min"].median()),
        "cut_fraction_mean": float(cut.mean()),
        "cut_fraction_p10": float(cut.quantile(0.10)),
        "cut_fraction_p50": float(cut.quantile(0.50)),
        "cut_fraction_p90": float(cut.quantile(0.90)),
        "announced_stay_h_median": float(gaps["announced_stay_min"].median() / 60),
    }


def early_rate_by_hour(gaps: pd.DataFrame, threshold_min: float) -> pd.DataFrame:
    """p_early by local plug-in hour: does the risk depend on the time of day? (Phase 7 A)"""
    g = gaps.assign(early=gaps["early_min"] >= threshold_min)
    out = g.groupby("arrival_hour_local")["early"].agg(["mean", "count"])
    return out.rename(columns={"mean": "p_early", "count": "n_sessions"}).reset_index()


def early_rate_by_day(gaps: pd.DataFrame, threshold_min: float, min_sessions: int) -> pd.DataFrame:
    """p_early per site and local day: do some days have many more early leavers? (Phase 7 B)

    Days with fewer than `min_sessions` app sessions are dropped (a rate from 2 cars is noise).
    """
    g = gaps.assign(early=gaps["early_min"] >= threshold_min)
    out = g.groupby(["site", "day_local"])["early"].agg(["mean", "count"]).reset_index()
    out = out.rename(columns={"mean": "p_early", "count": "n_sessions"})
    return out[out["n_sessions"] >= min_sessions].reset_index(drop=True)


def fit_departure_model(
    gaps: pd.DataFrame, threshold_min: float, min_sessions_per_hour: int, quantile_step: float
) -> dict:
    """Parameters of ACNDepartureModel (envs/departure_models.py), measured from real drivers.

    - p_early:          share of drivers leaving at least `threshold_min` early
    - p_early_by_hour:  the same share for each local plug-in hour 0..23; hours with fewer
                        than `min_sessions_per_hour` sessions use p_early (too few to trust)
    - cut_quantiles:    the cut fraction of early leavers at quantile levels 0, step, ..., 1.
                        The model draws a uniform number u and reads the cut at quantile u
                        ("inverse transform sampling"), which reproduces the real spread of
                        small and large cuts instead of a uniform 10–50 %.
    """
    early = gaps["early_min"] >= threshold_min
    p_all = float(early.mean())
    by_hour = early_rate_by_hour(gaps, threshold_min).set_index("arrival_hour_local")
    hourly = []
    for hour in range(24):
        ok = hour in by_hour.index and by_hour.loc[hour, "n_sessions"] >= min_sessions_per_hour
        hourly.append(round(float(by_hour.loc[hour, "p_early"]) if ok else p_all, 4))
    levels = [round(float(x), 4) for x in np.arange(0.0, 1.0 + quantile_step / 2, quantile_step)]
    cut = gaps.loc[early, "cut_fraction"]
    values = [round(float(v), 4) for v in cut.quantile(levels)]
    return {
        "threshold_min": threshold_min,
        "n_sessions": int(len(gaps)),
        "n_early": int(early.sum()),
        "p_early": round(p_all, 4),
        "p_early_by_hour": hourly,
        "cut_quantiles": {"levels": levels, "values": values},
    }
