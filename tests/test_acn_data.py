"""Tests for ACN-Data parsing (src/smartev2g/data/acn.py), on hand-made sessions."""

from __future__ import annotations

import pytest

from smartev2g.data.acn import departure_gaps, flatten_sessions


def _session(sid: str, plug: str, unplug: str, inputs: list[dict] | None) -> dict:
    return {
        "site": "caltech", "sessionID": sid, "userID": "u1",
        "timezone": "America/Los_Angeles", "connectionTime": plug,
        "disconnectTime": unplug, "doneChargingTime": unplug, "kWhDelivered": 5.0,
        "userInputs": inputs,
    }  # fmt: skip


SESSIONS = [
    # Plugs in 16:00 UTC (08:00 in LA), says 20:00, leaves 18:00: 2 h early of a 4 h stay.
    _session("early", "Mon, 01 Apr 2019 16:00:00 GMT", "Mon, 01 Apr 2019 18:00:00 GMT", [
        {"requestedDeparture": "Mon, 01 Apr 2019 19:00:00 GMT",
         "modifiedAt": "Mon, 01 Apr 2019 16:01:00 GMT", "minutesAvailable": 180},
        # Later edit: the driver changed the plan to 20:00. This one must be used.
        {"requestedDeparture": "Mon, 01 Apr 2019 20:00:00 GMT",
         "modifiedAt": "Mon, 01 Apr 2019 16:30:00 GMT", "minutesAvailable": 240},
    ]),
    # Says 18:00, stays until 19:00: left LATE (negative early_min).
    _session("late", "Mon, 01 Apr 2019 16:00:00 GMT", "Mon, 01 Apr 2019 19:00:00 GMT", [
        {"requestedDeparture": "Mon, 01 Apr 2019 18:00:00 GMT",
         "modifiedAt": "Mon, 01 Apr 2019 16:01:00 GMT"},
    ]),
    # No app input: kept by flatten_sessions, dropped by departure_gaps.
    _session("noinput", "Mon, 01 Apr 2019 16:00:00 GMT", "Mon, 01 Apr 2019 17:00:00 GMT", None),
    # Requested departure before plug-in: impossible, dropped.
    _session("broken", "Mon, 01 Apr 2019 16:00:00 GMT", "Mon, 01 Apr 2019 17:00:00 GMT", [
        {"requestedDeparture": "Mon, 01 Apr 2019 15:00:00 GMT"},
    ]),
]  # fmt: skip


def test_flatten_keeps_every_session_and_uses_last_edit() -> None:
    df = flatten_sessions(SESSIONS)
    assert len(df) == 4
    early = df.set_index("session_id").loc["early"]
    assert early["requested_departure"].hour == 20  # latest edit, not the first one
    assert early["n_user_inputs"] == 2
    assert df.set_index("session_id")["requested_departure"].isna()["noinput"]


def test_departure_gaps_early_late_and_dropped() -> None:
    gaps = departure_gaps(flatten_sessions(SESSIONS)).set_index("session_id")
    assert sorted(gaps.index) == ["early", "late"]
    assert gaps.loc["early", "announced_stay_min"] == 240
    assert gaps.loc["early", "early_min"] == 120
    assert gaps.loc["early", "cut_fraction"] == pytest.approx(0.5)
    assert gaps.loc["late", "early_min"] == -60  # stayed an hour longer than announced
    assert gaps.loc["early", "arrival_hour_local"] == 9  # 16:00 UTC = 09:00 PDT (1 April)


def test_early_summary_and_rates() -> None:
    from smartev2g.data.acn import early_rate_by_day, early_rate_by_hour, early_summary

    gaps = departure_gaps(flatten_sessions(SESSIONS))
    s = early_summary(gaps, threshold_min=15)
    assert s["n_sessions"] == 2
    assert s["p_early"] == 0.5 and s["p_late"] == 0.5 and s["p_on_time"] == 0.0
    assert s["cut_fraction_p50"] == pytest.approx(0.5)
    by_hour = early_rate_by_hour(gaps, 15)
    assert by_hour["n_sessions"].sum() == 2
    assert early_rate_by_day(gaps, 15, min_sessions=3).empty  # 2 sessions < 3: too noisy
    assert early_rate_by_day(gaps, 15, min_sessions=2)["p_early"].tolist() == [0.5]


def test_fit_departure_model_shapes_and_fallback() -> None:
    from smartev2g.data.acn import fit_departure_model

    gaps = departure_gaps(flatten_sessions(SESSIONS))
    fit = fit_departure_model(gaps, threshold_min=15, min_sessions_per_hour=1, quantile_step=0.5)
    assert fit["p_early"] == 0.5 and fit["n_early"] == 1
    assert len(fit["p_early_by_hour"]) == 24
    assert fit["p_early_by_hour"][9] == 0.5  # both test sessions plug in at 09:00 local
    assert fit["p_early_by_hour"][3] == 0.5  # no sessions at 03:00: falls back to p_early
    assert fit["cut_quantiles"] == {"levels": [0.0, 0.5, 1.0], "values": [0.5, 0.5, 0.5]}
