"""How early do real drivers leave? Requested vs real departure in ACN-Data (Phase 6).

Usage (after scripts/download_acn.py):
    python scripts/analyze_acn.py --config configs/data/acn.yaml

Writes to analysis.out_dir (small summaries only; the raw data stays in data/acn/):
- summary.csv      per site and all sites: p_early, p_late, cut fractions of early
                   leavers, median announced stay (weekdays, sessions with an app request)
- by_hour.csv      p_early by local plug-in hour (all sites)
- by_day.csv       p_early per site and day (days with enough sessions)
- cut_fraction.csv quantiles of the share of the announced stay that early leavers cut
- departures.png   (left) how early or late drivers leave; (right) cut fraction of early
                   leavers vs the synthetic rule's uniform 10–50 %
- by_hour.png      p_early by plug-in hour
- run_info.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from smartev2g.data import acn
from smartev2g.eval.plots import GRID, MUTED, SERIES_COLORS, SURFACE, TEXT, TEXT_2
from smartev2g.utils.run_info import RunInfo


def _axes_style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT_2)
    ax.set_ylabel(ylabel, fontsize=8, color=TEXT_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def plot_departures(gaps: pd.DataFrame, threshold: float, synth: tuple, path: Path) -> None:
    """Left: early_min histogram (hours). Right: cut fraction of early leavers vs synthetic."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE, layout="constrained")
    hours = (gaps["early_min"] / 60).clip(-6, 6)  # long tails folded into the end bins
    axes[0].hist(
        hours, bins=np.arange(-6, 6.25, 0.25), color=SERIES_COLORS[0], edgecolor=SURFACE, lw=0.5
    )
    axes[0].axvline(threshold / 60, color=TEXT_2, ls="--", lw=1)
    axes[0].annotate(
        "left early →",
        (threshold / 60, 0.95),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        fontsize=8,
        color=TEXT_2,
    )
    _axes_style(
        axes[0],
        "Announced − real departure (all app sessions)",
        "Hours (> 0 = left early, < 0 = stayed longer; clipped at ±6 h)",
        "Sessions",
    )

    cut = gaps.loc[gaps["early_min"] >= threshold, "cut_fraction"]
    axes[1].hist(
        cut,
        bins=np.arange(0, 1.025, 0.025),
        density=True,
        color=SERIES_COLORS[1],
        edgecolor=SURFACE,
        lw=0.5,
        label="ACN-Data early leavers",
    )
    lo, hi = synth
    axes[1].plot(
        [lo, lo, hi, hi],
        [0, 1 / (hi - lo), 1 / (hi - lo), 0],
        color=TEXT_2,
        ls="--",
        lw=1.2,
        label=f"synthetic rule (uniform {lo:.0%}–{hi:.0%})",
    )
    axes[1].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _axes_style(
        axes[1],
        "Share of the announced stay cut by early leavers",
        "Cut fraction (0.5 = left halfway through the announced stay)",
        "Density",
    )
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_by_hour(by_hour: pd.DataFrame, overall: float, path: Path, min_n: int) -> None:
    """p_early by local plug-in hour (hours with fewer than min_n sessions greyed out)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6), facecolor=SURFACE, layout="constrained")
    enough = by_hour["n_sessions"] >= min_n
    ax.bar(
        by_hour["arrival_hour_local"],
        100 * by_hour["p_early"],
        color=np.where(enough, SERIES_COLORS[0], GRID),
        width=0.8,
    )
    ax.axhline(100 * overall, color=TEXT_2, ls="--", lw=1)
    ax.annotate(
        f"all hours {overall:.0%}",
        (23.5, 100 * overall),
        xytext=(0, 6),
        va="bottom",
        textcoords="offset points",
        ha="right",
        fontsize=8,
        color=TEXT_2,
    )
    _axes_style(
        ax,
        f"Drivers leaving early, by plug-in hour (grey: < {min_n} sessions)",
        "Local plug-in hour",
        "Left early (%)",
    )
    ax.set_xticks(range(0, 24, 2))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data/acn.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    a = cfg["analysis"]
    out = Path(a["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    info = RunInfo(out, "scripts/analyze_acn.py", args.config, seeds=[], args=vars(args))

    sessions = pd.read_csv(Path(cfg["out_dir"]) / "sessions.csv")
    for col in ("connection_time", "disconnect_time", "requested_departure"):
        sessions[col] = pd.to_datetime(sessions[col], utc=True)
    gaps = acn.departure_gaps(sessions)
    if a["weekdays_only"]:
        gaps = acn.weekday_only(gaps)
    thr = a["early_threshold_min"]

    rows = [{"site": "all", **acn.early_summary(gaps, thr)}]
    rows += [{"site": s, **acn.early_summary(g, thr)} for s, g in gaps.groupby("site")]
    summary = pd.DataFrame(rows)
    summary.insert(
        1,
        "n_sessions_total",
        [len(sessions)] + [int((sessions["site"] == s).sum()) for s in summary["site"][1:]],
    )
    summary.to_csv(out / "summary.csv", index=False)

    by_hour = acn.early_rate_by_hour(gaps, thr)
    by_hour.to_csv(out / "by_hour.csv", index=False)
    by_day = acn.early_rate_by_day(gaps, thr, a["min_sessions_per_day"])
    by_day.to_csv(out / "by_day.csv", index=False)
    cut = gaps.loc[gaps["early_min"] >= thr, "cut_fraction"]
    q = np.round(np.arange(0.05, 1.0, 0.05), 2)
    pd.DataFrame({"quantile": q, "cut_fraction": cut.quantile(q).to_numpy()}).to_csv(
        out / "cut_fraction.csv", index=False
    )

    # The synthetic rule we compare against: configs/experiments/p2_riskaware_ppo.yaml
    # (env.departures cut_min / cut_max), the setting of every Deliverable 1 run.
    plot_departures(gaps, thr, (0.1, 0.5), out / "departures.png")
    plot_by_hour(
        by_hour, summary.loc[0, "p_early"], out / "by_hour.png", a["min_sessions_per_hour"]
    )

    fitted = acn.fit_departure_model(gaps, thr, a["min_sessions_per_hour"], a["cut_quantile_step"])
    fit_path = Path(a["fit_out"])
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# GENERATED by scripts/analyze_acn.py from ACN-Data [R2] (weekdays, sessions with an\n"
        "# app request). Do not edit by hand: re-run the script. Used by ACNDepartureModel.\n"
    )
    fit_path.write_text(header + yaml.safe_dump(fitted, sort_keys=False), encoding="utf-8")

    info.finish(results=summary.loc[0].drop("site").to_dict())
    if "reports" in out.resolve().parts:  # committed to git: leave out the machine's name
        path = out / "run_info.json"  # (same as make_figures.py / make_tradeoff.py)
        data = json.loads(path.read_text())
        data.get("hardware", {}).pop("host", None)
        path.write_text(json.dumps(data, indent=2))
    print(summary.round(3).to_string(index=False))
    print(
        f"daily p_early (days with >= {a['min_sessions_per_day']} sessions): "
        f"mean {by_day['p_early'].mean():.3f}, std {by_day['p_early'].std():.3f}, "
        f"days {len(by_day)}"
    )


if __name__ == "__main__":
    main()
