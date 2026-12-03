"""Phase 6 figures and tables: the four agents tested on REAL early departures (ADR-0009).

Usage (after the p6_acn sweep, configs/sweeps/p6_acn.yaml):
    G() { echo "$1=results/*_p4-arrival-lam500-$2_s?"; }   # runs are named by the config
    python scripts/make_p6_report.py \
        --group "$(G PPO-Trusting trusting)" --group "$(G 'RiskAware p0.2' riskaware-p0.2)" \
        --group "$(G RiskAware-ACN riskaware-acn)" --group "$(G Oracle-ACN oracle-acn)" \
        --oracle Oracle-ACN --compare "RiskAware-ACN=RiskAware p0.2" \
        --optimum results/<run>_optimum-test-lamdep500-arrivaltarget --out reports/p6-acn-results
    (references: scripts/evaluate_optimum.py --config configs/experiments/p4_arrival.yaml
     --set env.reward_kwargs.lambda_dep=500 --p-early 0 0.2 --acn-scale 0.5 1)

The FIRST group is the reference (PPO-Trusting). Each run is read from its eval/ folder
(synthetic worlds: test_summary.csv, test_p<p>_evs.csv) and eval_acn/ folder (ACN worlds:
test_acn_summary.csv, test_acn<s>_evs.csv). Writes to --out:
- per_run.csv      one row per agent, seed and test world
- summary.csv      mean, std and 95 % CI over seeds per agent and world (incl. % of early
                   leavers driving off below 70 %)
- paired.csv       every agent − the reference (and each --compare pair) on the same
                   seed, per world: difference,
                   95 % CI, wins, t-test p, Holm-corrected over the whole table
- gap_to_oracle.csv  share of the reference → Oracle gap each agent closes, per world
- results.md       the main table (score, money, early leavers below 70 %) per world,
                   with AFAP-target and the perfect plans if --optimum is given
- references.csv   those references (one deterministic run each; --optimum)
- comparison.png   score and early leavers below 70 %, every agent in every world
- run_info.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

from smartev2g.eval.plots import GRID, MUTED, SERIES_COLORS, SURFACE, TEXT, TEXT_2, ci95
from smartev2g.utils.run_info import RunInfo

_spec = importlib.util.spec_from_file_location("mf", Path(__file__).with_name("make_figures.py"))
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

BELOW_70 = "pct_early_below_70"  # from mf.car_stats: early leavers driving off below 70 %


def world_name(kind: str, value: float) -> str:
    """Readable test-world label, e.g. 'synthetic 20 %' or 'ACN 1.0×'."""
    return f"synthetic {value:.0%}" if kind == "synthetic" else f"ACN {value:g}×"


def world_order(name: str) -> tuple:
    """Synthetic worlds first (by rate), then ACN worlds (by scale)."""
    kind, value = name.split(" ", 1)
    number = float(re.sub(r"[^\d.]", "", value))
    return (kind != "synthetic", number)


def read_run(agent: str, run: Path) -> list[dict]:
    """Every test world of one run: summary metrics + battery levels of early leavers."""
    sources = [
        ("synthetic", run / "eval" / "test_summary.csv", "test_p_early", "eval", "test_p{:g}"),
        ("acn", run / "eval_acn" / "test_acn_summary.csv", "test_acn_scale", "eval_acn",
         "test_acn{:g}"),
    ]  # fmt: skip
    rows = []
    for kind, path, key, folder, tag in sources:
        if not path.exists():
            if kind == "acn":
                raise SystemExit(f"{path} missing: test this run with --acn-scale first")
            continue
        for _, r in pd.read_csv(path).iterrows():
            value = float(r[key])
            row = {"agent": agent, "seed": mf.seed_of(run), "run": run.name,
                   "world": world_name(kind, value)}  # fmt: skip
            row.update({m: r[m] for m in mf.METRICS if m in r})
            evs = run / folder / f"{tag.format(value)}_evs.csv"
            if evs.exists():
                row[BELOW_70] = mf.car_stats(pd.read_csv(evs)).get(BELOW_70, np.nan)
            rows.append(row)
    return rows


def summarise(per_run: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in [*mf.METRICS, BELOW_70] if m in per_run]
    rows = []
    for (agent, world), g in per_run.groupby(["agent", "world"], sort=False):
        row = {"agent": agent, "world": world, "n_seeds": len(g)}
        for m in metrics:
            row[f"{m}_mean"], row[f"{m}_std"] = g[m].mean(), g[m].std(ddof=1)
            row[f"{m}_ci95"] = ci95(g[m])
        rows.append(row)
    return pd.DataFrame(rows)


def paired(
    per_run: pd.DataFrame, agents: list[str], extra: list[tuple[str, str]] = ()
) -> pd.DataFrame:
    """Every agent − the reference (first agent), plus each extra (agent, base) pair, on the
    same seed, per world. Same seed = same test days and same training seed, so the
    difference removes day-to-day luck. Holm correction covers the whole table."""
    pairs = [(other, agents[0]) for other in agents[1:]] + list(extra)
    wide = per_run.pivot_table(index=["world", "seed"], columns="agent", values="return")
    rows = []
    for other, base in pairs:
        for world, g in wide[[base, other]].dropna().groupby(level="world"):
            diff = g[other] - g[base]
            test = st.ttest_1samp(diff, 0) if len(diff) > 1 else None
            rows.append({
                "world": world, "comparison": f"{other} − {base}", "n_pairs": len(diff),
                "diff_mean": diff.mean(), "diff_ci95": ci95(diff),
                "wins": int((diff > 0).sum()),
                "t_test_p": float(test.pvalue) if test is not None else np.nan,
            })  # fmt: skip
    out = pd.DataFrame(rows)
    out["t_test_p_holm"] = mf.holm(out["t_test_p"])
    return out


def gap_to_oracle(summary: pd.DataFrame, agents: list[str], oracle: str) -> pd.DataFrame:
    """(agent − reference) / (Oracle − reference) per world, for score and for the share
    of early leavers below 70 % (lower is better there; the formula is the same). Point
    estimates from seed means; ratios are noisy where the gap itself is small."""
    base = agents[0]
    s = summary.set_index(["agent", "world"])
    rows = []
    for agent in agents[1:]:
        if agent == oracle:
            continue
        for world in summary["world"].unique():
            row = {"agent": agent, "world": world}
            for metric, short in (("return", "score"), (BELOW_70, "below70")):
                col = f"{metric}_mean"
                try:
                    t, a, o = (s.loc[(x, world), col] for x in (base, agent, oracle))
                except KeyError:
                    continue
                row[f"{short}_reference"], row[f"{short}_agent"], row[f"{short}_oracle"] = t, a, o
                row[f"{short}_gap_closed_pct"] = 100 * (a - t) / (o - t) if o != t else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def references(folder: Path) -> pd.DataFrame:
    """Non-learning references in every world, from scripts/evaluate_optimum.py:
    AFAP-target (charge to the target at once), Optimum-announced and Optimum-real
    (perfect plans that trust / know the departures). One deterministic run each, so no
    CI. Same metrics as the agents, incl. early leavers below 70 % (from <tag>_evs.csv)."""
    rows = []
    for _, r in pd.read_csv(folder / "test_summary.csv").iterrows():
        acn = "test_acn_scale" in r and pd.notna(r.get("test_acn_scale"))
        value = float(r["test_acn_scale"] if acn else r["test_p_early"])
        world = world_name("acn" if acn else "synthetic", value)
        row = {"agent": f"{r['policy']} (reference)", "world": world, "n_seeds": 1}
        row.update({f"{m}_mean": r[m] for m in mf.METRICS if m in r})
        evs_path = folder / f"test_{'acn' if acn else 'p'}{value:g}_evs.csv"
        if evs_path.exists():
            evs = pd.read_csv(evs_path)
            evs = evs[evs["policy"] == r["policy"]]
            row[f"{BELOW_70}_mean"] = mf.car_stats(evs).get(BELOW_70, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def results_markdown(summary: pd.DataFrame, worlds: list[str]) -> str:
    """Score, money and early leavers below 70 % per world, mean ± 95 % CI."""
    cols = [("return", "Score per day", 1), ("total_profits", "Money (€/day)", 1),
            ("total_energy_discharged", "V2G discharged (kWh/day)", 0),
            (BELOW_70, "Early leavers below 70 % (%)", 1)]  # fmt: skip
    lines = []
    for world in worlds:
        block = summary[summary["world"] == world]
        lines += [f"**Test world: {world}**", "",
                  "| Agent | " + " | ".join(c[1] for c in cols) + " |",
                  "|---|" + "---|" * len(cols)]  # fmt: skip
        for _, r in block.iterrows():
            cells = []
            for m, _, d in cols:
                mean, ci = r.get(f"{m}_mean", np.nan), r.get(f"{m}_ci95", np.nan)
                if pd.isna(mean):
                    cells.append("—")
                else:  # references are one deterministic run: no CI
                    cells.append(f"{mean:.{d}f}" + ("" if pd.isna(ci) else f" ± {ci:.{d}f}"))
            lines.append(f"| {r['agent']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def plot_comparison(summary: pd.DataFrame, agents: list[str], worlds: list[str], path: Path):
    """Two panels (one measure each): score and early leavers below 70 %, every agent
    (fixed colour order) in every world; bars = 95 % CI over seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE, layout="constrained")
    x = np.arange(len(worlds))
    width = 0.8 / len(agents)
    for ax, (metric, title) in zip(
        axes, (("return", "Score per day (higher = better)"),
               (BELOW_70, "Early leavers driving off below 70 % (lower = better)")),
        strict=True,
    ):  # fmt: skip
        for i, (agent, color) in enumerate(zip(agents, SERIES_COLORS, strict=False)):
            g = summary[summary["agent"] == agent].set_index("world").reindex(worlds)
            offset = (i - (len(agents) - 1) / 2) * width
            ax.errorbar(x + offset, g[f"{metric}_mean"], yerr=g[f"{metric}_ci95"], fmt="o",
                        ms=6, color=color, elinewidth=1.2, capsize=3, label=agent)  # fmt: skip
        ax.set_facecolor(SURFACE)
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        labels = [w.replace(" ", "\n", 1) for w in worlds]  # two lines: labels must not touch
        ax.set_xticks(x, labels, fontsize=8, color=TEXT_2)
        ax.set_xlabel("Test world (synthetic rule, or ACN-Data at half / full real rate)",
                      fontsize=8, color=TEXT_2)  # fmt: skip
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=TEXT_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
    handles, labels = axes[0].get_legend_handles_labels()  # one legend under both panels
    fig.legend(handles, labels, loc="outside lower center", ncol=len(agents), frameon=False,
               fontsize=8, labelcolor=TEXT)  # fmt: skip
    fig.suptitle("Phase 6: agents tested on synthetic and real (ACN-Data) early departures "
                 "(mean over seeds, bars = 95 % CI)", fontsize=10, color=TEXT, x=0.01,
                 ha="left")  # fmt: skip
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    # Labels use − and ×; a Windows console (cp1252) cannot print them, so print UTF-8.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", action="append", required=True,
                   help="LABEL=GLOB of run folders; the first group is the reference")  # fmt: skip
    p.add_argument("--oracle", required=True, help="label of the Oracle group")
    p.add_argument(
        "--compare",
        action="append",
        default=[],
        metavar="AGENT=BASE",
        help="extra paired comparison AGENT − BASE (e.g. RiskAware-ACN=RiskAware p0.2)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--optimum",
        type=Path,
        default=None,
        help="results/<run> of scripts/evaluate_optimum.py with the same worlds: adds "
        "AFAP-target and the perfect plans to the tables (references.csv, results.md)",
    )
    args = p.parse_args()
    groups = mf.load_groups(args.group)
    agents = list(groups)
    if args.oracle not in agents:
        raise SystemExit(f"--oracle {args.oracle!r} is not one of the groups {agents}")
    args.out.mkdir(parents=True, exist_ok=True)
    first = next(iter(groups.values()))[0]
    info = RunInfo(args.out, "scripts/make_p6_report.py", first / "config_resolved.yaml",
                   seeds=[], args={"groups": {k: [r.name for r in v] for k, v in groups.items()},
                                   "oracle": args.oracle})  # fmt: skip

    per_run = pd.DataFrame([row for a, runs in groups.items() for r in runs
                            for row in read_run(a, r)])  # fmt: skip
    worlds = sorted(per_run["world"].unique(), key=world_order)
    summary = summarise(per_run)
    extra = [tuple(c.split("=", 1)) for c in args.compare]
    for agent, base in extra:
        if agent not in agents or base not in agents:
            raise SystemExit(f"--compare {agent}={base}: both must be group labels {agents}")
    pairs = paired(per_run, agents, extra)
    gaps = gap_to_oracle(summary, agents, args.oracle)

    per_run.to_csv(args.out / "per_run.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    pairs.to_csv(args.out / "paired.csv", index=False)
    gaps.to_csv(args.out / "gap_to_oracle.csv", index=False)
    table = summary
    if args.optimum is not None:
        refs = references(args.optimum)
        refs.to_csv(args.out / "references.csv", index=False)
        table = pd.concat([summary, refs[refs["world"].isin(worlds)]], ignore_index=True)
    (args.out / "results.md").write_text(results_markdown(table, worlds), encoding="utf-8")
    plot_comparison(summary, agents, worlds, args.out / "comparison.png")
    info.finish(results={"n_runs": int(per_run["run"].nunique()), "worlds": worlds})
    if "reports" in args.out.resolve().parts:  # committed to git: leave out the machine's name
        path = args.out / "run_info.json"  # (same as make_figures.py / make_tradeoff.py)
        data = json.loads(path.read_text())
        data.get("hardware", {}).pop("host", None)
        path.write_text(json.dumps(data, indent=2))

    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(pairs[pairs["world"].str.startswith("ACN")].round(3).to_string(index=False))
    print(f"Wrote {args.out}/")


if __name__ == "__main__":
    main()
