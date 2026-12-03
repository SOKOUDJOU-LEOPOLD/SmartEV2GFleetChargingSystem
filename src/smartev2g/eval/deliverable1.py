"""Deliverable 1 numbers (Phase 5): train/test matrices, gap closed vs PPO-Oracle, and the
main results table, computed from the small CSVs already committed under reports/.

Why only committed CSVs: the raw results/ folders live on the training server and are not
in git (CODING_RULES §8). Every report folder keeps `summary.csv` (mean / std / 95 % CI over
seeds, per agent and test world) and `drivers.csv` (charge of cars when they leave), which
is enough for everything here. The price: we only have means and CIs, not per-seed values,
so the "gap closed" ratio is a point estimate without its own confidence interval.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

KEYS = ["agent", "test_p_early"]

# Proposal §11 metrics -> (column base name in the CSVs, label, decimals).
# Transformer overload is also a §11 metric, but summary.csv does not keep it: it is only
# in each run's eval/test_summary.csv on the server (reported as negligible in the READMEs).
TABLE_METRICS: list[tuple[str, str, int]] = [
    ("return", "Score per day (RL return)", 1),
    ("total_profits", "Money (€/day)", 1),
    ("total_energy_discharged", "V2G energy discharged (kWh/day)", 0),
    ("pct_evs_met_target", "All cars reaching the 80 % target (%)", 1),
    ("pct_early_met_target", "Early leavers reaching the target (%)", 1),
    ("mean_shortfall_early", "Mean shortfall of early leavers (SoC)", 3),
    ("pct_early_below_70", "Early leavers driving off below 70 % (%)", 1),
]


def load_report(folder: str | Path) -> pd.DataFrame:
    """One row per (agent, test world): summary.csv joined with drivers.csv if present."""
    folder = Path(folder)
    df = pd.read_csv(folder / "summary.csv")
    drivers_path = folder / "drivers.csv"
    if drivers_path.exists():
        drivers = pd.read_csv(drivers_path)
        new_cols = [c for c in drivers.columns if c not in df.columns]
        # Left join: drivers.csv also lists reference policies (AFAP-target, optimum)
        # that have no row in summary.csv; we keep only the learning agents here.
        df = df.merge(drivers[KEYS + new_cols], on=KEYS, how="left")
    df["test_p_early"] = df["test_p_early"].round(4)  # 0.1 read from CSV == 0.1 in config
    return df


def value(df: pd.DataFrame, agent: str, test_p: float, column: str) -> float:
    """One number from a report table (NaN if the agent or test world is missing)."""
    hit = df[(df["agent"] == agent) & (df["test_p_early"] == round(test_p, 4))]
    return float(hit[column].iloc[0]) if len(hit) else float("nan")


def heatmap_matrix(
    df: pd.DataFrame,
    rows: dict[str, float],
    metric: str,
    test_ps: list[float],
    relative_to: str | None = None,
) -> pd.DataFrame:
    """Train/test matrix: rows = training p_early, columns = test p_early, cell = mean.

    With `relative_to`, each cell is the difference to that agent in the SAME test world,
    which removes the "harder world = lower score for everyone" effect and leaves only
    what training with early departures changed.
    """
    col = f"{metric}_mean"
    out = pd.DataFrame(index=list(rows.values()), columns=test_ps, dtype=float)
    out.index.name, out.columns.name = "train_p_early", "test_p_early"
    for agent, train_p in rows.items():
        for p in test_ps:
            v = value(df, agent, p, col)
            if relative_to is not None:
                v -= value(df, relative_to, p, col)
            out.loc[train_p, p] = v
    return out


def gap_closed(
    df: pd.DataFrame, riskaware: str, oracle: str, trusting: str, test_ps: list[float]
) -> pd.DataFrame:
    """How much of the PPO-Trusting -> PPO-Oracle distance PPO-RiskAware covers.

    gap closed = (RiskAware − Trusting) / (Oracle − Trusting). 0 % = no better than
    Trusting, 100 % = as good as the Oracle that sees real departure times. For the score
    higher is better; for "early leavers below 70 %" lower is better, but the formula is
    the same because both differences flip sign together.
    """
    rows = []
    for p in test_ps:
        row = {"riskaware": riskaware, "oracle": oracle, "test_p_early": p}
        for metric, short in (("return_mean", "score"), ("pct_early_below_70_mean", "below70")):
            t, r, o = (value(df, a, p, metric) for a in (trusting, riskaware, oracle))
            row[f"{short}_trusting"], row[f"{short}_riskaware"], row[f"{short}_oracle"] = t, r, o
            gap = o - t
            row[f"{short}_gap_closed_pct"] = 100 * (r - t) / gap if gap != 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def results_table(
    frames: dict[float, pd.DataFrame], agents: list[str], test_ps: list[float]
) -> pd.DataFrame:
    """Long table: one row per (λ_dep, agent, test world) with mean and 95 % CI of every
    proposal §11 metric. Agents missing at a λ (Oracle only exists at λ 500) are skipped."""
    rows = []
    for lam, df in sorted(frames.items()):
        for agent in agents:
            for p in test_ps:
                if (df["agent"].eq(agent) & df["test_p_early"].eq(round(p, 4))).sum() == 0:
                    continue
                row = {"lambda_dep": lam, "agent": agent, "test_p_early": p}
                for metric, _, _ in TABLE_METRICS:
                    for stat in ("mean", "ci95"):
                        row[f"{metric}_{stat}"] = value(df, agent, p, f"{metric}_{stat}")
                rows.append(row)
    return pd.DataFrame(rows)


def results_markdown(table: pd.DataFrame) -> str:
    """The results table as Markdown, `mean ± 95 % CI`, one block per test world."""
    lines = []
    for p, block in table.groupby("test_p_early", sort=True):
        lines += [f"**Test world: {p:.0%} of drivers leave early**", ""]
        header = ["λ_dep", "Agent"] + [label for _, label, _ in TABLE_METRICS]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for _, r in block.iterrows():
            cells = [f"{r['lambda_dep']:g}", r["agent"]]
            for metric, _, dec in TABLE_METRICS:
                mean, ci = r[f"{metric}_mean"], r[f"{metric}_ci95"]
                if pd.isna(mean):
                    cells.append("—")  # e.g. no early leavers in the 0 % world
                else:
                    cells.append(f"{mean:.{dec}f} ± {ci:.{dec}f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)
