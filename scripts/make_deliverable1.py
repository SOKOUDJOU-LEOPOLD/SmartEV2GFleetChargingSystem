"""Deliverable 1 figures and tables (Phase 5), from the CSVs already committed in reports/.

Usage (from the repo root):
    python scripts/make_deliverable1.py --config configs/reports/deliverable1.yaml

Needs no training results on disk: it reads each report folder's summary.csv and
drivers.csv (see src/smartev2g/eval/deliverable1.py for why). Writes to `out_dir`:
- train_test_heatmaps.png   score, money and unprotected early leavers vs PPO-Trusting,
                            for every training p_early x test p_early, at λ 200/500/1000
- train_test_grid.csv       the numbers behind the heatmaps (long format)
- gap_to_oracle.csv         share of the Trusting -> Oracle gap that RiskAware closes
- results_table.csv / .md   proposal §11 metrics, mean ± 95 % CI over 10 seeds
- run_info.json             config, git commit and package versions of this build
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from smartev2g.eval import deliverable1 as d1
from smartev2g.eval.plots import plot_train_test_heatmaps
from smartev2g.utils.run_info import RunInfo

# Heatmap rows: (metric column, title, higher is better, cell format).
HEATMAP_METRICS = [
    ("return", "Score per day", True, "{:+.1f}"),
    ("total_profits", "Money (€/day)", True, "{:+.1f}"),
    ("pct_early_below_70", "Early leavers below 70 % (%)", False, "{:+.1f}"),
]


def build_heatmaps(cfg: dict, out: Path) -> pd.DataFrame:
    """Draw the train/test heatmaps and return their numbers in long format."""
    h, trusting = cfg["heatmap"], cfg["trusting"]
    frames = {lam: d1.load_report(h["source"].format(lam=lam)) for lam in h["lambdas"]}
    panels, long_rows = [], []
    for metric, title, higher_better, fmt in HEATMAP_METRICS:
        diff, base = {}, {}
        for lam, df in frames.items():
            diff[lam] = d1.heatmap_matrix(df, h["rows"], metric, h["test_p"], trusting)
            absolute = d1.heatmap_matrix(df, h["rows"], metric, h["test_p"])
            base[lam] = absolute.iloc[0]  # first row = PPO-Trusting (training p 0)
            for train_p in absolute.index:
                for test_p in absolute.columns:
                    long_rows.append({
                        "metric": metric, "lambda_dep": lam, "train_p_early": train_p,
                        "test_p_early": test_p, "value": absolute.loc[train_p, test_p],
                        "diff_vs_trusting": diff[lam].loc[train_p, test_p],
                    })  # fmt: skip
        panels.append({"title": title, "diff": diff, "base": base,
                       "higher_is_better": higher_better, "fmt": fmt})  # fmt: skip
    plot_train_test_heatmaps(panels, h["lambdas"], out / "train_test_heatmaps.png")
    return pd.DataFrame(long_rows)


def build_gap(cfg: dict) -> pd.DataFrame:
    """Gap closed vs PPO-Oracle for every (setup, RiskAware, Oracle) pair in the config."""
    g, parts = cfg["gap_to_oracle"], []
    for s in g["setups"]:
        df = d1.load_report(s["source"])
        for riskaware, oracle in s["pairs"]:
            part = d1.gap_closed(df, riskaware, oracle, cfg["trusting"], g["test_p"])
            part.insert(0, "lambda_dep", s["lambda_dep"])
            part.insert(0, "setup", s["setup"])
            parts.append(part)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/reports/deliverable1.yaml")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    info = RunInfo(out, "scripts/make_deliverable1.py", args.config, seeds=[], args=vars(args))

    grid = build_heatmaps(cfg, out)
    grid.to_csv(out / "train_test_grid.csv", index=False)

    gap = build_gap(cfg)
    gap.to_csv(out / "gap_to_oracle.csv", index=False)

    t = cfg["results_table"]
    frames = {float(lam): d1.load_report(src) for lam, src in t["sources"].items()}
    table = d1.results_table(frames, t["agents"], t["test_p"])
    table.to_csv(out / "results_table.csv", index=False)
    (out / "results_table.md").write_text(d1.results_markdown(table), encoding="utf-8")

    headline = gap[gap["test_p_early"] == max(cfg["gap_to_oracle"]["test_p"])]
    info.finish(results={
        "gap_closed_score_pct_at_max_test_p": dict(zip(
            headline["setup"] + " / " + headline["riskaware"],
            headline["score_gap_closed_pct"].round(1), strict=True)),
    })  # fmt: skip
    if "reports" in out.resolve().parts:  # committed to git: leave out the machine's name
        path = out / "run_info.json"  # (same as make_figures.py / make_tradeoff.py)
        data = json.loads(path.read_text())
        data.get("hardware", {}).pop("host", None)
        path.write_text(json.dumps(data, indent=2))
    print(
        f"Wrote {out}/: train_test_heatmaps.png, train_test_grid.csv, gap_to_oracle.csv, "
        "results_table.csv/.md, run_info.json"
    )


if __name__ == "__main__":
    main()
