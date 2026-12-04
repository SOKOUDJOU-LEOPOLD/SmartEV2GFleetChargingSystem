"""Safety layer on REAL departures (ACN-Data, ADR-0009): which deadline protects drivers
like AFAP-target, and does the agent behind it still beat AFAP-target? (Phase 5/6)

The agents are the Deliverable 1 models (no retraining), played behind the safety layer
(agents/safety.py) by scripts/evaluate_model.py with --safety-deadline / --safety-risk,
in the synthetic test worlds (eval_*/) and the ACN worlds (eval_*_acn/).

Usage:
    python scripts/make_safety_acn.py \
        --agent "PPO-Trusting=results/*_p4-arrival-lam{lam}-trusting_s?" \
        --agent "RiskAware p0.2=results/*_p4-arrival-lam{lam}-riskaware-p0.2_s?" \
        --lambdas 500 1000 \
        --layer none d0.5-cap0.03 d0.3-cap0.03 d0.2-cap0.03 d0.1-cap0.03 \
                d0.1-cap0.1 d0.1-cap0.2 d0.1 risk0.05-cap0.03 risk0.03-cap0.03 risk0.02-cap0.03 \
        --references reports/p6-acn-results/references.csv --out reports/p5-safety-layer/acn

A layer name is the eval folder suffix: "none" = eval/, "d0.1-cap0.03" =
eval_safety-d0.1-cap0.03/ (+ _acn/ for the ACN worlds).

AFAP-target reference: one deterministic run per world at λ 500 (`--references`, from
scripts/evaluate_optimum.py). AFAP-target ignores λ, so at another λ its score is
money − (λ / 500) × departure penalty − overload penalty (the penalty is linear in λ).

Writes to --out:
- per_seed.csv  one row per agent, λ, layer, test world and seed
- summary.csv   mean and 95 % CI over seeds, + AFAP-target's score and how many seeds
                beat it (paired by test day set: every agent plays the same 50 days)
- results.md    the tables of the report
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smartev2g.eval.plots import ci95
from smartev2g.utils.run_info import RunInfo

LOW_LEVEL = 0.7  # "left with less than 70 %": a driver who clearly lost range
# test file tag -> world name (same names as reports/p6-acn-results/)
WORLDS = {"p0": "synthetic 0%", "p0.2": "synthetic 20%", "acn0.5": "ACN 0.5×", "acn1": "ACN 1×"}


def eval_folders(run: Path, layer: str) -> list[Path]:
    """Synthetic and ACN eval folders of one run for one layer setting."""
    base = "eval" if layer == "none" else f"eval_safety-{layer}"
    return [run / base, run / f"{base}_acn"]


def seed_rows(agent: str, lam: int, layer: str, run: Path) -> list[dict]:
    rows = []
    for folder in eval_folders(run, layer):
        for tag, world in WORLDS.items():
            ep_file = folder / f"test_{tag}_episodes.csv"
            if not ep_file.exists():
                continue
            ep = pd.read_csv(ep_file)
            evs = pd.read_csv(folder / f"test_{tag}_evs.csv")
            early = evs[evs["early"].astype(bool)]
            rows.append({
                "agent": agent, "lambda_dep": lam, "layer": layer, "world": world,
                "run": run.name, "score": ep["return"].mean(), "money": ep["total_profits"].mean(),
                "overload_penalty": ep["reward_overload_penalty"].mean(),
                "departure_penalty": ep["reward_departure_penalty"].mean(),
                "pct_early_below_70": (100 * (early["soc_final"] < LOW_LEVEL).mean()
                                       if len(early) else np.nan),
            })  # fmt: skip
    return rows


def afap_scores(references: Path, lambdas: list[int]) -> pd.DataFrame:
    """AFAP-target per world and λ (see the module docstring)."""
    ref = pd.read_csv(references)
    ref = ref[ref["agent"].str.startswith("AFAP-target")]
    rows = []
    for _, r in ref.iterrows():
        overload = r["total_profits_mean"] - r["reward_departure_penalty_mean"] - r["return_mean"]
        for lam in lambdas:
            rows.append({
                "world": r["world"], "lambda_dep": lam,
                "afap_score": r["total_profits_mean"]
                - lam / 500 * r["reward_departure_penalty_mean"] - overload,
                "afap_money": r["total_profits_mean"],
                "afap_below_70": r.get("pct_early_below_70_mean", np.nan),
            })  # fmt: skip
    return pd.DataFrame(rows)


def summarise(per_seed: pd.DataFrame, afap: pd.DataFrame) -> pd.DataFrame:
    d = per_seed.merge(afap, on=["world", "lambda_dep"], how="left")
    d["beats_afap"] = d["score"] > d["afap_score"]
    keys = ["agent", "lambda_dep", "layer", "world"]
    rows = []
    for key, g in d.groupby(keys, sort=False):
        row = dict(zip(keys, key, strict=True))
        row["n_seeds"] = len(g)
        for col in ("score", "money", "pct_early_below_70", "overload_penalty"):
            row[f"{col}_mean"], row[f"{col}_ci95"] = g[col].mean(), ci95(g[col])
        row.update(afap_score=g["afap_score"].iloc[0], afap_money=g["afap_money"].iloc[0],
                   afap_below_70=g["afap_below_70"].iloc[0],
                   seeds_beating_afap=int(g["beats_afap"].sum()))  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(summary: pd.DataFrame, layers: list[str]) -> str:
    out = []
    for world in ["ACN 1×", "ACN 0.5×", "synthetic 20%", "synthetic 0%"]:
        w = summary[summary["world"] == world]
        if w.empty:
            continue
        for lam, g in w.groupby("lambda_dep"):
            a = g.iloc[0]
            out.append(f"**{world}, λ {lam}** (AFAP-target: score {a['afap_score']:.1f}, "
                       f"money {a['afap_money']:.1f} €/day, early leavers below 70 % "
                       f"{a['afap_below_70']:.1f} %)\n")  # fmt: skip
            out.append("| Agent | Layer | Score | Money (€/day) | Early leavers below 70 % "
                       "| Overload penalty | Seeds beating AFAP-target |")  # fmt: skip
            out.append("|---|---|---|---|---|---|---|")
            g = g.assign(order=g["layer"].map({lay: i for i, lay in enumerate(layers)}))
            for _, r in g.sort_values(["agent", "order"]).iterrows():
                below = (f"{r['pct_early_below_70_mean']:.1f}"
                         if pd.notna(r["pct_early_below_70_mean"]) else "—")  # fmt: skip
                out.append(f"| {r['agent']} | {r['layer']} | {r['score_mean']:.1f} ± "
                           f"{r['score_ci95']:.1f} | {r['money_mean']:.1f} | {below} | "
                           f"{r['overload_penalty_mean']:.1f} | "
                           f"{r['seeds_beating_afap']}/{r['n_seeds']} |")  # fmt: skip
            out.append("")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", action="append", required=True, help='"name=pattern with {lam}"')
    p.add_argument("--lambdas", type=int, nargs="+", required=True)
    p.add_argument("--layer", nargs="+", required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, used = [], []
    for spec in args.agent:
        name, pattern = spec.split("=", 1)
        for lam in args.lambdas:
            runs = sorted(Path(r) for r in glob.glob(pattern.format(lam=lam)))
            if not runs:
                raise SystemExit(f"no runs for {pattern.format(lam=lam)}")
            used += [r.name for r in runs]
            for run in runs:
                for layer in args.layer:
                    rows += seed_rows(name, lam, layer, run)
    per_seed = pd.DataFrame(rows)
    config = "configs/experiments/p4_arrival.yaml"  # the setup of every agent here
    info = RunInfo(args.out, "scripts/make_safety_acn.py", config, seeds=[],
                   args={"runs": used, **{k: str(v) for k, v in vars(args).items()}})  # fmt: skip
    summary = summarise(per_seed, afap_scores(args.references, args.lambdas))
    per_seed.to_csv(args.out / "per_seed.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    (args.out / "results.md").write_text(markdown(summary, args.layer), encoding="utf-8")
    info.finish(results={"n_rows": len(per_seed)})
    if "reports" in args.out.resolve().parts:  # committed to git: leave out the machine's name
        path = args.out / "run_info.json"
        data = json.loads(path.read_text())
        data.get("hardware", {}).pop("host", None)
        path.write_text(json.dumps(data, indent=2))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
