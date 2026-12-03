"""How do the Phase 6 agents hedge on real departures? (ADR-0009, reports/p6-acn/)

Usage (after the p6_acn sweep; the FIRST group is the reference, PPO-Trusting):
    G() { echo "$1=results/*_p4-arrival-lam500-$2_s?"; }   # runs are named by the config
    python scripts/analyze_p6_hedging.py \
        --group "$(G PPO-Trusting trusting)" --group "$(G 'RiskAware p0.2' riskaware-p0.2)" \
        --group "$(G RiskAware-ACN riskaware-acn)" --group "$(G Oracle-ACN oracle-acn)" \
        --config configs/reports/p6_hedging.yaml

Hedging = keeping a charge buffer because a car MIGHT leave before its announced time
(eval/hedging.py). Writes to `out_dir` of the config:
- profile_<world>.csv   per agent, seed and share of the stay: margin above target, kWh sold
- hedging_<world>.png   margin and energy sold over the stay (shaded: where early leavers go)
- at_target.csv         per agent, world and seed: first share of the stay where the mean
                        battery reaches the target, and the peak buffer
- by_arrival.csv        per agent, seed and plug-in group: mean margin in the middle of the
                        stay (real-departure world)
- by_arrival_paired.csv per agent: extra buffer vs the reference (same seed) for each group
                        and afternoon − morning, 95 % CI, seeds, t-test p
- run_info.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as st

from smartev2g.envs.make_env import load_env_config
from smartev2g.eval.hedging import (
    first_at_target,
    load_world_trajectories,
    margin_by_arrival,
    profile,
)
from smartev2g.eval.plots import ci95, plot_hedging
from smartev2g.utils.run_info import RunInfo

_spec = importlib.util.spec_from_file_location("mf", Path(__file__).with_name("make_figures.py"))
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)


def acn_window(fit_path: str, quantiles: list[float]) -> tuple[float, float]:
    """Where real early leavers leave, as a share of the announced stay: 1 − cut fraction,
    between the given quantiles of the fitted cut distribution (configs/departures/)."""
    q = yaml.safe_load(Path(fit_path).read_text(encoding="utf-8"))["cut_quantiles"]
    lo_q, hi_q = quantiles
    cut_hi = float(np.interp(hi_q, q["levels"], q["values"]))  # big cut = leaves early
    cut_lo = float(np.interp(lo_q, q["levels"], q["values"]))
    return round(1 - cut_hi, 2), round(1 - cut_lo, 2)


def paired_by_arrival(by_arrival: pd.DataFrame, agents: list[str]) -> pd.DataFrame:
    """Extra buffer of each agent vs the reference (same seed), per arrival group, and the
    difference between the second and the first group in config order (afternoon − morning).
    Comparing with the reference removes what every agent does differently for afternoon
    cars anyway (other stay lengths and prices), leaving what training changed."""
    base = agents[0]
    wide = by_arrival.pivot_table(index=["agent", "seed"], columns="group", values="margin")
    groups = list(dict.fromkeys(by_arrival["group"]))
    rows = []
    for agent in agents[1:]:
        extra = (wide.loc[agent] - wide.loc[base]).dropna()
        row = {"agent": agent, "reference": base, "n_seeds": len(extra)}
        for g in groups:
            row[f"extra_{g}"] = float(extra[g].mean())
        diff = extra[groups[1]] - extra[groups[0]]
        test = st.ttest_1samp(diff, 0) if len(diff) > 1 else None
        row.update({
            "second_minus_first": float(diff.mean()), "ci95": ci95(diff),
            "seeds_more_in_second": int((diff > 0).sum()),
            "t_test_p": float(test.pvalue) if test is not None else np.nan,
        })  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--group", action="append", required=True, metavar="LABEL=GLOB",
                   help="run folders per agent; the first group is the reference")  # fmt: skip
    p.add_argument("--config", default="configs/reports/p6_hedging.yaml")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    groups = mf.load_groups(args.group)
    agents = list(groups)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    runs_used = {k: [r.name for r in v] for k, v in groups.items()}
    info = RunInfo(out, "scripts/analyze_p6_hedging.py", args.config, seeds=[],
                   args={"groups": runs_used})  # fmt: skip

    env = load_env_config(cfg["env_config"])
    clock = {"start_minute": 60 * env["hour"] + env["minute"], "step_minutes": env["timescale"]}
    at_target, by_arrival, results = [], [], {}
    for w in cfg["worlds"]:
        window = (acn_window(cfg["acn_fit"], cfg["window_quantiles"]) if w["window"] == "acn"
                  else tuple(w["window"]))  # fmt: skip
        profs = []
        for agent, runs in groups.items():
            traj = load_world_trajectories(runs, w["folder"], w["tag"])
            prof = profile(traj).assign(agent=agent)
            profs.append(prof)
            at_target.append(first_at_target(prof).assign(agent=agent, world=w["name"]))
            if w["slug"] == cfg["arrival_world"]:
                part = margin_by_arrival(traj, {k: tuple(v) for k, v in
                                                cfg["arrival_groups"].items()},
                                         tuple(cfg["mid_stay"]), **clock)  # fmt: skip
                by_arrival.append(part.assign(agent=agent))
        prof = pd.concat(profs, ignore_index=True)
        prof.to_csv(out / f"profile_{w['slug']}.csv", index=False)
        plot_hedging(prof, agents, float("nan"), out / f"hedging_{w['slug']}.png",
                     window=window, world=w["name"])  # fmt: skip
        results[w["slug"]] = {"window": list(window)}

    at = pd.concat(at_target, ignore_index=True)
    at["seed"] = [mf.seed_of(Path(r)) for r in at["run"]]
    at.to_csv(out / "at_target.csv", index=False)
    arr = pd.concat(by_arrival, ignore_index=True)
    arr["seed"] = [mf.seed_of(Path(r)) for r in arr["run"]]
    arr.to_csv(out / "by_arrival.csv", index=False)
    paired = paired_by_arrival(arr, agents)
    paired.to_csv(out / "by_arrival_paired.csv", index=False)
    info.finish(results=results)
    if "reports" in out.resolve().parts:  # committed to git: leave out the machine's name
        path = out / "run_info.json"  # (same as make_figures.py / make_tradeoff.py)
        data = json.loads(path.read_text())
        data.get("hardware", {}).pop("host", None)
        path.write_text(json.dumps(data, indent=2))

    summary = at.groupby(["world", "agent"])[["first_at_target", "peak_margin", "peak_at"]].mean()
    with pd.option_context("display.width", 160):
        print(summary.round(3).to_string())
        print(paired.round(3).to_string(index=False))
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
