"""Test a trained agent in other "worlds": different rates of hidden early departures.

This is the train/test grid (proposal §10, Literature Review refinement 3): every
agent is tested on the SAME fixed test days, once per early-departure rate, so we can
separate what an agent learned from where it was tested.

Usage:
    python scripts/evaluate_model.py --run results/<run_id> --p-early 0 0.05 0.1 0.2

Saved in results/<run_id>/eval/: <split>_p<p>_episodes.csv, <split>_p<p>_evs.csv,
summary.csv (one row per world) and run_info.json; also logged to wandb.
(--checkpoint final / pretrained: saved in eval_final/ / eval_pretrained/ instead.)
--trajectories also saves every car's state per step, for the hedging analysis.
--safety-deadline (and --safety-cap) plays the agent behind the safety layer
(agents/safety.py); results go to eval_safety-d<deadline>[-cap<cap>]/ (and
eval_safety-...-_acn/ for the ACN worlds).

Real departures (Phase 6, ADR-0009): --acn-scale 0.5 1 also tests in worlds where early
departures follow ACN-Data (1 = as often as real drivers, 0.5 = half as often), saved in
eval_acn/ as <split>_acn<s>_*.csv and <split>_acn_summary.csv (own run_info.json, so the
synthetic results in eval/ are untouched). With `--p-early` and no values only the ACN
worlds run, e.g. to add them to an already evaluated run:
    python scripts/evaluate_model.py --run results/<run_id> --p-early --acn-scale 0.5 1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from smartev2g.agents.safety import SafetyLayer, deadlines_from_risk
from smartev2g.agents.train import env_kwargs, load_config, load_trained_policy
from smartev2g.envs.departure_models import ACN_FIT_DEFAULT
from smartev2g.envs.make_env import resolve_path
from smartev2g.eval.evaluate import (
    acn_world_config,
    evaluate_policy,
    scenario_seeds,
    world_config,
)
from smartev2g.eval.metrics import TrajectoryRecorder
from smartev2g.utils.logging import init_wandb
from smartev2g.utils.run_info import RunInfo

# Per-world numbers printed and logged (all columns are in the CSV files).
SUMMARY_COLUMNS = [
    "return",
    "total_profits",
    "reward_departure_penalty",
    "pct_evs_met_target",
    "mean_shortfall",
    "n_early",
    "pct_early_met_target",
    "mean_shortfall_early",
    "total_energy_discharged",
    "total_transformer_overload",
]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="results/<run_id> of a trained agent")
    p.add_argument("--p-early", type=float, nargs="*", default=[0.0, 0.05, 0.1, 0.2])
    p.add_argument(
        "--acn-scale",
        type=float,
        nargs="*",
        default=[],
        help="also test with ACN-Data departures at these p_scale values (ADR-0009)",
    )
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--checkpoint", choices=["best", "final", "pretrained"], default=None)
    p.add_argument(
        "--trajectories",
        action="store_true",
        help="also save every car's state per step (<split>_p<p>_trajectories.csv.gz)",
    )
    p.add_argument(
        "--safety-deadline",
        type=float,
        default=None,
        help="safety layer: reach target by this share of the announced stay",
    )
    p.add_argument(
        "--safety-risk",
        type=float,
        default=None,
        help="safety layer with a deadline per plug-in hour: chance of leaving before it "
        "<= this value, from the ACN fit (agents/safety.py); replaces --safety-deadline",
    )
    p.add_argument(
        "--safety-cap",
        type=float,
        default=None,
        help="safety layer: no charging above target + this SoC fraction",
    )
    args = p.parse_args()

    cfg = load_config(args.run / "config_resolved.yaml")
    seeds = scenario_seeds(args.split, cfg["scenarios"])
    if not args.p_early and not args.acn_scale:
        raise SystemExit("nothing to evaluate: give --p-early and/or --acn-scale values")
    # Default (best) -> eval/; another checkpoint gets its own folder (eval_final/, ...).
    out = args.run / ("eval" if args.checkpoint in (None, "best") else f"eval_{args.checkpoint}")
    layer = None  # safety layer settings, if any
    if args.safety_risk is not None:
        fit = resolve_path(ACN_FIT_DEFAULT)
        layer = {"deadline_by_hour": deadlines_from_risk(fit, args.safety_risk),
                 "tag": f"risk{args.safety_risk:g}"}  # fmt: skip
    elif args.safety_deadline is not None:
        layer = {"deadline": args.safety_deadline}
    if layer is not None:  # agent behind the safety layer: own folder
        cap = f"-cap{args.safety_cap:g}" if args.safety_cap is not None else ""
        tag = layer.get("tag", f"d{layer.get('deadline', 0):g}")
        out = out.with_name(f"{out.name}_safety-{tag}{cap}")
    policy, checkpoint = load_trained_policy(cfg, args.run, args.checkpoint)
    if layer is not None:
        policy = SafetyLayer(policy, cap=args.safety_cap, **layer)

    # What the agent was trained with. An ACN-trained agent has no single p_early (it is
    # per plug-in hour), so it is labelled by its departure model, not as "p_early 0".
    train_dep = cfg["env"].get("departures") or {}
    acn_trained = train_dep.get("model") == "acn"
    train_label = {
        "train_p_early": float("nan") if acn_trained else train_dep.get("p_early", 0.0),
        "train_departures": ("none" if not train_dep else "acn" if acn_trained else "synthetic"),
    }

    def evaluate_worlds(folder: Path, worlds: list[tuple[dict, str, dict]], name: str) -> None:
        """Test in every (world config, file tag, label) and save files, summary, run info.

        Each folder keeps its own run_info.json, so adding ACN worlds later (eval_acn/)
        never overwrites the record of the synthetic evaluation (eval/)."""
        folder.mkdir(exist_ok=True)
        info = RunInfo(folder, "scripts/evaluate_model.py", args.run / "config_resolved.yaml",
                       seeds, {k: str(v) for k, v in vars(args).items()})  # fmt: skip
        rows = []
        for world, tag, label in worlds:
            if hasattr(policy, "n_corrected"):
                policy.n_corrected = 0  # count the safety layer's corrections per world
            recorder = TrajectoryRecorder() if args.trajectories else None
            episodes, cars = evaluate_policy(policy, seeds, env_kwargs(world), recorder)
            if recorder is not None:
                pd.DataFrame(recorder.rows).to_csv(folder / f"{tag}_trajectories.csv.gz",
                                                   index=False)  # fmt: skip
            episodes.to_csv(folder / f"{tag}_episodes.csv", index=False)
            cars.to_csv(folder / f"{tag}_evs.csv", index=False)
            rows.append({
                "agent": cfg["agent"],
                **train_label,
                **label,
                "checkpoint": checkpoint,
                "safety_corrections": getattr(policy, "n_corrected", 0),
                **episodes[SUMMARY_COLUMNS].mean().to_dict(),
            })  # fmt: skip
        summary = pd.DataFrame(rows)
        summary.to_csv(folder / f"{name}.csv", index=False)
        info.finish(results={"summary": summary.to_dict(orient="records")})  # local files first

        run = init_wandb(
            cfg,
            run_id=f"{args.run.name}_{folder.name}",
            run_dir=folder,
            group=cfg["name"],
            tags=[cfg["agent"], "cross-eval"],
        )
        import wandb

        run.log({"cross_eval/summary": wandb.Table(dataframe=summary)})
        run.finish()
        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(summary.round(3).T)
        print(f"Saved: {folder}")

    if args.p_early:
        worlds = [(world_config(cfg, p), f"{args.split}_p{p:g}", {"test_p_early": p})
                  for p in args.p_early]  # fmt: skip
        evaluate_worlds(out, worlds, f"{args.split}_summary")
    if args.acn_scale:
        worlds = [(acn_world_config(cfg, s), f"{args.split}_acn{s:g}", {"test_acn_scale": s})
                  for s in args.acn_scale]  # fmt: skip
        evaluate_worlds(out.with_name(out.name + "_acn"), worlds, f"{args.split}_acn_summary")


if __name__ == "__main__":
    main()
