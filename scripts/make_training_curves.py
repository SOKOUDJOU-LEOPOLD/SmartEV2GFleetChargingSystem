"""Training reward and PPO loss curves of representative runs (Phase 5: "learning &
loss curves"), from each run's train_progress.csv (CODING_RULES §3b).

Usage:
    python scripts/make_training_curves.py \
        --agent "PPO-Trusting=results/*_p4-arrival-lam500-trusting_s?" \
        --agent "RiskAware p0.2=results/*_p4-arrival-lam500-riskaware-p0.2_s?" \
        --agent "PPO-Oracle=results/*_p4-arrival-lam500-oracle-p0.2_s?" \
        --out reports/deliverable1

Writes to --out: training_curves.png (6 panels: training reward, policy / value /
entropy loss, approx KL, explained variance; mean ± std over seeds),
training_curves.csv (same numbers, mean and std per agent and step) and
training_curves_run_info.json (with each agent's own saved training config).

A resumed run (scripts/train.py --resume) has its history in several files:
train_progress.csv, then train_progress_resume1.csv, resume2, ... Each restart goes
back to the last checkpoint, so the rows an earlier file logged after that checkpoint
were thrown away by training; they are dropped here too.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import yaml

from smartev2g.eval.plots import TRAINING_PANELS, plot_training_diagnostics
from smartev2g.utils.run_info import RunInfo

STEP = "time/total_timesteps"


def run_history(run: Path) -> pd.DataFrame:
    """Whole training history of one run, resumed segments included (module docstring)."""
    files = [run / "train_progress.csv"]
    k = 1
    while (run / f"train_progress_resume{k}.csv").exists():  # restart order
        files.append(run / f"train_progress_resume{k}.csv")
        k += 1
    history = pd.read_csv(files[0])
    for f in files[1:]:
        segment = pd.read_csv(f)
        if segment.empty:
            continue
        # keep only what was logged BEFORE the checkpoint this restart went back to
        history = history[history[STEP] < segment[STEP].min()]
        history = pd.concat([history, segment], ignore_index=True)
    return history


def agent_config(runs: list[Path]) -> dict:
    """The training config the agent's runs saved (config_resolved.yaml), and their
    seeds. All seeds of one agent must share it apart from the seed."""
    configs = [yaml.safe_load((r / "config_resolved.yaml").read_text()) for r in runs]
    seeds = [c.pop("seed", None) for c in configs]
    if any(c != configs[0] for c in configs[1:]):
        raise SystemExit(f"runs of one agent were trained with different configs: {runs}")
    return {"config": configs[0], "seeds": seeds}


def load_progress(specs: list[str]) -> tuple[pd.DataFrame, list[str], list[str], dict]:
    """Training history of every run of every agent ("name=glob pattern"), the run
    names and each agent's saved config."""
    frames, agents, used, configs = [], [], [], {}
    for spec in specs:
        name, pattern = spec.split("=", 1)
        runs = sorted(Path(r) for r in glob.glob(pattern))
        if not runs:
            raise SystemExit(f"no runs for {pattern}")
        agents.append(name)
        configs[name] = agent_config(runs)
        for run in runs:
            frames.append(run_history(run).assign(agent=name, run=run.name))
            used.append(run.name)
    return pd.concat(frames, ignore_index=True), agents, used, configs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", action="append", required=True, help='"name=glob of run folders"')
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    progress, agents, used, configs = load_progress(args.agent)
    info_dir = args.out / "training_curves_run_info"  # temporary: RunInfo writes here
    info_dir.mkdir(exist_ok=True)
    # RunInfo needs one config file: the first plotted run's own; every agent's config
    # is under "agent_configs".
    first_run = next(Path(r) for r in sorted(glob.glob(args.agent[0].split("=", 1)[1])))
    info = RunInfo(info_dir, "scripts/make_training_curves.py",
                   first_run / "config_resolved.yaml",
                   seeds=sorted({s for c in configs.values() for s in c["seeds"]}),
                   args={"runs": used, "agent": args.agent, "out": str(args.out)})  # fmt: skip
    info.data["agent_configs"] = configs
    plot_training_diagnostics(progress, agents, args.out / "training_curves.png")
    cols = [c for c, _ in TRAINING_PANELS]
    table = progress.groupby(["agent", STEP])[cols].agg(["mean", "std"])
    table.columns = [f"{c}_{s}" for c, s in table.columns]
    table.round(5).to_csv(args.out / "training_curves.csv")
    info.finish(results={"n_runs": len(used)})
    # One small json next to the figure instead of a folder; no machine name (committed).
    data = json.loads((info_dir / "run_info.json").read_text())
    data.get("hardware", {}).pop("host", None)
    (args.out / "training_curves_run_info.json").write_text(json.dumps(data, indent=2))
    for f in info_dir.iterdir():
        f.unlink()
    info_dir.rmdir()
    print(f"Saved: {args.out}/training_curves.png")


if __name__ == "__main__":
    main()
