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
training_curves_run_info.json.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd

from smartev2g.eval.plots import TRAINING_PANELS, plot_training_diagnostics
from smartev2g.utils.run_info import RunInfo


def load_progress(specs: list[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """train_progress.csv of every run of every agent ("name=glob pattern")."""
    frames, agents, used = [], [], []
    for spec in specs:
        name, pattern = spec.split("=", 1)
        runs = sorted(Path(r) for r in glob.glob(pattern))
        if not runs:
            raise SystemExit(f"no runs for {pattern}")
        agents.append(name)
        for run in runs:
            df = pd.read_csv(run / "train_progress.csv")
            frames.append(df.assign(agent=name, run=run.name))
            used.append(run.name)
    return pd.concat(frames, ignore_index=True), agents, used


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--agent", action="append", required=True, help='"name=glob of run folders"')
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    progress, agents, used = load_progress(args.agent)
    info_dir = args.out / "training_curves_run_info"  # temporary: RunInfo writes here
    info_dir.mkdir(exist_ok=True)
    info = RunInfo(info_dir, "scripts/make_training_curves.py",
                   "configs/experiments/p4_arrival.yaml", seeds=[],
                   args={"runs": used, "agent": args.agent, "out": str(args.out)})  # fmt: skip
    plot_training_diagnostics(progress, agents, args.out / "training_curves.png")
    cols = [c for c, _ in TRAINING_PANELS]
    table = progress.groupby(["agent", "time/total_timesteps"])[cols].agg(["mean", "std"])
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
