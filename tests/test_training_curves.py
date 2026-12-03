"""Tests for scripts/make_training_curves.py (PPO loss curves, Phase 5)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd

from smartev2g.envs.make_env import REPO_ROOT
from smartev2g.eval.plots import TRAINING_PANELS


def fake_run(folder, seed: int) -> None:
    """A run folder with a train_progress.csv like SB3's logger writes (first row: no
    losses yet, as in real runs)."""
    folder.mkdir(parents=True)
    steps = np.arange(1, 6) * 7168
    df = pd.DataFrame({"time/total_timesteps": steps})
    for i, (col, _) in enumerate(TRAINING_PANELS):
        df[col] = np.linspace(0, 1, 5) * (i + 1) + seed
    df.loc[0, [c for c, _ in TRAINING_PANELS if c.startswith("train/")]] = np.nan
    df.to_csv(folder / "train_progress.csv", index=False)


def test_figure_and_table_from_train_progress(tmp_path):
    """Two agents × two seeds -> png + csv with the mean over seeds per step."""
    for agent in ("a", "b"):
        for seed in (0, 1):
            fake_run(tmp_path / "results" / f"run-{agent}_s{seed}", seed)
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "make_training_curves.py"),
         "--agent", f"A={tmp_path}/results/run-a_s?", "--agent", f"B={tmp_path}/results/run-b_s?",
         "--out", str(out)],
        check=True, cwd=REPO_ROOT,
    )  # fmt: skip
    assert (out / "training_curves.png").stat().st_size > 0
    assert (out / "training_curves_run_info.json").exists()
    table = pd.read_csv(out / "training_curves.csv")
    last = table[(table["agent"] == "A") & (table["time/total_timesteps"] == 5 * 7168)]
    # reward column: seed 0 ends at 1, seed 1 at 2 -> mean 1.5
    assert last["rollout/ep_rew_mean_mean"].iloc[0] == 1.5
