"""Tests for scripts/make_training_curves.py (PPO loss curves, Phase 5)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from smartev2g.envs.make_env import REPO_ROOT
from smartev2g.eval.plots import TRAINING_PANELS

SCRIPT = str(REPO_ROOT / "scripts" / "make_training_curves.py")
STEP = "time/total_timesteps"


def progress(steps, seed: int) -> pd.DataFrame:
    """A train_progress table like SB3's logger writes: every metric = seed + step/7168."""
    df = pd.DataFrame({STEP: steps})
    for col, _ in TRAINING_PANELS:
        df[col] = seed + df[STEP] / 7168
    return df


def fake_run(folder, seed: int, lam: int = 500) -> None:
    """A run folder with a train_progress.csv (first row: no losses yet, as in real
    runs) and the config_resolved.yaml that scripts/train.py saves."""
    folder.mkdir(parents=True)
    df = progress(np.arange(1, 6) * 7168, seed)
    df.loc[0, [c for c, _ in TRAINING_PANELS if c.startswith("train/")]] = np.nan
    df.to_csv(folder / "train_progress.csv", index=False)
    config = {"reward": {"lambda_dep": lam}, "seed": seed}
    (folder / "config_resolved.yaml").write_text(yaml.safe_dump(config))


def run_script(tmp_path, *agents: str):
    out = tmp_path / "out"
    cmd = [sys.executable, SCRIPT, "--out", str(out)]
    for a in agents:
        cmd += ["--agent", f"{a.upper()}={tmp_path}/results/run-{a}_s?"]
    return subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True), out


def test_figure_and_table_from_train_progress(tmp_path):
    """Two agents × two seeds -> png + csv with the mean over seeds per step, and each
    agent's own training config in the run info."""
    for agent, lam in (("a", 500), ("b", 1000)):
        for seed in (0, 1):
            fake_run(tmp_path / "results" / f"run-{agent}_s{seed}", seed, lam)
    result, out = run_script(tmp_path, "a", "b")
    assert result.returncode == 0, result.stderr
    assert (out / "training_curves.png").stat().st_size > 0
    table = pd.read_csv(out / "training_curves.csv")
    last = table[(table["agent"] == "A") & (table[STEP] == 5 * 7168)]
    # reward column: seed 0 ends at 5, seed 1 at 6 -> mean 5.5
    assert last["rollout/ep_rew_mean_mean"].iloc[0] == 5.5
    info = json.loads((out / "training_curves_run_info.json").read_text())
    assert info["agent_configs"]["A"] == {"config": {"reward": {"lambda_dep": 500}},
                                         "seeds": [0, 1]}  # fmt: skip
    assert info["agent_configs"]["B"]["config"]["reward"]["lambda_dep"] == 1000
    assert info["seeds"] == [0, 1]


def test_resumed_run_keeps_its_whole_history(tmp_path):
    """Run stopped after step 5, resumed from its step-3 checkpoint and trained to step
    8: steps 4-5 of the first file are dropped (training threw them away), steps 4-8
    come from the resume file, nothing is counted twice."""
    run = tmp_path / "results" / "run-a_s0"
    fake_run(run, seed=0)
    progress(np.arange(4, 9) * 7168, seed=100).to_csv(
        run / "train_progress_resume1.csv", index=False
    )
    result, out = run_script(tmp_path, "a")
    assert result.returncode == 0, result.stderr
    table = pd.read_csv(out / "training_curves.csv")
    assert list(table[STEP]) == list(np.arange(1, 9) * 7168)
    reward = table.set_index(STEP)["rollout/ep_rew_mean_mean"]
    assert reward[3 * 7168] == 3  # first file, before the checkpoint
    assert reward[4 * 7168] == 104  # resume file, not the dropped first-file row


def test_runs_with_different_configs_are_refused(tmp_path):
    """Seeds of one agent must share their config: a mixed glob is an error."""
    fake_run(tmp_path / "results" / "run-a_s0", seed=0, lam=500)
    fake_run(tmp_path / "results" / "run-a_s1", seed=1, lam=1000)
    result, _ = run_script(tmp_path, "a")
    assert result.returncode != 0
    assert "different configs" in result.stderr
