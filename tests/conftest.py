"""Shared helpers for the tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import lab08_core as core
from shoplearn.learners import epsilon_greedy, q_update

REPO_ROOT = Path(__file__).resolve().parent.parent


def reference_q(fee: int, seed: int, days: int, alpha: float = 0.5, half_life: float = 50.0,
                epsilon: float = 0.2) -> np.ndarray:
    """The table that ``lab08_core.run_q_learning`` builds.

    ``run_q_learning`` returns only the greedy policy, not the table, so the update function is
    wrapped to keep a reference to the array it is given (always the same array).
    """
    seen: dict[str, np.ndarray] = {}

    def recording_update(q, *args):
        seen["q"] = q
        q_update(q, *args)

    core.run_q_learning(core.ShopParams(order_fixed_cost=fee), 0.95, days, seed,
                        epsilon_greedy, recording_update, alpha, half_life, epsilon)
    return seen["q"]


@pytest.fixture
def run_cli():
    """Run ``python -m shoplearn ...`` as a separate process, the way the checker does."""

    def run(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                              capture_output=True, text=True, cwd=cwd or REPO_ROOT, env=env,
                              timeout=300)

    return run
