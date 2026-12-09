"""Range checks for the settings, shared by the command line and the checkpoint reader.

Keeping them in one place means a checkpoint can never hold a value the command line would
have refused.
"""

from __future__ import annotations

import math

from shoplearn.errors import ShoplearnError


def check_fee(fee: int) -> int:
    """Delivery fee: an integer >= 0."""
    if isinstance(fee, bool) or not isinstance(fee, int) or fee < 0:
        raise ShoplearnError(f"fee must be an integer >= 0, got {fee!r}")
    return fee


def check_seed(seed: int) -> int:
    """Seed: an integer >= 0."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ShoplearnError(f"seed must be an integer >= 0, got {seed!r}")
    return seed


def check_days(days: int) -> int:
    """Days to train in one run: an integer >= 1."""
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ShoplearnError(f"days must be an integer >= 1, got {days!r}")
    return days


def check_n_seeds(n_seeds: int) -> int:
    """Number of seeds for compare: an integer >= 2 (a spread needs two runs)."""
    if isinstance(n_seeds, bool) or not isinstance(n_seeds, int) or n_seeds < 2:
        raise ShoplearnError(f"n-seeds must be an integer >= 2, got {n_seeds!r}")
    return n_seeds


def check_alpha(alpha: float) -> float:
    """First step size: in (0, 1]."""
    if not isinstance(alpha, float) or not 0.0 < alpha <= 1.0:
        raise ShoplearnError(f"alpha must be in (0, 1], got {alpha!r}")
    return alpha


def check_half_life(half_life: float) -> float:
    """Step-size half-life in visits: > 0; ``inf`` keeps the step size constant."""
    if not isinstance(half_life, float) or math.isnan(half_life) or not half_life > 0.0:
        raise ShoplearnError(f"half-life must be > 0 (inf allowed), got {half_life!r}")
    return half_life


def check_epsilon(epsilon: float) -> float:
    """Exploration probability: in [0, 1]."""
    if not isinstance(epsilon, float) or not 0.0 <= epsilon <= 1.0:
        raise ShoplearnError(f"epsilon must be in [0, 1], got {epsilon!r}")
    return epsilon
