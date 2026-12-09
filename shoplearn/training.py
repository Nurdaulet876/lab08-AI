"""Q-learning on the shop, split into sessions that can stop and continue.

``run_q_learning`` in ``lab08_core`` runs its whole loop in one call and keeps everything in
local variables. Here the same loop works on a ``Learner`` object that holds every one of those
variables, so the loop can stop after any day, the object can be written to a file, and a later
session can continue with exactly the numbers the single long run would have had.

What the loop of ``run_q_learning`` depends on, and where it lives here:

* the table ``q`` and the visit counts (step size ``alpha / (1 + n / half_life)``) -> arrays;
* the agent's exploration generator, seeded from ``SeedSequence(seed).spawn(2)[1]`` -> ``rng``;
* the shop: its demand generator, the stock and the day of the 100-day episode -> ``env``;
* the settings (fee, seed, alpha, half-life, epsilon) and the number of days so far.

The current stock is not stored separately: it is always the stock of ``env``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Two sessions may continue each other only if these match."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON

    def params(self) -> ShopParams:
        """The shop with this delivery fee; everything else is the default shop."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class Learner:
    """Everything the training loop needs to take its next step.

    Attributes:
        settings: The run's settings.
        q: Action values, shape ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: Updates so far of each (state, action) pair (float, as in ``run_q_learning``).
        rng: The agent's exploration generator.
        env: The shop, including its demand generator and the day of the episode.
        days_trained: Days played over all sessions.
    """

    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    rng: np.random.Generator
    env: InventoryEnv
    days_trained: int = 0

    @property
    def mask(self) -> np.ndarray:
        """Legal orders of the shop."""
        return legal_mask(self.env.params)

    @property
    def stock(self) -> int:
        """The stock the agent sees next morning."""
        stock = self.env.get_state()["stock"]
        assert stock is not None, "the shop has not been reset"
        return int(stock)


def new_learner(settings: Settings) -> Learner:
    """A learner on day 0, set up exactly as ``run_q_learning`` sets up its loop."""
    params = settings.params()
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    env = InventoryEnv(params)
    env.reset(seed=env_seed)
    return Learner(settings, q, np.zeros(mask.shape), np.random.default_rng(agent_seed), env)


def train(learner: Learner, n_days: int) -> None:
    """Play ``n_days`` more days, updating ``learner`` in place.

    The body is the loop of ``run_q_learning`` line for line, so ``train(new_learner(s), a)``
    followed by ``train(..., b)`` gives the same table as one call with ``a + b`` days.
    """
    if n_days < 0:
        raise ValueError("n_days must not be negative")
    s, mask = learner.settings, learner.mask
    q, visits, env, rng = learner.q, learner.visits, learner.env, learner.rng
    state = learner.stock
    for _ in range(n_days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
        learner.days_trained += 1
