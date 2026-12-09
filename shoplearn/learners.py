"""The three learning functions of Lab 07, with the signatures that lab08_core expects.

Copied from my Lab 07 notebook (lab07_three_routes.ipynb, cells 6 and 9) without changes to
their bodies:

* ``bellman_backup``: one sweep of value iteration's lookahead, Q(s, a) from V.
* ``epsilon_greedy``: Q-learning's choice of action.
* ``q_update``: Q-learning's sample update of one (state, action) pair.

``bellman_backup`` also returns numbers for orders that do not fit on the shelf;
``run_value_iteration`` and ``greedy_policy`` mask them out, so they are never used.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    return reward + gamma * (p_next @ v).T


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    target = reward + gamma * np.max(q[next_state][mask[next_state]])
    q[state, action] += alpha * (target - q[state, action])
