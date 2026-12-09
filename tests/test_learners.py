"""The three Lab 07 functions, against the checks shipped in lab08_core and a few edge cases."""

import numpy as np

import lab08_core as core
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_supplied_checks_pass():
    core.check_bellman_backup(bellman_backup)
    core.check_q_learning(epsilon_greedy, q_update)


def test_backup_shape_and_finite_on_legal_orders():
    params = core.ShopParams()
    p_next, reward = core.transition_model(params)
    mask = core.legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.arange(params.n_states, dtype=float), 0.95)
    assert q.shape == mask.shape
    assert np.isfinite(q[mask]).all()


def test_epsilon_greedy_never_picks_an_order_that_does_not_fit():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    rng = np.random.default_rng(1)
    for stock in range(11):
        for _ in range(50):
            assert mask[stock, epsilon_greedy(q, stock, 1.0, mask, rng)]


def test_greedy_ties_go_to_the_smaller_order():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    q[4, 2] = q[4, 5] = 7.0
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 2


def test_update_ignores_illegal_orders_of_next_state():
    mask = core.legal_mask(core.ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    q[10, 0] = 3.0  # stock 10: only order 0 fits
    q_update(q, 0, 0, 1.0, 10, 1.0, 0.5, mask)
    assert q[0, 0] == 1.0 + 0.5 * 3.0


def test_value_iteration_reaches_the_optimum():
    vi = core.run_value_iteration(core.ShopParams(), 0.95, bellman_backup)
    best_order_up_to = max(core.score_policy(core.ShopParams(), core.order_up_to_policy(
        core.ShopParams(), level), 0.95) for level in range(11))
    assert vi.score >= best_order_up_to - 1e-6
