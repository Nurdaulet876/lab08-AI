"""The part that remembers: one long run == the same days split over sessions, bit for bit."""

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.training import Settings, new_learner, train
from tests.conftest import reference_q

# Day counts around the 100-day episode boundary are where a resume is most likely to go wrong.
DAYS = [1, 99, 100, 101, 250, 1000]


@pytest.mark.parametrize("days", DAYS)
def test_fresh_run_equals_run_q_learning(days):
    learner = new_learner(Settings(fee=200, seed=3))
    train(learner, days)
    assert np.array_equal(learner.q, reference_q(200, 3, days))
    assert learner.days_trained == days


@pytest.mark.parametrize("alpha,half_life,epsilon", [(0.5, float("inf"), 0.2), (1.0, 7.5, 0.0),
                                                     (0.1, 50.0, 1.0)])
def test_fresh_run_equals_run_q_learning_other_settings(alpha, half_life, epsilon):
    learner = new_learner(Settings(fee=0, seed=11, alpha=alpha, half_life=half_life,
                                   epsilon=epsilon))
    train(learner, 777)
    assert np.array_equal(learner.q, reference_q(0, 11, 777, alpha, half_life, epsilon))


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 100), (101, 399), (250, 750), (1, 999)])
def test_split_through_checkpoint_equals_one_run(tmp_path, a, b):
    settings = Settings(fee=150, seed=5)
    path = tmp_path / "ck.json"
    first = new_learner(settings)
    train(first, a)
    checkpoint.save(first, path)
    del first  # nothing survives but the file

    second = checkpoint.load(path)
    train(second, b)

    once = new_learner(settings)
    train(once, a + b)
    assert np.array_equal(second.q, once.q)
    assert np.array_equal(second.visits, once.visits)
    assert second.days_trained == a + b


def test_many_sessions_equal_one_run(tmp_path):
    settings = Settings(fee=300, seed=2, half_life=float("inf"))
    path = tmp_path / "ck.json"
    chunks = [37, 63, 100, 1, 299, 500]
    learner = new_learner(settings)
    train(learner, chunks[0])
    checkpoint.save(learner, path)
    for n in chunks[1:]:
        learner = checkpoint.load(path)
        train(learner, n)
        checkpoint.save(learner, path)
    assert np.array_equal(checkpoint.load(path).q, reference_q(300, 2, sum(chunks),
                                                               half_life=float("inf")))


def test_resume_does_not_replay_earlier_days(tmp_path):
    """A resumed session must play only its own days on the shop."""
    path = tmp_path / "ck.json"
    learner = new_learner(Settings(fee=200, seed=0))
    train(learner, 500)
    checkpoint.save(learner, path)

    resumed = checkpoint.load(path)
    calls = 0
    real_step = resumed.env.step

    def counting_step(action):
        nonlocal calls
        calls += 1
        return real_step(action)

    resumed.env.step = counting_step
    train(resumed, 20)
    assert calls == 20


def test_same_input_same_output():
    one, two = new_learner(Settings(fee=200, seed=9)), new_learner(Settings(fee=200, seed=9))
    train(one, 400)
    train(two, 400)
    assert np.array_equal(one.q, two.q)


def test_different_seeds_differ():
    one, two = new_learner(Settings(fee=200, seed=1)), new_learner(Settings(fee=200, seed=2))
    train(one, 400)
    train(two, 400)
    assert not np.array_equal(one.q, two.q)
