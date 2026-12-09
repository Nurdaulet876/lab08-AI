"""The checkpoint file: exact round trip, and refusal of anything damaged or foreign."""

import json

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.checkpoint import CheckpointError
from shoplearn.training import Settings, new_learner, train


@pytest.fixture
def saved(tmp_path):
    learner = new_learner(Settings(fee=200, seed=4, half_life=float("inf"), epsilon=0.3))
    train(learner, 345)
    path = tmp_path / "ck.json"
    checkpoint.save(learner, path)
    return learner, path


def test_round_trip_is_exact(saved):
    learner, path = saved
    back = checkpoint.load(path)
    assert back.settings == learner.settings
    assert back.days_trained == learner.days_trained
    assert np.array_equal(back.q, learner.q)  # includes the -inf entries
    assert np.array_equal(back.visits, learner.visits)
    assert back.rng.bit_generator.state == learner.rng.bit_generator.state
    assert back.env.get_state() == learner.env.get_state()


def test_saving_twice_gives_identical_bytes(saved, tmp_path):
    learner, path = saved
    other = tmp_path / "again.json"
    checkpoint.save(learner, other)
    assert other.read_bytes() == path.read_bytes()


def test_no_temporary_files_left_behind(saved, tmp_path):
    assert [p.name for p in tmp_path.iterdir()] == ["ck.json"]


def test_missing_file(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        checkpoint.load(tmp_path / "nope.json")


@pytest.mark.parametrize("keep", [0.0, 0.1, 0.5, 0.99])
def test_truncated_file(saved, keep):
    _, path = saved
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep)])
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_binary_garbage(saved):
    _, path = saved
    path.write_bytes(b"\xff\xfe\x00garbage")
    with pytest.raises(CheckpointError, match="damaged"):
        checkpoint.load(path)


def test_not_a_checkpoint(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"hello": "world"}')
    with pytest.raises(CheckpointError, match="not a shoplearn checkpoint"):
        checkpoint.load(path)


def test_unknown_version(saved):
    _, path = saved
    doc = json.loads(path.read_text())
    doc["version"] = 2
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="version 2"):
        checkpoint.load(path)


def test_edited_contents_fail_the_checksum(saved):
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["days_trained"] += 1
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="checksum"):
        checkpoint.load(path)


def test_consistent_but_invalid_contents_are_refused(saved):
    """Even with a recomputed checksum, impossible contents do not load."""
    _, path = saved
    doc = json.loads(path.read_text())
    doc["payload"]["settings"]["alpha"] = (2.0).hex()
    doc["sha256"] = checkpoint.hashlib.sha256(checkpoint._canonical(doc["payload"])).hexdigest()
    path.write_text(json.dumps(doc))
    with pytest.raises(CheckpointError, match="alpha"):
        checkpoint.load(path)


def test_unwritable_target(tmp_path):
    learner = new_learner(Settings(fee=0, seed=0))
    train(learner, 1)
    with pytest.raises(CheckpointError, match="cannot write"):
        checkpoint.save(learner, tmp_path / "no" / "such" / "folder" / "ck.json")
