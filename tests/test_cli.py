"""The program as the checker sees it: separate processes, exit codes, stdout and stderr."""

import hashlib
import json

import numpy as np
import pytest

from tests.conftest import reference_q

KEYS = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy", "q_sha256"}


def sha(q):
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(run_cli, path):
    result = run_cli("evaluate", path)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)  # fails unless stdout is exactly one JSON value


def assert_clean_failure(result, out=None):
    assert result.returncode != 0
    assert result.stderr.strip(), "a failure must say what is wrong"
    assert "Traceback" not in result.stderr
    if out is not None:
        assert not out.exists(), "--out must not be written on failure"


def test_train_then_evaluate(run_cli, tmp_path):
    out = tmp_path / "ck.json"
    assert run_cli("train", "--fee", 200, "--days", 600, "--seed", 1, "--out", out).returncode == 0
    report = evaluate(run_cli, out)
    assert KEYS <= report.keys()
    assert (report["days_trained"], report["fee"], report["seed"]) == (600, 200, 1)
    assert report["q_sha256"] == sha(reference_q(200, 1, 600))
    assert report["regret"] == pytest.approx(report["optimum"] - report["score"])
    assert report["regret"] >= -1e-6
    assert len(report["policy"]) == 11
    assert all(0 <= order <= 10 - stock for stock, order in enumerate(report["policy"]))


def test_resume_on_the_command_line_equals_one_run(run_cli, tmp_path):
    ck = tmp_path / "ck.json"
    assert run_cli("train", "--fee", 100, "--days", 150, "--seed", 7, "--half-life", "inf",
                   "--out", ck).returncode == 0
    # --out is the same file as --resume; the optional settings are left out on purpose
    assert run_cli("train", "--fee", 100, "--days", 350, "--seed", 7, "--resume", ck,
                   "--out", ck).returncode == 0
    report = evaluate(run_cli, ck)
    assert report["days_trained"] == 500
    assert report["q_sha256"] == sha(reference_q(100, 7, 500, half_life=float("inf")))


def test_resume_accepts_matching_optional_settings(run_cli, tmp_path):
    ck, out = tmp_path / "ck.json", tmp_path / "next.json"
    run_cli("train", "--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0.3, "--out", ck)
    result = run_cli("train", "--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0.3,
                     "--half-life", 50, "--epsilon", 0.2, "--resume", ck, "--out", out)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("flag,value", [("--fee", 201), ("--seed", 2), ("--alpha", 0.4),
                                        ("--half-life", 10), ("--epsilon", 0.1)])
def test_resume_mismatch_is_an_error(run_cli, tmp_path, flag, value):
    ck, out = tmp_path / "ck.json", tmp_path / "next.json"
    run_cli("train", "--fee", 200, "--days", 10, "--seed", 1, "--out", ck)
    args = {"--fee": 200, "--seed": 1, flag: value}
    flat = [str(x) for pair in args.items() for x in pair]
    result = run_cli("train", *flat, "--days", 5, "--resume", ck, "--out", out)
    assert_clean_failure(result, out)
    assert "match" in result.stderr


def test_failed_resume_leaves_the_old_checkpoint_alone(run_cli, tmp_path):
    ck = tmp_path / "ck.json"
    run_cli("train", "--fee", 200, "--days", 10, "--seed", 1, "--out", ck)
    before = ck.read_bytes()
    result = run_cli("train", "--fee", 999, "--days", 5, "--seed", 1, "--resume", ck, "--out", ck)
    assert_clean_failure(result)
    assert ck.read_bytes() == before


BAD_ARGS = [
    ["--days", 10, "--seed", 0],                       # --fee missing
    ["--fee", 0, "--seed", 0],                         # --days missing
    ["--fee", 0, "--days", 10],                        # --seed missing
    ["--fee", -1, "--days", 10, "--seed", 0],
    ["--fee", 2.5, "--days", 10, "--seed", 0],
    ["--fee", 0, "--days", 0, "--seed", 0],
    ["--fee", 0, "--days", "ten", "--seed", 0],
    ["--fee", 0, "--days", 10, "--seed", -3],
    ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 0],
    ["--fee", 0, "--days", 10, "--seed", 0, "--alpha", 1.01],
    ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", 0],
    ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", -5],
    ["--fee", 0, "--days", 10, "--seed", 0, "--half-life", "nan"],
    ["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", -0.1],
    ["--fee", 0, "--days", 10, "--seed", 0, "--epsilon", 1.5],
]


@pytest.mark.parametrize("args", BAD_ARGS)
def test_bad_arguments(run_cli, tmp_path, args):
    out = tmp_path / "ck.json"
    assert_clean_failure(run_cli("train", *args, "--out", out), out)


def test_missing_out_is_an_error(run_cli):
    assert_clean_failure(run_cli("train", "--fee", 0, "--days", 1, "--seed", 0))


def test_edge_values_are_accepted(run_cli, tmp_path):
    out = tmp_path / "ck.json"
    result = run_cli("train", "--fee", 0, "--days", 1, "--seed", 0, "--alpha", 1,
                     "--epsilon", 0, "--half-life", "inf", "--out", out)
    assert result.returncode == 0, result.stderr
    assert evaluate(run_cli, out)["days_trained"] == 1


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty", "version"])
def test_bad_checkpoint(run_cli, tmp_path, damage):
    ck, out = tmp_path / "ck.json", tmp_path / "next.json"
    run_cli("train", "--fee", 200, "--days", 50, "--seed", 1, "--out", ck)
    if damage == "missing":
        ck.unlink()
    elif damage == "truncated":
        ck.write_bytes(ck.read_bytes()[:-40])
    elif damage == "empty":
        ck.write_bytes(b"")
    else:
        doc = json.loads(ck.read_text())
        doc["version"] = 99
        ck.write_text(json.dumps(doc))
    assert_clean_failure(run_cli("evaluate", ck))
    assert_clean_failure(run_cli("train", "--fee", 200, "--days", 5, "--seed", 1,
                                 "--resume", ck, "--out", out), out)


def test_same_command_same_checkpoint(run_cli, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    run_cli("train", "--fee", 200, "--days", 300, "--seed", 5, "--out", a)
    run_cli("train", "--fee", 200, "--days", 300, "--seed", 5, "--out", b)
    assert a.read_bytes() == b.read_bytes()


def test_compare(run_cli):
    result = run_cli("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    names = [r["route"] for r in report["routes"]]
    assert names == ["order-up-to sweep", "value iteration", "Q-learning"]
    for route in report["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= route.keys()
    assert report["routes"][1]["regret_mean"] == 0.0


@pytest.mark.parametrize("args", [["--fee", 0, "--days", 10, "--n-seeds", 1],
                                  ["--fee", 0, "--days", 0, "--n-seeds", 2],
                                  ["--days", 10, "--n-seeds", 2]])
def test_compare_bad_arguments(run_cli, args):
    assert_clean_failure(run_cli("compare", *args))


def test_no_command(run_cli):
    assert_clean_failure(run_cli())
