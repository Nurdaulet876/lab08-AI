"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every problem the user can fix (bad argument, missing or damaged checkpoint, mismatched resume)
ends with one line on standard error and a non-zero exit code, never a traceback, and never
with a written ``--out`` file: the file is written only after everything else has succeeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from lab08_core import (compare_strategies, describe_policy, greedy_policy, legal_mask,
                        run_value_iteration, score_policy)
from shoplearn import checkpoint
from shoplearn.errors import ShoplearnError
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Learner, Settings, new_learner, train)
from shoplearn.validate import (check_alpha, check_days, check_epsilon, check_fee,
                                check_half_life, check_n_seeds, check_seed)

EXIT_ERROR = 1


# --- argument types: argparse calls these and prints their message on failure ---------------

def _arg_type(convert: Callable[[str], Any], check: Callable[[Any], Any],
              what: str) -> Callable[[str], Any]:
    def parse(text: str) -> Any:
        try:
            value = convert(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not {what}") from None
        try:
            return check(value)
        except ShoplearnError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None
    parse.__name__ = what  # argparse uses the name in some messages
    return parse


FEE = _arg_type(int, check_fee, "an integer")
SEED = _arg_type(int, check_seed, "an integer")
DAYS = _arg_type(int, check_days, "an integer")
N_SEEDS = _arg_type(int, check_n_seeds, "an integer")
ALPHA = _arg_type(float, check_alpha, "a number")
HALF_LIFE = _arg_type(float, check_half_life, "a number")
EPSILON = _arg_type(float, check_epsilon, "a number")


def build_parser() -> argparse.ArgumentParser:
    """The parser for all three subcommands."""
    parser = argparse.ArgumentParser(
        prog="python -m shoplearn",
        description="Q-learning for the Lab 08 shop, with checkpoints that resume exactly.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("train", help="train (or continue training) and write a checkpoint")
    p.add_argument("--fee", type=FEE, required=True, help="delivery fee, integer >= 0")
    p.add_argument("--days", type=DAYS, required=True, help="days to train in this run, >= 1")
    p.add_argument("--seed", type=SEED, required=True, help="seed of the run, integer >= 0")
    p.add_argument("--out", required=True, metavar="FILE", help="checkpoint to write")
    p.add_argument("--resume", metavar="FILE", help="checkpoint to continue from")
    p.add_argument("--alpha", type=ALPHA, help=f"first step size in (0, 1], default {DEFAULT_ALPHA}")
    p.add_argument("--half-life", type=HALF_LIFE, dest="half_life",
                   help=f"step-size half-life in visits, > 0 or inf, default {DEFAULT_HALF_LIFE:g}")
    p.add_argument("--epsilon", type=EPSILON,
                   help=f"exploration in [0, 1], default {DEFAULT_EPSILON}")
    p.set_defaults(handler=cmd_train)

    p = sub.add_parser("evaluate", help="print one JSON object describing a checkpoint")
    p.add_argument("file", metavar="FILE", help="checkpoint to evaluate")
    p.set_defaults(handler=cmd_evaluate)

    p = sub.add_parser("compare", help="run the three routes of Lab 07 and print JSON")
    p.add_argument("--fee", type=FEE, required=True, help="delivery fee, integer >= 0")
    p.add_argument("--days", type=DAYS, required=True, help="days of Q-learning per seed, >= 1")
    p.add_argument("--n-seeds", type=N_SEEDS, required=True, dest="n_seeds",
                   help="seeds 0 .. K-1, K >= 2")
    p.set_defaults(handler=cmd_compare)
    return parser


# --- train --------------------------------------------------------------------------------

def _resume_learner(args: argparse.Namespace) -> Learner:
    """Load ``--resume`` and check that every setting given on the command line matches it."""
    learner = checkpoint.load(args.resume)
    saved = learner.settings
    given = {"fee": args.fee, "seed": args.seed, "alpha": args.alpha,
             "half-life": args.half_life, "epsilon": args.epsilon}
    stored = {"fee": saved.fee, "seed": saved.seed, "alpha": saved.alpha,
              "half-life": saved.half_life, "epsilon": saved.epsilon}
    wrong = [f"--{name} {given[name]:g} but the checkpoint has {stored[name]:g}"
             for name in given if given[name] is not None and given[name] != stored[name]]
    if wrong:
        raise ShoplearnError("resume does not match the checkpoint: " + "; ".join(wrong))
    return learner


def cmd_train(args: argparse.Namespace) -> int:
    """Train ``--days`` days, from scratch or from ``--resume``, and write ``--out``."""
    if args.resume is not None:
        learner = _resume_learner(args)
    else:
        learner = new_learner(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    train(learner, args.days)
    checkpoint.save(learner, args.out)
    unit = "day" if args.days == 1 else "days"
    print(f"trained {args.days} {unit} ({learner.days_trained} in total), wrote {args.out}")
    return 0


# --- evaluate -----------------------------------------------------------------------------

def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table that the assignment defines."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluation(learner: Learner) -> dict[str, Any]:
    """Everything ``evaluate`` prints, as a dict."""
    s = learner.settings
    params = s.params()
    mask = legal_mask(params)
    policy = greedy_policy(learner.q, mask, "Q-learning")
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": learner.days_trained,
        "fee": s.fee,
        "seed": s.seed,
        "alpha": s.alpha,
        # JSON has no infinity; a constant step size is written as the string "inf".
        "half_life": s.half_life if math.isfinite(s.half_life) else "inf",
        "epsilon": s.epsilon,
        "gamma": GAMMA,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_description": describe_policy(policy),
        "q_sha256": q_sha256(learner.q),
    }


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Print the evaluation of a checkpoint as one JSON object."""
    print(json.dumps(evaluation(checkpoint.load(args.file)), allow_nan=False))
    return 0


# --- compare ------------------------------------------------------------------------------

def comparison(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """The three routes of Lab 07 on one shop, as the dict ``compare`` prints."""
    params = Settings(fee=fee, seed=0).params()
    cmp = compare_strategies(params, GAMMA, backup=bellman_backup, choose_action=epsilon_greedy,
                             update=q_update, q_steps=days, seeds=tuple(range(n_seeds)))
    # Wall-clock time differs between runs; leave it out so the same command prints the same.
    routes = [{k: v for k, v in row.items() if k != "seconds_per_run"} for row in cmp.rows()]
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": cmp.optimum,
            "routes": routes}


def cmd_compare(args: argparse.Namespace) -> int:
    """Print the comparison as one JSON object."""
    print(json.dumps(comparison(args.fee, args.days, args.n_seeds), allow_nan=False))
    return 0


# --- entry point --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    """Run the program; return the exit code.

    argparse itself exits with code 2 and a usage line for missing or malformed arguments.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except ShoplearnError as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("shoplearn: interrupted; nothing was written", file=sys.stderr)
        return 130
