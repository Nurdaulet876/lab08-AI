# shoplearn: a Q-learner that remembers

Lab 08, Reinforcement Learning, Narxoz University.

`shoplearn` trains a tabular Q-learning agent to run the one-product shop of Lab 07
(`lab08_core.py`, supplied, unchanged). It saves everything it learned to a **checkpoint** and
can continue in a later session exactly where it stopped: training 1000 days and then resuming
for 2000 gives the same table, bit for bit, as training 3000 days in one go, and the earlier
days are not replayed.

## Requirements

- Python **3.12**
- git

Nothing else: no GPU, no API key. The only runtime library is numpy.

## Install (from a fresh clone)

macOS / Linux:

```bash
git clone https://github.com/Nurdaulet876/lab08-AI.git
cd lab08-AI
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/Nurdaulet876/lab08-AI.git
cd lab08-AI
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

All commands below are run **from the repository root** with the virtual environment active.

## Train and evaluate a policy

```bash
python -m shoplearn train --fee 200 --days 3000 --seed 0 --out ck.json
python -m shoplearn evaluate ck.json
```

`evaluate` prints one JSON object. On our machine it printed (shortened):

```json
{"days_trained": 3000, "fee": 200, "seed": 0, "score": 5432.083278649931,
 "optimum": 6065.478214693594, "regret": 633.3949360436627,
 "policy": [5, 6, 0, 0, 3, 0, 0, 0, 0, 0, 0],
 "q_sha256": "4f2ac755e264f344c307850fb76e1e3117f0dba68d107bd7dea6d772be812180", ...}
```

- `score`: exact expected discounted return (γ = 0.95) of the greedy policy of the table.
- `optimum`: the score of value iteration, the best any policy can do.
- `regret = optimum - score`, in tenge.
- `policy[s]`: how many units to order when `s` units are on the shelf.
- `q_sha256`: fingerprint of the table; equal fingerprints mean bit-identical tables.

## Train in several sessions

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out ck.json
python -m shoplearn train --fee 200 --days 2000 --seed 0 --resume ck.json --out ck.json
python -m shoplearn evaluate ck.json
```

This prints `days_trained: 3000` and the **same `q_sha256`** as the single 3000-day run above.

With `--resume`, `--fee` and `--seed` must be given and must match the checkpoint.
`--alpha`, `--half-life` and `--epsilon` may be left out (the saved values are used); if given,
they must match too.

## All options

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
python -m shoplearn evaluate FILE
python -m shoplearn compare --fee F --days N --n-seeds K
```

| option | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train in this run | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration probability | [0, 1] | 0.2 |
| `--n-seeds` | compare: seeds 0 … K−1 | integer ≥ 2 | required |

`compare` runs the three routes of Lab 07 (order-up-to sweep, value iteration, Q-learning) and
prints one JSON object with one entry per route:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

## When something is wrong

A missing, truncated, edited or unknown-version checkpoint, an argument outside its range, or a
resume whose settings do not match: the program prints one line on standard error, exits with
a non-zero code (1 for these, 2 for argparse's usage errors), shows no traceback and does not
write `--out`. A checkpoint is always written to a temporary file and renamed into place, so an
existing checkpoint is never left half-written.

## Run the tests

```bash
python -m pytest
```

The same tests run on GitHub Actions on every push (`.github/workflows/tests.yml`, Ubuntu and
macOS, Python 3.12).

## Layout

```
lab08_core.py            the shop and the Lab 07 harness (supplied, unchanged)
shoplearn/
  __main__.py            entry point of `python -m shoplearn`
  cli.py                 argument parsing, the three commands, error messages
  learners.py            bellman_backup, epsilon_greedy, q_update (Lab 07 functions)
  training.py            the resumable Q-learning loop (Learner, new_learner, train)
  checkpoint.py          saving and loading checkpoints (JSON, float.hex, sha256)
  validate.py            range checks shared by the CLI and the checkpoint reader
  errors.py              ShoplearnError, turned into a one-line message
tests/                   pytest suite
requirements.txt         pinned dependencies
DESIGN.md                design notes
```
