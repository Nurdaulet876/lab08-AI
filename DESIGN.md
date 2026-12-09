# Design notes


Replace the guidance below with your own text and **delete the line above**; a file that still carries it counts
as not written. Short and specific beats long. Every number must be one your own program printed.

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Table Q, shape 11 × 11, `-inf` on orders that do not fit | Saved (every float as `float.hex`) | It *is* what was learned; `float.hex` gives back the same 64 bits, including `-inf`. |
| Visit count of every (stock, order) pair | Saved | The step size of the next update is `alpha / (1 + n / half_life)`; without `n` the resumed run would use the wrong step. |
| State of the agent's exploration generator (PCG64) | Saved (`bit_generator.state`) | The next ε-greedy draws must be the ones the long run would make. Re-seeding would restart the stream from day 0. |
| State of the shop: stock, day of the 100-day episode, demand generator | Saved (`InventoryEnv.get_state()`) | The next demand and the end of the episode (a reset after day 100) depend on it. The current stock is not stored a second time; it is read from this state. |
| fee, seed, alpha, half-life, epsilon | Saved | Needed to continue and to refuse a resume with different settings. |
| Days trained over all sessions | Saved (and checked against the sum of the visit counts) | `evaluate` reports it. |
| Format name, version, sha256 of the contents | Saved | To refuse foreign, damaged and future-version files. |
| Shop parameters other than the fee, γ = 0.95, the legality mask | Recomputed | Fixed by `lab08_core` and the assignment; they follow from the fee. |
| Greedy policy, its score, the optimum, regret, `q_sha256` | Recomputed by `evaluate` | They are functions of Q and the fee. Value iteration on 11 states takes a fraction of a second, and a stored copy could disagree with the table. |

**Why not save only fee, seed and number of days and replay?** The program is deterministic, so
replay would give the right table today. But:

- *Cost grows with the history.* Training 200 000 days took 5.49 s on our machine; resuming
  one more day from the checkpoint took 0.39 s, most of it Python start-up and loading numpy.
  With replay every session pays for all earlier sessions again.
- *Replay is fragile.* It reproduces the table only if every piece of code and library on the way
  is unchanged: a different numpy random stream, a fixed bug in `epsilon_greedy` or a changed
  step-size rule would silently produce a different table, and the "remembered" knowledge
  would be gone. A checkpoint holds the result itself.
- The assignment forbids it: resuming must not replay the earlier days. A test checks this by
  counting the shop's `step` calls in a resumed session.

## 2. Tools and storage

- **Checkpoint format: JSON**, every float written as `float.hex`, plus a sha256 of the
  contents and a format version.
  *Alternatives:* `numpy.savez` (`.npz`) and `pickle`.
  *Why:* the generator state is a nested dict with 128-bit integers, which `.npz` can only store
  through pickle; loading a pickle runs code from the file, which is unsafe for a file that
  may come from someone else. JSON is plain text that can be inspected and diffed, and the
  standard library reads it. Plain JSON numbers cannot hold `-inf` or `inf` (the table's illegal
  entries and a constant step size); `float.hex` strings hold them exactly. The checksum turns
  a truncated or hand-edited file into a clear error rather than a wrong table. The file is
  about 4.5 KB.
- **Command line library: `argparse`** (standard library).
  *Alternative:* `click` or `typer`.
  *Why:* three subcommands with simple typed options do not need more, and every extra library
  is one more thing to pin and install. Argument types do the range checks, so a value out of
  range is reported in argparse's usual one-line form before any work is done.
- **Test tool: `pytest`.**
  *Alternative:* `unittest` (standard library).
  *Why:* parametrised tests (`@pytest.mark.parametrize`) let one test cover many day splits and
  many bad arguments, and the `tmp_path` fixture gives every test its own folder for
  checkpoints. The CLI tests run the program as a separate process (`python -m shoplearn`),
  the way the checker does.
- **Dependency pinning: `requirements.txt` with exact `==` versions**, including pytest's own
  dependencies.
  *Alternative:* `uv sync` with `uv.lock`.
  *Why:* it needs only pip, which every Python 3.12 has, and `pip install -r requirements.txt`
  in a fresh virtual environment was tested. The program runs from the repository root, so the
  package does not need to be installed (`-e .` is not needed); `pyproject.toml` holds the
  project metadata and the pytest settings.
- **CI: GitHub Actions.**
  *Alternative:* GitLab CI or another hosted CI service.
  *Why:* the repository lives on GitHub, so Actions needs no extra account. The workflow installs
  the pinned versions on Python 3.12, runs the tests on Windows (where I developed it), Ubuntu and macOS (the reference solution was run on a Mac), and then runs train → resume → evaluate → compare from the repository root, as a stranger following the README would.
  
## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| Checkpoint missing | `checkpoint '…' not found`, exit 1 | `test_checkpoint.py::test_missing_file`, `test_cli.py::test_bad_checkpoint[missing]` |
| Checkpoint truncated or empty | `… is damaged (not valid JSON, maybe truncated)`, exit 1 | `test_truncated_file`, `test_bad_checkpoint[truncated]`, `test_bad_checkpoint[empty]` |
| Binary garbage | `… is damaged (not UTF-8 text)`, exit 1 | `test_binary_garbage` |
| A JSON file that is not a checkpoint | `… is not a shoplearn checkpoint`, exit 1 | `test_not_a_checkpoint` |
| Unknown format version | `… has format version 2; this program reads version 1 only`, exit 1 | `test_unknown_version`, `test_bad_checkpoint[version]` |
| Contents edited by hand | `… is damaged (checksum does not match …)`, exit 1 | `test_edited_contents_fail_the_checksum` |
| Valid checksum but impossible contents (alpha = 2, wrong shapes, …) | `… is damaged: alpha must be in (0, 1] …`, exit 1 | `test_consistent_but_invalid_contents_are_refused` |
| Missing or out-of-range argument | argparse usage line and message, exit 2 | `test_cli.py::test_bad_arguments` (15 cases), `test_missing_out_is_an_error`, `test_compare_bad_arguments` |
| Resume with a different fee, seed, alpha, half-life or epsilon | `resume does not match the checkpoint: --fee 201 but the checkpoint has 200`, exit 1 | `test_resume_mismatch_is_an_error` (5 cases), `test_failed_resume_leaves_the_old_checkpoint_alone` |
| `--out` in a folder that does not exist | `cannot write checkpoint '…': No such file or directory`, exit 1 | `test_unwritable_target` |

**A failure the program does not handle:** a checkpoint written with a *different version of
`lab08_core.py`* (say, a shop whose prices changed) still loads if it has the same fee, and
training continues on a different shop without any warning. Handling it would mean saving a
fingerprint of the shop in the checkpoint (for example a sha256 of `asdict(ShopParams)` and of the
transition table) and refusing to resume when it differs. Two processes writing the same `--out`
at the same time are not handled either (the last rename wins); that would need a file lock.

## 4. AI-use declaration

Several AI tools, including AI agents were used during this lab work:

ChatGPT:

- To translate the task criteria and task instructions into Russian.

Claude: 

- To get the instructions about how to work with data from lab 7.

- To complete the code part, get commnads for checking usability. It produced everything in `shoplearn/` except the bodies of the three functions in `learners.py`,
  which are my own lab 7 code copied unchanged from my lab 7 notebook; all of `tests/`, `.github/workflows/tests.yml`, `requirements.txt`, `pyproject.toml`
  and the additions to `.gitignore`.

- For writing the template for DESIGN and README files. 
