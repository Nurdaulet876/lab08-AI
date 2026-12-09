"""Write a ``Learner`` to a file and read it back, bit for bit.

The file is UTF-8 JSON::

    {"format": "shoplearn-checkpoint", "version": 1, "sha256": "...", "payload": {...}}

* Every float is written with ``float.hex`` (e.g. ``"-0x1.2a3p+9"``, ``"-inf"``). That string
  turns back into exactly the same 64 bits, and it can also hold ``-inf`` (the illegal orders of
  the table) and ``inf`` (a constant step size), which plain JSON numbers cannot.
* ``sha256`` is the hash of the payload written in a canonical form. A file that was cut short,
  edited by hand or damaged on disk no longer matches it and is refused.
* ``version`` lets a later program refuse, or convert, files it does not understand.

A file is written to a temporary name in the same folder and then renamed over the target, so a
crash in the middle never leaves a half-written checkpoint where the old one was.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.errors import ShoplearnError
from shoplearn.training import Learner, Settings
from shoplearn.validate import (check_alpha, check_epsilon, check_fee, check_half_life,
                                check_seed)

FORMAT = "shoplearn-checkpoint"
VERSION = 1


class CheckpointError(ShoplearnError):
    """The checkpoint is missing, damaged, or of a format this program does not read."""


def _canonical(payload: dict[str, Any]) -> bytes:
    """The bytes the checksum is taken over: sorted keys, no spaces."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _to_payload(learner: Learner) -> dict[str, Any]:
    s = learner.settings
    return {
        "settings": {"fee": s.fee, "seed": s.seed, "alpha": s.alpha.hex(),
                     "half_life": s.half_life.hex(), "epsilon": s.epsilon.hex()},
        "days_trained": learner.days_trained,
        "q": [[float(x).hex() for x in row] for row in learner.q],
        "visits": [[int(x) for x in row] for row in learner.visits],
        "agent_rng": learner.rng.bit_generator.state,
        "env": learner.env.get_state(),
    }


def dumps(learner: Learner) -> str:
    """The checkpoint of ``learner`` as text."""
    payload = _to_payload(learner)
    doc = {"format": FORMAT, "version": VERSION,
           "sha256": hashlib.sha256(_canonical(payload)).hexdigest(), "payload": payload}
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def save(learner: Learner, path: str | os.PathLike[str]) -> None:
    """Write ``learner`` to ``path`` atomically (temporary file, then rename).

    Raises:
        CheckpointError: If the file cannot be written (missing folder, no permission, ...).
    """
    target = Path(path)
    text = dumps(learner)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent or ".",
                                         prefix=f".{target.name}.", suffix=".tmp",
                                         delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        # tempfile creates the file readable by its owner only; give it the permissions any
        # other new file would get.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp_name, 0o666 & ~umask)
        os.replace(tmp_name, target)
    except OSError as exc:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise CheckpointError(f"cannot write checkpoint {str(target)!r}: {exc.strerror or exc}") from None


def _float(text: Any) -> float:
    if not isinstance(text, str):
        raise TypeError(f"expected a float.hex string, got {text!r}")
    return float.fromhex(text)


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected an integer, got {value!r}")
    return value


def loads(text: str, source: str = "checkpoint") -> Learner:
    """Rebuild a ``Learner`` from checkpoint text, checking everything on the way.

    Raises:
        CheckpointError: With a short message saying what is wrong.
    """
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointError(f"{source} is damaged (not valid JSON, maybe truncated): {exc.msg}")
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise CheckpointError(f"{source} is not a shoplearn checkpoint")
    version = doc.get("version")
    if version != VERSION:
        raise CheckpointError(f"{source} has format version {version!r}; "
                              f"this program reads version {VERSION} only")
    payload = doc.get("payload")
    if not isinstance(payload, dict) or doc.get("sha256") != hashlib.sha256(
            _canonical(payload)).hexdigest():
        raise CheckpointError(f"{source} is damaged (checksum does not match its contents)")
    try:
        return _from_payload(payload)
    except ShoplearnError as exc:
        raise CheckpointError(f"{source} is damaged: {exc}") from None
    except (KeyError, TypeError, ValueError, OverflowError, AssertionError) as exc:
        raise CheckpointError(f"{source} is damaged: {type(exc).__name__}: {exc}") from None


def _from_payload(p: dict[str, Any]) -> Learner:
    st = p["settings"]
    settings = Settings(fee=check_fee(st["fee"]), seed=check_seed(st["seed"]),
                        alpha=check_alpha(_float(st["alpha"])),
                        half_life=check_half_life(_float(st["half_life"])),
                        epsilon=check_epsilon(_float(st["epsilon"])))
    params = settings.params()
    mask = legal_mask(params)

    q = np.array([[_float(x) for x in row] for row in p["q"]], dtype=float)
    if q.shape != mask.shape:
        raise ValueError(f"q has shape {q.shape}, expected {mask.shape}")
    if not np.isfinite(q[mask]).all() or not (q[~mask] == -np.inf).all():
        raise ValueError("q must be finite on legal orders and -inf on the others")

    visits = np.array([[_int(x) for x in row] for row in p["visits"]], dtype=float)
    if visits.shape != mask.shape or (visits < 0).any() or visits[~mask].any():
        raise ValueError("visits must be non-negative counts on legal orders only")
    days = _int(p["days_trained"])
    if days < 1 or visits.sum() != days:
        raise ValueError(f"days_trained = {days} does not match the visit counts")

    rng_state = p["agent_rng"]
    if not isinstance(rng_state, dict) or rng_state.get("bit_generator") != "PCG64":
        raise ValueError("agent_rng is not a PCG64 generator state")
    rng = np.random.default_rng(0)
    rng.bit_generator.state = rng_state

    env = InventoryEnv(params)
    env.set_state(p["env"])
    if env.get_state()["stock"] is None:
        raise ValueError("the saved shop was never reset")
    return Learner(settings, q, visits, rng, env, days)


def load(path: str | os.PathLike[str]) -> Learner:
    """Read a checkpoint file.

    Raises:
        CheckpointError: If the file is missing, unreadable, damaged or of another version.
    """
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint {str(path)!r} not found") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {str(path)!r}: {exc.strerror or exc}") from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise CheckpointError(f"checkpoint {str(path)!r} is damaged (not UTF-8 text)") from None
    return loads(text, source=f"checkpoint {str(path)!r}")
