"""A set of utilities for JSON Lines serialization of trajectories.

A trajectory checkfile in the JSON Lines format holds one JSON object per line:
the first line is a header describing the trajectory, and each following line
is a snapshot, in time order:

    {"format": "pyrevs-trajectory", "version": 1, "id": "traj000001_0000", "params": {...}}
    {"k": 0, "time": 0.0, "score": 0.0, "noise": ..., "state": ...}
    {"k": 1, "time": 0.01, "score": 0.0012, "noise": ..., "state": null}

New snapshots are appended at the end of the file without rewriting it. If the
process writing the file stops abruptly, at most the last line is incomplete:
it is dropped when the file is read or appended to.

Values that JSON does not handle natively (numpy arrays and scalars, complex,
tuple, datetime) are stored as a small tagged object, e.g.
{"__ndarray__": [1.0, 2.0], "dtype": "float64"}.
"""

from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from typing import TYPE_CHECKING
from typing import Any
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from pathlib import Path

_logger = logging.getLogger(__name__)

FORMAT_NAME = "pyrevs-trajectory"
FORMAT_VERSION = 1

# A snapshot as stored: (time, score, noise, state)
SnapshotData = tuple[float, float, Any, Any]


class JSONLUtilsError(Exception):
    """Exception class for the jsonlutils."""


def _encode_ndarray(val: np.ndarray) -> dict[str, Any]:
    """Encode a numpy array."""
    if np.iscomplexobj(val):
        return {"__ndarray__": val.real.tolist(), "imag": val.imag.tolist(), "dtype": str(val.dtype)}
    return {"__ndarray__": val.tolist(), "dtype": str(val.dtype)}


def _encode_dict(val: dict[Any, Any]) -> dict[str, Any]:
    """Encode a dictionary with string keys."""
    if not all(isinstance(k, str) for k in val):
        err_msg = "Only dictionaries with string keys can be stored in a JSON Lines trajectory"
        _logger.error(err_msg)
        raise JSONLUtilsError(err_msg)
    return {k: encode_value(v) for k, v in val.items()}


# Encoders of the types JSON does not handle natively, checked in order.
# Numpy scalars come first: np.float64 is also a Python float.
_ENCODERS: tuple[tuple[type, Callable[[Any], Any]], ...] = (
    (np.ndarray, _encode_ndarray),
    (np.generic, lambda v: {"__npscalar__": encode_value(v.item()), "dtype": str(v.dtype)}),
    (complex, lambda v: {"__complex__": [v.real, v.imag]}),
    (tuple, lambda v: {"__tuple__": [encode_value(x) for x in v]}),
    (list, lambda v: [encode_value(x) for x in v]),
    (datetime, lambda v: {"__datetime__": v.isoformat()}),
    (dict, _encode_dict),
)


def encode_value(val: Any) -> Any:
    """Return a JSON-serializable representation of a value.

    Args:
        val: a value

    Returns:
        the value itself if JSON handles it natively, a tagged object otherwise

    Raises:
        JSONLUtilsError if the value type is not supported
    """
    for typ, encoder in _ENCODERS:
        if isinstance(val, typ):
            return encoder(val)
    if val is None or isinstance(val, (bool, int, float, str)):
        return val

    err_msg = f"Type {type(val).__name__} cannot be stored in a JSON Lines trajectory"
    _logger.error(err_msg)
    raise JSONLUtilsError(err_msg)


def _decode_ndarray(obj: dict[str, Any]) -> np.ndarray:
    """Decode a numpy array."""
    arr = np.array(obj["__ndarray__"], dtype=obj["dtype"])
    if "imag" in obj:
        arr = arr + 1j * np.array(obj["imag"])
    return arr


# Decoders of the tagged objects, keyed by tag
_DECODERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "__ndarray__": _decode_ndarray,
    "__npscalar__": lambda o: np.dtype(o["dtype"]).type(decode_value(o["__npscalar__"])),
    "__complex__": lambda o: complex(*o["__complex__"]),
    "__tuple__": lambda o: tuple(decode_value(v) for v in o["__tuple__"]),
    "__datetime__": lambda o: datetime.fromisoformat(o["__datetime__"]),
}


def decode_value(obj: Any) -> Any:
    """Return the value represented by a decoded JSON object.

    Args:
        obj: an object produced by encode_value, after a JSON round trip

    Returns:
        the original value
    """
    if isinstance(obj, list):
        return [decode_value(v) for v in obj]
    if not isinstance(obj, dict):
        return obj
    for tag, decoder in _DECODERS.items():
        if tag in obj:
            return decoder(obj)
    return {k: decode_value(v) for k, v in obj.items()}


def _snapshot_line(k: int, snap: SnapshotData) -> str:
    """Return the JSON line of a snapshot, with its trailing newline."""
    time, score, noise, state = snap
    entry = {
        "k": k,
        "time": float(time),
        "score": float(score),
        "noise": encode_value(noise),
        "state": encode_value(state),
    }
    return json.dumps(entry) + "\n"


def write_trajectory(path: Path, traj_id: str, params: dict[str, Any], snaps: Iterable[SnapshotData]) -> None:
    """Write a complete JSON Lines trajectory file.

    The file is written to a temporary file, then moved in place, such that
    an existing file is never left half-written.

    Args:
        path: the trajectory file path
        traj_id: the trajectory id string
        params: the trajectory parameters
        snaps: the snapshots, in time order
    """
    header = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "id": traj_id, "params": encode_value(params)}
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w") as f:
        f.write(json.dumps(header) + "\n")
        for k, snap in enumerate(snaps):
            f.write(_snapshot_line(k, snap))
    tmp_path.replace(path)


def append_snapshots(path: Path, first_k: int, snaps: Iterable[SnapshotData]) -> None:
    """Append snapshots at the end of an existing JSON Lines trajectory file.

    Args:
        path: the trajectory file path
        first_k: the index of the first appended snapshot
        snaps: the snapshots to append, in time order
    """
    lines = "".join(_snapshot_line(first_k + i, snap) for i, snap in enumerate(snaps))
    if not lines:
        return
    with path.open("a") as f:
        f.write(lines)
        f.flush()


def _parse_snapshot_line(line: str) -> dict[str, Any] | None:
    """Parse a snapshot line, returning None if it is not a complete snapshot."""
    try:
        entry = json.loads(line)
    except json.JSONDecodeError:
        return None
    if not isinstance(entry, dict) or "k" not in entry:
        return None
    return entry


def last_snapshot(path: Path) -> tuple[int, float, float] | None:
    """Return the index, time and score of the last complete snapshot of a trajectory file.

    An incomplete last line, left by a process stopped while writing,
    is removed from the file.

    Args:
        path: the trajectory file path

    Returns:
        the (index, time, score) of the last snapshot, None if the file only holds the header
    """
    with path.open("rb+") as f:
        size = f.seek(0, os.SEEK_END)
        chunk_size = 4096
        tail = b""
        pos = size
        # Read backward until the last two newlines (or the start of the file) are found
        while pos > 0 and tail.count(b"\n") < 3:  # noqa: PLR2004
            step = min(chunk_size, pos)
            pos -= step
            f.seek(pos)
            tail = f.read(step) + tail
            chunk_size *= 2

        # Drop an incomplete last line
        if not tail.endswith(b"\n"):
            cut = tail.rfind(b"\n") + 1
            f.truncate(pos + cut)
            tail = tail[:cut]
            wrn_msg = f"Dropped an incomplete last line from trajectory file {path}"
            _logger.warning(wrn_msg)

    lines = tail.decode().splitlines()
    entry = _parse_snapshot_line(lines[-1]) if lines else None
    if entry is None:
        return None
    return int(entry["k"]), float(entry["time"]), float(entry["score"])


def read_trajectory(path: Path) -> tuple[dict[str, Any], list[SnapshotData]]:
    """Read a JSON Lines trajectory file.

    An incomplete last line, left by a process stopped while writing,
    is ignored.

    Args:
        path: the trajectory file path

    Returns:
        a tuple with the header and the list of snapshots (time, score, noise, state)

    Raises:
        JSONLUtilsError if the file is not a valid trajectory file
    """
    with path.open("r") as f:
        lines = f.read().splitlines()

    if not lines:
        err_msg = f"Trajectory file {path} is empty"
        _logger.error(err_msg)
        raise JSONLUtilsError(err_msg)

    header = json.loads(lines[0])
    if header.get("format") != FORMAT_NAME:
        err_msg = f"File {path} is not a pyREVS trajectory file"
        _logger.error(err_msg)
        raise JSONLUtilsError(err_msg)
    if header.get("version", 0) > FORMAT_VERSION:
        err_msg = f"Trajectory file {path} has format version {header['version']}, newer than supported"
        _logger.error(err_msg)
        raise JSONLUtilsError(err_msg)
    header["params"] = decode_value(header.get("params", {}))

    snaps: list[SnapshotData] = []
    for n, line in enumerate(lines[1:]):
        entry = _parse_snapshot_line(line)
        if entry is None:
            if n == len(lines) - 2:
                wrn_msg = f"Ignoring an incomplete last line in trajectory file {path}"
                _logger.warning(wrn_msg)
                break
            err_msg = f"Invalid snapshot at line {n + 2} of trajectory file {path}"
            _logger.error(err_msg)
            raise JSONLUtilsError(err_msg)
        if entry["k"] != n:
            err_msg = f"Snapshot index {entry['k']} at line {n + 2} of trajectory file {path}, expected {n}"
            _logger.error(err_msg)
            raise JSONLUtilsError(err_msg)
        snaps.append((entry["time"], entry["score"], decode_value(entry["noise"]), decode_value(entry["state"])))

    return header, snaps
