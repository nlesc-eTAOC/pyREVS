"""Tests for the pyrevs.utils.jsonlutils functions."""

import json
from datetime import datetime
from datetime import timezone
from pathlib import Path
import numpy as np
import pytest
from pyrevs.utils.jsonlutils import JSONLUtilsError
from pyrevs.utils.jsonlutils import append_snapshots
from pyrevs.utils.jsonlutils import decode_value
from pyrevs.utils.jsonlutils import encode_value
from pyrevs.utils.jsonlutils import last_snapshot
from pyrevs.utils.jsonlutils import read_trajectory
from pyrevs.utils.jsonlutils import write_trajectory


def _round_trip(val):
    return decode_value(json.loads(json.dumps(encode_value(val))))


@pytest.mark.parametrize(
    "val",
    [
        None,
        True,
        3,
        0.1 + 0.2,
        1e-300,
        "/path/to/state.nc",
        [1.0, "a", None],
        {"a": 1, "b": [2.0, 3.0]},
    ],
)
def test_round_trip_native(val):
    """JSON-native values round-trip unchanged."""
    assert _round_trip(val) == val


@pytest.mark.parametrize(
    "arr",
    [
        np.array([0.1, -1.0 / 3.0, 1e-17]),
        np.array([[1, 2], [3, 4]], dtype=np.int64),
        np.array([True, False]),
        np.array([1.0 + 2.0j, -0.5j]),
        np.array([1.5, 2.5], dtype=np.float32),
    ],
)
def test_round_trip_ndarray(arr):
    """Numpy arrays round-trip exactly, keeping their dtype and shape."""
    restored = _round_trip(arr)
    assert isinstance(restored, np.ndarray)
    assert restored.dtype == arr.dtype
    assert restored.shape == arr.shape
    assert np.array_equal(restored, arr)


@pytest.mark.parametrize("val", [np.float64(0.1), np.int32(7), np.bool_(True)])
def test_round_trip_numpy_scalar(val):
    """Numpy scalars round-trip with their numpy type."""
    restored = _round_trip(val)
    assert type(restored) is type(val)
    assert restored == val


def test_round_trip_tagged_types():
    """Complex, tuple and datetime values round-trip."""
    assert _round_trip(1.0 - 2.0j) == 1.0 - 2.0j
    assert _round_trip((1, (2.0, "b"))) == (1, (2.0, "b"))
    now = datetime.now(tz=timezone.utc)
    assert _round_trip(now) == now


def test_round_trip_nan_inf():
    """Non-finite floats round-trip."""
    restored = _round_trip(np.array([np.nan, np.inf, -np.inf]))
    assert np.isnan(restored[0])
    assert restored[1] == np.inf
    assert restored[2] == -np.inf


def test_encode_unsupported():
    """Unsupported values are rejected."""
    with pytest.raises(JSONLUtilsError):
        encode_value(object())
    with pytest.raises(JSONLUtilsError):
        encode_value({1: "non-string key"})


def _snaps(n, first=0):
    return [(0.1 * k, 0.01 * k, np.array([k, -k], dtype=float), None if k % 2 else f"state_{k}") for k in range(first, n)]


def _assert_snaps_equal(read, expected):
    assert len(read) == len(expected)
    for (t, s, noise, state), (te, se, noisee, statee) in zip(read, expected, strict=True):
        assert t == te
        assert s == se
        assert np.array_equal(noise, noisee)
        assert state == statee


def test_write_and_read(tmp_path: Path):
    """A written trajectory reads back identically, with one line per snapshot."""
    path = tmp_path / "traj.jsonl"
    write_trajectory(path, "traj000001_0000", {"step_size": 0.01}, _snaps(5))
    header, snaps = read_trajectory(path)
    assert header["id"] == "traj000001_0000"
    assert header["params"] == {"step_size": 0.01}
    _assert_snaps_equal(snaps, _snaps(5))
    assert len(path.read_text().splitlines()) == 6
    assert not (tmp_path / "traj.jsonl.tmp").exists()


def test_append(tmp_path: Path):
    """Appending adds snapshots without rewriting the file."""
    path = tmp_path / "traj.jsonl"
    write_trajectory(path, "traj000001_0000", {}, _snaps(3))
    before = path.read_text()
    append_snapshots(path, 3, _snaps(5, first=3))
    append_snapshots(path, 5, [])
    assert path.read_text().startswith(before)
    _, snaps = read_trajectory(path)
    _assert_snaps_equal(snaps, _snaps(5))
    assert last_snapshot(path) == (4, 0.4, 0.04)


def test_last_index_header_only(tmp_path: Path):
    """A trajectory without snapshot has no last index."""
    path = tmp_path / "traj.jsonl"
    write_trajectory(path, "traj000001_0000", {}, [])
    assert last_snapshot(path) is None
    assert read_trajectory(path)[1] == []


def test_last_index_long_lines(tmp_path: Path):
    """The last index is found when lines are longer than the read chunk."""
    path = tmp_path / "traj.jsonl"
    big = [(0.1 * k, 0.0, np.arange(2000, dtype=float), None) for k in range(4)]
    write_trajectory(path, "traj000001_0000", {}, big)
    assert last_snapshot(path)[0] == 3


def test_incomplete_last_line(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """A last line cut by a crash is ignored when reading, and removed before appending."""
    path = tmp_path / "traj.jsonl"
    write_trajectory(path, "traj000001_0000", {}, _snaps(4))
    with path.open("a") as f:
        f.write('{"k": 4, "time": 0.4, "sco')

    _, snaps = read_trajectory(path)
    _assert_snaps_equal(snaps, _snaps(4))
    assert "incomplete last line" in caplog.text

    assert last_snapshot(path) == (3, 0.30000000000000004, 0.03)
    assert path.read_text().endswith("\n")
    append_snapshots(path, 4, _snaps(6, first=4))
    _, snaps = read_trajectory(path)
    _assert_snaps_equal(snaps, _snaps(6))


def test_read_invalid_files(tmp_path: Path):
    """Files that are not valid trajectories are rejected."""
    path = tmp_path / "traj.jsonl"

    path.write_text("")
    with pytest.raises(JSONLUtilsError, match="empty"):
        read_trajectory(path)

    path.write_text('{"format": "something-else"}\n')
    with pytest.raises(JSONLUtilsError, match="not a pyREVS trajectory"):
        read_trajectory(path)

    path.write_text('{"format": "pyrevs-trajectory", "version": 99}\n')
    with pytest.raises(JSONLUtilsError, match="newer than supported"):
        read_trajectory(path)

    write_trajectory(path, "traj000001_0000", {}, _snaps(3))
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    with pytest.raises(JSONLUtilsError, match="expected 0"):
        read_trajectory(path)

    path.write_text("\n".join([lines[0], "not json", lines[2]]) + "\n")
    with pytest.raises(JSONLUtilsError, match="Invalid snapshot at line 2"):
        read_trajectory(path)
