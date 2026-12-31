"""Tests for the database run lock and the recovery of an interrupted run."""

import errno
import subprocess
import sys
from pathlib import Path
import pytest
import toml
from pyrevs.core import CoreDB
from pyrevs.database import Database
from pyrevs.sampler import build_sampler
from pyrevs.utils import runlock
from pyrevs.utils.runlock import RUN_LOCK_FILE
from pyrevs.utils.runlock import RunLock
from pyrevs.utils.utils import is_windows_os
from tests.models import SimpleFModel

_HOLD_LOCK_SCRIPT = """
import sys
from pathlib import Path
from pyrevs.utils.runlock import RunLock
lock = RunLock(Path(sys.argv[1]))
lock.acquire()
print("locked", flush=True)
sys.stdin.read()
"""


def _ams_input(db_path: str) -> dict:
    return {
        "sampler": {"strategy": "ams"},
        "runtime": {"loglevel": "WARNING"},
        "ams": {
            "target_score": 1.15,
            "ntrajectories": 6,
            "nsplititer": 20,
            "variant": "tams",
            "end_time": 0.02,
            "init_ensemble_only": True,
        },
        "runner": {"type": "asyncio", "nworkers": 2},
        "database": {"path": db_path},
        "trajectory": {"step_size": 0.001},
    }


@pytest.fixture
def ams_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An on-disk AMS database holding a terminated initial ensemble."""
    monkeypatch.chdir(tmp_path)
    with Path("input.toml").open("w") as f:
        toml.dump(_ams_input("recoveryTest.tdb"), f)
    sampler = build_sampler(fmodel_t=SimpleFModel, a_args=[])
    sampler.run()
    del sampler
    return tmp_path / "recoveryTest.tdb"


def test_run_lock_held_by_another_process(tmp_path: Path):
    """A lock held by another process is refused, and freed when that process is killed."""
    holder = subprocess.Popen(  # noqa: S603
        [sys.executable, "-c", _HOLD_LOCK_SCRIPT, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(RuntimeError, match="already in use by another pyREVS run") as exc_info:
            RunLock(tmp_path).acquire()
        if not is_windows_os():
            # The holder record is reported (on Windows, the locked file cannot be read)
            assert f"pid={holder.pid}" in str(exc_info.value)

            # Tampered lock file content never makes it into the logs
            (tmp_path / RUN_LOCK_FILE).write_text("x\n[ERROR] forged log line\n")
            with pytest.raises(RuntimeError, match="already in use by another pyREVS run") as exc_info:
                RunLock(tmp_path).acquire()
            assert "forged" not in str(exc_info.value)
    finally:
        # No clean up in the holder: the OS must release the lock
        holder.kill()
        holder.wait()

    lock = RunLock(tmp_path)
    lock.acquire()
    assert lock.is_held()
    lock.release()
    assert not lock.is_held()


def test_run_lock_reacquire_and_gc(tmp_path: Path):
    """Acquiring twice is a no-op, and an unreachable holder does not block."""
    lock = RunLock(tmp_path)
    lock.acquire()
    lock.acquire()
    assert lock.is_held()

    # An unreachable holder, kept alive by a reference cycle
    cycle: list = [lock]
    cycle.append(cycle)
    del lock, cycle
    other = RunLock(tmp_path)
    other.acquire()
    assert other.is_held()
    other.release()


def test_run_lock_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture):
    """Without file locking support, the run proceeds unguarded with a warning."""

    def no_locking(_f: object) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(runlock, "_try_lock", no_locking)
    lock = RunLock(tmp_path)
    lock.acquire()
    assert not lock.is_held()
    assert "File locking is not supported" in caplog.text


def test_concurrent_writable_load_refused(ams_db: Path):
    """A second writable access is refused, read-only access is not."""
    tdb = Database.load(ams_db, read_only=False)
    with pytest.raises(RuntimeError, match="already in use"):
        Database.load(ams_db, read_only=False)
    ro_tdb = Database.load(ams_db)
    assert ro_tdb.n_traj() == 6
    del ro_tdb

    # build_sampler is refused before touching the stored input parameters
    input_file = ams_db / "input_params.toml"
    stored_inputs = input_file.read_text()
    params = _ams_input("recoveryTest.tdb")
    params["ams"]["nsplititer"] = 40
    with Path("input.toml").open("w") as f:
        toml.dump(params, f)
    with pytest.raises(RuntimeError, match="already in use"):
        build_sampler(fmodel_t=SimpleFModel, a_args=[])
    assert input_file.read_text() == stored_inputs

    # Moving the database aside for a restart is refused as well
    params["database"]["restart"] = True
    with Path("input.toml").open("w") as f:
        toml.dump(params, f)
    with pytest.raises(RuntimeError, match="already in use"):
        build_sampler(fmodel_t=SimpleFModel, a_args=[])
    assert ams_db.exists()

    tdb.release_run_lock()
    tdb2 = Database.load(ams_db, read_only=False)
    del tdb2


def test_recover_interrupted_trajectories(ams_db: Path, caplog: pytest.LogCaptureFixture):
    """Trajectories left locked by a killed worker are repaired and released."""
    pool = CoreDB(str(ams_db / "trajPool.db"))
    original = {i: pool.fetch_trajectory(i) for i in range(3)}
    assert all(pool.get_trajectory_status(i) == "completed" for i in range(3))

    # Trajectory 0: killed mid-advance, its checkfile is ahead of its SQL metadata
    checkpath, metadata = original[0]
    stale = dict(metadata)
    stale.update(
        {
            "length": metadata["length"] - 5,
            "t_cur": 0.0,
            "score_max": -1.0,
            "nstep_compute": metadata["nstep_compute"] - 5,
            "terminated": False,
        }
    )
    assert pool.lock_trajectory(0, allow_completed_lock=True)
    pool.update_trajectory(0, checkpath, stale)

    # Trajectory 1: killed before advancing, metadata consistent with its checkfile
    assert pool.lock_trajectory(1, allow_completed_lock=True)
    del pool

    tdb = Database.load(ams_db, read_only=False)
    pool = tdb.get_pool_db()
    assert pool is not None
    assert pool.get_locked_trajectories() == []
    assert "Recovered 2 trajectories" in caplog.text
    assert "1 of which had their metadata rebuilt" in caplog.text

    # Rebuilt from the checkfile; termination is evaluated again upon the next advance
    repaired = pool.fetch_trajectory(0)[1]
    for key in ("length", "t_cur", "score_max", "nstep_compute"):
        assert repaired[key] == pytest.approx(metadata[key])
    assert not repaired["terminated"]
    assert pool.get_trajectory_status(0) == "idle"

    # Untouched, released to its terminated status
    assert pool.fetch_trajectory(1) == original[1]
    assert pool.get_trajectory_status(1) == "completed"
    assert pool.get_trajectory_status(2) == "completed"

    # The restored trajectory uses the repaired metadata
    tdb.load_data()
    assert tdb.get_traj(0).score_max() == pytest.approx(metadata["score_max"])
    del pool, tdb


def test_run_lock_released_after_run(ams_db: Path):
    """The run lock is only held for the duration of the run."""
    sampler = build_sampler(fmodel_t=SimpleFModel, a_args=[])
    sampler.run()
    # The sampler is still alive, but the database is free for another run
    tdb = Database.load(ams_db, read_only=False)
    del tdb
    del sampler
