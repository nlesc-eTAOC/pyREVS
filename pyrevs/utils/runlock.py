"""A portable guard preventing two pyREVS runs from writing to the same database."""

from __future__ import annotations
import contextlib
import datetime as dt
import errno
import gc
import logging
import os
import re
import socket
import sys
from typing import IO
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_logger = logging.getLogger(__name__)

RUN_LOCK_FILE = ".pyrevs_run.lock"

# The holder record written by RunLock. The lock file can be edited by anyone with
# write access to the database, so only a record matching this format is ever logged.
_HOLDER_RE = re.compile(r"host=[A-Za-z0-9._-]{1,253} pid=[0-9]{1,10} since=[0-9T:+.-]{1,32}")

# Errors meaning the lock is held by someone else
_HELD_ERRNOS = {errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK, getattr(errno, "EDEADLOCK", errno.EDEADLK)}


def _try_lock(f: IO[str]) -> None:
    """Take a non-blocking exclusive lock on an open file, raising OSError on failure."""
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl  # noqa: PLC0415

        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _unlock(f: IO[str]) -> None:
    """Release the lock taken by _try_lock."""
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl  # noqa: PLC0415

        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class RunLock:
    """An exclusive lock on a database, held for the duration of a run.

    The lock is an OS file lock on a file inside the database folder. The OS
    releases it when the holding process ends, however it ends (including
    SIGKILL), so a crashed run never leaves a stale lock behind. The file
    itself is kept and only records the last holder for error messages.

    If the filesystem does not support file locking, a warning is issued and
    the run proceeds unguarded.
    """

    def __init__(self, db_path: Path) -> None:
        """Initialize the lock for a database path.

        Args:
            db_path: the path to the database folder
        """
        self._db_path = db_path
        self._lock_path = db_path / RUN_LOCK_FILE
        self._file: IO[str] | None = None

    def acquire(self) -> None:
        """Acquire the lock.

        Raises:
            RuntimeError: if another process holds the lock
        """
        if self._file is not None:
            return

        f = self._lock_path.open("a+")
        try:
            try:
                _try_lock(f)
            except OSError as exc:
                if exc.errno not in _HELD_ERRNOS:
                    raise
                # The holder might be an unreachable object of this very process,
                # awaiting garbage collection (e.g. a database in a reference cycle)
                gc.collect()
                _try_lock(f)
        except OSError as exc:
            if exc.errno in _HELD_ERRNOS:
                holder = self._read_holder()
                f.close()
                err_msg = (
                    f"Database {self._db_path} is already in use by another pyREVS run{holder}. "
                    "Only one run can write to a database at a time."
                )
                _logger.error(err_msg)  # noqa: TRY400 (expected condition, no traceback wanted)
                raise RuntimeError(err_msg) from exc
            f.close()
            wrn_msg = (
                f"File locking is not supported for database {self._db_path} ({exc}): "
                "pyREVS cannot prevent another run from writing to it concurrently."
            )
            _logger.warning(wrn_msg)
            return

        self._file = f
        self._write_holder()

    def release(self) -> None:
        """Release the lock, if held."""
        if self._file is None:
            return
        # Closing the file releases the lock anyway
        with contextlib.suppress(OSError):
            _unlock(self._file)
        self._file.close()
        self._file = None

    def is_held(self) -> bool:
        """Return True if this object holds the lock."""
        return self._file is not None

    def _write_holder(self) -> None:
        """Record the lock holder, for error messages (best effort)."""
        if self._file is None:
            return
        now = dt.datetime.now(tz=dt.timezone.utc).isoformat(timespec="seconds")
        info = f"host={socket.gethostname()} pid={os.getpid()} since={now}\n"
        try:
            self._file.seek(0)
            self._file.truncate()
            self._file.write(info)
            self._file.flush()
        except OSError:
            pass

    def _read_holder(self) -> str:
        """Return the recorded lock holder (best effort).

        Anything other than a well-formed holder record is ignored, so the
        file content cannot inject arbitrary text into the logs.
        """
        try:
            with self._lock_path.open("r") as f:
                info = f.read(512).strip()
        except (OSError, UnicodeDecodeError):
            return ""
        return f" ({info})" if _HOLDER_RE.fullmatch(info) else ""

    def __del__(self) -> None:
        """Release the lock when the object is collected."""
        self.release()
