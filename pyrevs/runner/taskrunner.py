from __future__ import annotations
import asyncio
import concurrent.futures
import logging
import ntpath
import shutil
import traceback
from abc import ABCMeta
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
import dask
from dask.distributed import Client
from dask.distributed import Nanny
from dask.distributed import WorkerPlugin
from dask_jobqueue import SLURMCluster
from typing_extensions import Self
from pyrevs.utils import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable
    from dask.distributed import Worker
    from .config import RunnerConfig

_logger = logging.getLogger(__name__)


class WorkerLoggerPlugin(WorkerPlugin):
    """A plugin to configure logging on each worker."""

    def __init__(self, loglevel: str, logfile: str | None) -> None:
        """Init function pass in the params dict."""
        self._loglevel = loglevel
        self._logfile = logfile

    def setup(self, worker: Worker) -> None:
        """Configure logging on the worker.

        Args:
            worker: the dask worker
        """
        # Configure logging on each worker
        _ = worker
        setup_logger(self._loglevel, self._logfile)


class RunnerError(Exception):
    """Exception class for the runner."""


def run_task(worker_fn: Callable, *args: Any) -> Any:
    """Run a worker function, converting its errors to a RunnerError.

    Task results and exceptions are pickled back to the main process.
    Some exceptions cannot be rebuilt there (e.g. a custom exception whose
    __init__ takes several arguments), which breaks the whole process pool
    and loses the original error. The error type, message and traceback are
    therefore passed back as a plain-text RunnerError, which always pickles.

    Args:
        worker_fn: the worker function
        *args: the arguments passed to the worker function

    Returns:
        The return value of the worker function

    Raises:
        RunnerError if the worker function raised an exception
    """
    try:
        return worker_fn(*args)
    except Exception as exc:  # noqa: BLE001 - any worker error must come back as a RunnerError
        tb_str = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        err_msg = f"{type(exc).__name__}: {exc}\n\nWorker traceback:\n{tb_str}"
    # Raised outside the except block so that the RunnerError holds no
    # reference to the original exception, which might not unpickle.
    raise RunnerError(err_msg)


class BaseRunner(metaclass=ABCMeta):
    """An ABC for the task runners."""

    @abstractmethod
    def __init__(
        self,
        runner_cfg: RunnerConfig,
        worker_fn: Callable,
        n_workers: int = 1,
        loglevel: str = "INFO",
        logfile: str | None = None,
    ):
        """A dummy init method."""

    @abstractmethod
    def __enter__(self) -> BaseRunner:
        """To enable use of with."""

    @abstractmethod
    def __exit__(self, *args: object) -> None:
        """Executed leaving with scope."""

    @abstractmethod
    def make_promise(self, task: list[Any]) -> None:
        """Log a new task to the list of task to tackle."""

    @abstractmethod
    def execute_promises(self) -> Any:
        """Execute the list of promises."""

    @abstractmethod
    def n_workers(self) -> int:
        """Return the number of workers in the runner."""


class AsIORunner(BaseRunner):
    """A task runner class based on a local process pool.

    Selected with `[runner].type = "asyncio"`. The class and type names
    are kept for backward compatibility: the runner no longer uses asyncio.

    Tasks are collected by make_promise and executed concurrently
    in a ProcessPoolExecutor by execute_promises. The pool lives for
    the duration of the with-block, so worker processes (and any
    per-process caches) are reused across successive executions.

    Attributes:
        _n_workers: the number of workers in the runner
        _worker: the worker function
        _tasks: the list of pending tasks
        _executor: the process pool the tasks run in
    """

    def __init__(
        self,
        runner_cfg: RunnerConfig,
        worker_fn: Callable,
        n_workers: int = 1,
        loglevel: str = "INFO",
        logfile: str | None = None,
    ):
        """Init the process pool task runner.

        Args:
            runner_cfg: a RunnerConfig dataclass
            worker_fn: a synchronous worker function
            n_workers: number of workers
            loglevel: optional logging level
            logfile: optional logging file
        """
        _ = runner_cfg
        self._loglevel = loglevel
        self._logfile = logfile
        self._n_workers: int = n_workers
        self._worker = worker_fn
        self._tasks: list[list[Any]] = []
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None

    def __enter__(self) -> Self:
        """Start the process pool."""
        self._executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=self._n_workers, initializer=setup_logger, initargs=(self._loglevel, self._logfile)
        )
        return self

    def __exit__(self, *args: object) -> None:
        """Shut down the process pool, dropping tasks that have not started."""
        if self._executor:
            self._executor.shutdown(cancel_futures=True)
            self._executor = None

    def make_promise(self, task: list[Any]) -> None:
        """Append a task to the list of pending tasks."""
        self._tasks.append(task)

    def execute_promises(self) -> list[Any]:
        """Execute all pending tasks in the process pool.

        At most n_workers tasks run at a time. Stops as soon as one task
        fails: remaining tasks are not submitted and its RunnerError is re-raised,
        to be logged by the caller with its context.

        Returns:
            A list with the return value of each task, in submission order.
        """
        if not self._executor:
            err_msg = "AsIORunner has not been initialized."
            _logger.error(err_msg)
            raise RuntimeError(err_msg)

        tasks = list(self._tasks)
        self._tasks.clear()
        results: list[Any] = [None] * len(tasks)

        # Keep at most n_workers tasks in the pool at any time: the executor
        # pre-dispatches submitted tasks to its processes, and those can no
        # longer be cancelled if another task fails.
        in_flight: dict[concurrent.futures.Future[Any], int] = {}
        next_idx = 0
        while in_flight or next_idx < len(tasks):
            while next_idx < len(tasks) and len(in_flight) < self._n_workers:
                in_flight[self._executor.submit(run_task, self._worker, *tasks[next_idx])] = next_idx
                next_idx += 1

            done, _ = concurrent.futures.wait(in_flight, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                # Re-raises the task's error, logged by the caller with its context
                results[in_flight.pop(f)] = f.result()

        return results

    def n_workers(self) -> int:
        """Return the number of workers in the runner."""
        return self._n_workers


# An async function to build and start a worker alongside
# the scheduler when running with SLURMCluster
async def _start_local_worker(scheduler_address: str, nthreads: int = 1, nranks: int = 1) -> Nanny:
    """Start a worker on the same node as the scheduler.

    Args:
        scheduler_address: the address of the scheduler
        nthreads: number of threads
        nranks: number of ranks
    """
    worker = Nanny(
        scheduler_address,
        nthreads=nthreads,
        resources={"mpi_ranks": nranks},
    )
    await worker.start()
    return worker


class DaskRunner(BaseRunner):
    """A task runner class based on Dask.

    An runner that relies on dask to schedule
    a tasks concurrently in workers.
    """

    def __init__(
        self,
        runner_cfg: RunnerConfig,
        worker_fn: Callable,
        n_workers: int = 1,
        loglevel: str = "INFO",
        logfile: str | None = None,
    ):
        """Start the Dask cluster and client.

        Args:
            runner_cfg: a RunnerConfig dataclass
            worker_fn: a synchronous worker function
            n_workers: number of workers
            loglevel: optional logging level
            logfile: optional logging file
        """
        dask_cfg = runner_cfg.dask_config
        self._n_workers: int = n_workers
        self._worker = worker_fn
        self._tlist: list[Any] = []

        # Never re-run a task on another worker when Dask believes its worker
        # was lost: the original might still be running, and a trajectory must
        # not be advanced twice. A lost worker fails the run instead.
        dask.config.set({"distributed.scheduler.allowed-failures": 0})

        backend = dask_cfg.backend
        if backend == "local":
            self.client = Client(threads_per_worker=1, n_workers=self._n_workers)
            self.cluster = None

        elif backend == "slurm":
            self.slurm_config_file = dask_cfg.slurm_config_file
            if self.slurm_config_file:
                if not Path(self.slurm_config_file).exists():
                    err_msg = f"Specified slurm_config_file do not exists: {self.slurm_config_file}"
                    _logger.error(err_msg)
                    raise FileNotFoundError(err_msg)

                config_file = ntpath.basename(self.slurm_config_file)
                shutil.move(
                    self.slurm_config_file,
                    f"~/.config/dask/{config_file}",
                )
                self.cluster = SLURMCluster()
            else:
                ntasks_per_node = dask_cfg.ntasks_per_node if dask_cfg.ntasks_per_node > 0 else dask_cfg.ntasks_per_job
                self.cluster = SLURMCluster(
                    queue=dask_cfg.queue,
                    cores=dask_cfg.ncores_per_worker,
                    memory="144GB",
                    walltime=dask_cfg.worker_walltime,
                    processes=1,
                    interface="ib0",
                    job_script_prologue=dask_cfg.job_prologue,
                    job_extra_directives=[
                        f"--ntasks={dask_cfg.ntasks_per_job}",
                        f"--tasks-per-node={ntasks_per_node}",
                        "--exclusive",
                    ],
                    job_directives_skip=["--cpus-per-task=", "--mem"],
                )
            self.client = Client(self.cluster)

            # Start a local worker alongside the
            # scheduler slurm job and scale the cluster
            # accordingly
            if dask_cfg.one_worker_with_scheduler:
                cluster_nworkers = max(0, self._n_workers - 1)
                self.cluster.scale(jobs=cluster_nworkers)

                if self.client.loop is None:
                    err_msg = "Dask client loop is None."
                    _logger.error(err_msg)
                    raise RuntimeError(err_msg)

                asyncio_loop = self.client.loop.asyncio_loop  # type: ignore[attr-defined]

                # Submit the async routine to the client's background event loop and wait for it
                future = asyncio.run_coroutine_threadsafe(
                    _start_local_worker(self.cluster.scheduler_address, nthreads=1, nranks=dask_cfg.ntasks_per_job),
                    asyncio_loop,
                )

                # This blocks the main thread for a moment until the local worker is fully up
                self.local_worker = future.result(timeout=30)
            else:
                self.cluster.scale(jobs=self._n_workers)

        else:
            err_msg = f"Unknown [dask] backend: {backend}"
            _logger.error(err_msg)
            raise RunnerError(err_msg)

        # Setup the worker logging
        self.client.register_plugin(WorkerLoggerPlugin(loglevel, logfile))

    def __enter__(self) -> Self:
        """To enable use of with."""
        return self

    def __exit__(self, *args: object) -> None:
        """Executed leaving with scope."""
        if hasattr(self, "local_worker") and self.local_worker:
            if self.client.loop is None:
                err_msg = "Dask client loop is None."
                _logger.error(err_msg)
                raise RuntimeError(err_msg)

            asyncio_loop = self.client.loop.asyncio_loop  # type: ignore[attr-defined]
            try:
                future = asyncio.run_coroutine_threadsafe(self.local_worker.close(), asyncio_loop)
                future.result(timeout=5)
            except Exception as e:
                err_msg = f"Error while closing local worker: {e}"
                _logger.exception(err_msg)
        if self.cluster:
            self.cluster.close()
        self.client.close()

    def make_promise(self, task: list[Any]) -> None:
        """Append a task to the internal task list."""
        self._tlist.append(dask.delayed(run_task)(self._worker, *task))

    def just_delay(self, obj: Any) -> Any:
        """Delay an object."""
        return dask.delayed(obj)

    def execute_promises(self) -> Any:
        """Execute the list of promises.

        Returns:
            A list with the return argument of each promised task.

        Raises:
            RunnerError if a task fails, logged by the caller with its context
        """
        res = list(dask.compute(*self._tlist))
        self._tlist.clear()
        return res

    def n_workers(self) -> int:
        """Return the number of workers in the runner."""
        return self._n_workers


def make_runner(
    runner_cfg: RunnerConfig,
    worker_fn: Callable,
    loglevel: str = "INFO",
    logfile: str | None = None,
    max_workers: int = -1,
) -> BaseRunner:
    """Factory that instantiates a configured runner.

    Args:
        runner_cfg: a config mapping for the runner
        worker_fn: a worker function
        loglevel: logging level
        logfile: logging file
        max_workers: maximum number of workers
    """
    runner_type = runner_cfg.type.lower()

    runner_map: dict[str, type[BaseRunner]] = {
        "asyncio": AsIORunner,
        "dask": DaskRunner,
    }

    n_workers = min(runner_cfg.nworkers, max_workers) if max_workers > 0 else runner_cfg.nworkers

    if runner_type not in runner_map:
        err_msg = f"Unknown runner type: {runner_type}"
        _logger.error(err_msg)
        raise ValueError(err_msg)

    runner_cls = runner_map[runner_type]

    return runner_cls(
        runner_cfg=runner_cfg,
        worker_fn=worker_fn,
        n_workers=n_workers,
        loglevel=loglevel,
        logfile=logfile,
    )
