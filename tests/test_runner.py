"""Tests for the pyrevs task runners."""

import pickle
import pytest
from pyrevs.core import Config
from pyrevs.runner import RunnerConfig
from pyrevs.runner import make_runner
from pyrevs.runner.taskrunner import AsIORunner
from pyrevs.runner.taskrunner import RunnerError
from pyrevs.runner.taskrunner import run_task


class ModelError(Exception):
    """An exception that cannot be unpickled: its __init__ takes two arguments."""

    def __init__(self, step: int, reason: str) -> None:
        super().__init__(f"step {step}: {reason}")


def square(x: int) -> int:
    """A worker returning the square of its input."""
    return x * x


def fail_on_three(x: int) -> int:
    """A worker failing with a ModelError when given 3."""
    if x == 3:
        raise ModelError(x, "NaN in state")
    return x


def asyncio_runner_config(nworkers: int) -> RunnerConfig:
    """Build an asyncio runner configuration."""
    return Config({"runner": {"type": "asyncio", "nworkers": nworkers}}).load(RunnerConfig)


def test_run_task_returns_result():
    """run_task returns the worker function result."""
    assert run_task(square, 4) == 16


def test_run_task_wraps_error():
    """run_task turns a worker error into a RunnerError carrying type, message and traceback."""
    with pytest.raises(RunnerError) as excinfo:
        run_task(fail_on_three, 3)
    msg = str(excinfo.value)
    assert msg.startswith("ModelError: step 3: NaN in state")
    assert "Worker traceback:" in msg
    assert "fail_on_three" in msg
    # The original exception is not chained, so nothing unpicklable is attached
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_run_task_error_survives_pickling():
    """The RunnerError round-trips through pickle, unlike the original ModelError."""
    with pytest.raises(ModelError) as original:
        fail_on_three(3)
    with pytest.raises(TypeError):
        pickle.loads(pickle.dumps(original.value))

    with pytest.raises(RunnerError) as wrapped:
        run_task(fail_on_three, 3)
    restored = pickle.loads(pickle.dumps(wrapped.value))
    assert isinstance(restored, RunnerError)
    assert str(restored) == str(wrapped.value)


def test_asyncio_runner_results_in_submission_order():
    """Results come back in submission order, and the pool is reused across executions."""
    with make_runner(asyncio_runner_config(3), square) as runner:
        assert isinstance(runner, AsIORunner)
        assert runner.n_workers() == 3
        for rnd in range(2):
            for i in range(7):
                runner.make_promise([i + rnd])
            assert runner.execute_promises() == [(i + rnd) ** 2 for i in range(7)]


def test_asyncio_runner_max_workers():
    """make_runner caps the number of workers with max_workers."""
    runner = make_runner(asyncio_runner_config(4), square, max_workers=2)
    assert runner.n_workers() == 2


def test_asyncio_runner_raises_worker_error():
    """A failing task raises a RunnerError with the worker's original error."""
    with make_runner(asyncio_runner_config(2), fail_on_three) as runner:
        for i in range(6):
            runner.make_promise([i])
        with pytest.raises(RunnerError, match="ModelError: step 3: NaN in state"):
            runner.execute_promises()


def test_asyncio_runner_not_initialized():
    """Executing outside of the with-block raises."""
    runner = make_runner(asyncio_runner_config(1), square)
    runner.make_promise([2])
    with pytest.raises(RuntimeError, match="not been initialized"):
        runner.execute_promises()


def test_unknown_runner_type():
    """An unknown runner type is rejected."""
    cfg = Config({"runner": {"type": "nope"}}).load(RunnerConfig)
    with pytest.raises(ValueError, match="Unknown runner type"):
        make_runner(cfg, square)
