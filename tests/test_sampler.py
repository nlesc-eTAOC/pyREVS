"""Tests for the pyrevs.sampler class."""

import logging
import shutil
from pathlib import Path
import pytest
import toml
from pyrevs.database import Database
from pyrevs.sampler import build_sampler
from pyrevs.utils.jsonlutils import read_trajectory
from pyrevs.utils.utils import is_mac_os
from pyrevs.utils.utils import is_windows_os
from tests.dwmodel import DoubleWellModel
from tests.models import FailingFModel
from tests.models import SimpleFModel


def test_init_sampler():
    """Test sampler initialization."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "ams": {"ntrajectories": 500, "nsplititer": 200, "end_time": 0.02},
                "trajectory": {"step_size": 0.001},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    assert sampler.database.n_traj() == 500
    Path("input.toml").unlink(missing_ok=True)


def test_init_sampler_missing_req():
    """Test failed sampler initialization."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump({"sampler": {}, "ams": {"nsplititer": 200}, "trajectory": {"end_time": 0.02, "step_size": 0.001}}, f)
    with pytest.raises(ValueError):
        _ = build_sampler(fmodel_t=fmodel, a_args=[])
    Path("input.toml").unlink(missing_ok=True)


def test_init_sampler_no_input():
    """Test failed sampler initialization."""
    fmodel = SimpleFModel
    with pytest.raises(FileNotFoundError):
        _ = build_sampler(fmodel_t=fmodel, a_args=["-i", "dummy.toml"])


def test_simple_model_sampler():
    """Test sampler with simple model."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING"},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.001},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 1.0
    Path("input.toml").unlink(missing_ok=True)


def test_simple_model_sampler_with_diags():
    """Test sampler with simple model and diags."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING", "diagnostics": ["testd"]},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.001},
                "testd": {"n_levels": 11},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 1.0
    Path("input.toml").unlink(missing_ok=True)
    Path("./diagDB.db").unlink(missing_ok=True)


def test_failing_model_sampler():
    """Test sampler with simple model."""
    fmodel = FailingFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams", "loglevel": "WARNING"},
                "ams": {"target_score": 0.75, "ntrajectories": 100, "nsplititer": 200, "end_time": 0.1},
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.005},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    Path("input.toml").unlink(missing_ok=True)
    with pytest.raises(RuntimeError):
        sampler.run()


def test_simple_model_init_ensemble_stage_tams(caplog: pytest.LogCaptureFixture):
    """Test sampler with tams and simple model."""
    caplog.set_level(logging.WARNING)
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING"},
                "ams": {
                    "target_score": 1.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                    "init_ensemble_only": True,
                },
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.001},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    # Re-attach pytest handler for testing purposes
    logging.getLogger().addHandler(caplog.handler)
    sampler.run()
    assert "Stopping after the initial ensemble stage !" in caplog.text
    Path("input.toml").unlink(missing_ok=True)


def test_simple_model_init_ensemble_stage_and_continue_tams():
    """Test sampler with TAMS and simple model."""
    fmodel = SimpleFModel
    params_dict = {
        "sampler": {"strategy": "ams"},
        "runtime": {"loglevel": "INFO"},
        "ams": {
            "target_score": 1.15,
            "ntrajectories": 10,
            "nsplititer": 200,
            "variant": "tams",
            "end_time": 0.02,
            "init_ensemble_only": True,
        },
        "runner": {"type": "asyncio"},
        "database": {"path": "simpleModelTest.tdb"},
        "trajectory": {"step_size": 0.001},
    }
    with Path("input.toml").open("w") as f:
        toml.dump(params_dict, f)
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    del sampler
    tdb = Database.load(Path("simpleModelTest.tdb"))
    assert tdb.n_traj() == 10
    params_dict["ams"]["ntrajectories"] = 20
    with Path("input.toml").open("w") as f:
        toml.dump(params_dict, f)

    sampler = build_sampler(fmodel_t=fmodel, a_args=["-ov"])
    sampler.run()
    del sampler
    tdb = Database.load(Path("simpleModelTest.tdb"))
    tdb.info()
    assert tdb.n_traj() == 20
    del tdb
    Path("input.toml").unlink(missing_ok=True)
    shutil.rmtree("simpleModelTest.tdb")


def test_simple_model_tams_with_db():
    """Test sampler with tams and simple model."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING"},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "dask"},
                "database": {"path": "simpleModelTest.tdb"},
                "trajectory": {"step_size": 0.001, "chkfile_dump_all": True},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    del sampler
    assert re_proba == 1.0
    tdb = Database.load(Path("simpleModelTest.tdb"))
    del tdb
    Path("input.toml").unlink(missing_ok=True)
    shutil.rmtree("simpleModelTest.tdb")


def test_simple_model_tams_with_db_access():
    """Test sampler with simple model and access to the database."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING"},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "dask"},
                "database": {"path": "simpleModelTest.tdb"},
                "trajectory": {"step_size": 0.001, "chkfile_dump_all": True},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    tdb = sampler.database
    assert tdb.get_event_probability() == 1
    del sampler
    del tdb
    if not is_windows_os():
        shutil.rmtree("simpleModelTest.tdb")
    Path("input.toml").unlink(missing_ok=True)


def test_simple_model_mc_slurm_fail():
    """Test MonteCarlo with simple model with Slurm dask backend."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "montecarlo"},
                "runtime": {"loglevel": "DEBUG"},
                "montecarlo": {"target_score": 0.15, "ntrajectories": 100, "end_time": 0.02},
                "runner": {
                    "type": "dask",
                    "dask": {"backend": "slurm", "slurm_config_file": "dummy.yaml"},
                },
                "trajectory": {"step_size": 0.001},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    with pytest.raises(FileNotFoundError):
        sampler.run()
    Path("input.toml").unlink(missing_ok=True)


@pytest.mark.usefixtures("skip_on_windows")
def test_simple_model_twice_tams():
    """Test sampler with simple model."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING", "logfile": "test.log"},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "asyncio"},
                "database": {"path": "simpleModelTest.tdb", "restart": True},
                "trajectory": {"step_size": 0.001},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 1.0
    del sampler
    # Re-init pyREVS and run to test competing database
    # on disk.
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 1.0
    del sampler
    ndb = 0
    for folder in Path("./").iterdir():
        if "simpleModelTest" in str(folder):
            shutil.rmtree(folder)
            ndb += 1
    assert ndb == 2
    assert Path("test.log").exists()
    Path("test.log").unlink(missing_ok=True)
    Path("input.toml").unlink(missing_ok=True)


def test_stalling_simplemodel_tams():
    """Test sampler with tams, simple model and stalled score function."""
    fmodel = SimpleFModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "ERROR"},
                "ams": {
                    "target_score": 1.1,
                    "ntrajectories": 100,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 1.0,
                },
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    with pytest.raises(RuntimeError):
        sampler.run()


def test_sample_doublewell():
    """Test sampler with the doublewell model."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 500.0},
                "ams": {
                    "target_score": 0.8,
                    "ntrajectories": 50,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 6.0,
                },
                "runner": {"type": "dask"},
                "model": {"noise_amplitude": 0.8},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba >= 0.2
    Path("input.toml").unlink(missing_ok=True)


def test_doublewell_save_tams():
    """Test sampler with TAMS on the doublewell model."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 500.0},
                "ams": {
                    "target_score": 0.3,
                    "ntrajectories": 50,
                    "nsplititer": 200,
                    "variant": "tams",
                    "end_time": 10.0,
                },
                "runner": {"type": "dask"},
                "database": {"path": "dwTestsv.tdb"},
                "model": {"noise_amplitude": 0.8},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba >= 0.2
    del sampler
    Path("input.toml").unlink(missing_ok=True)
    if not is_windows_os():
        shutil.rmtree("dwTestsv.tdb")


def test_doublewell_deterministic_tams():
    """Test TAMS with the doublewell model."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams", "deterministic": True},
                "runtime": {"walltime": 500.0},
                "ams": {
                    "target_score": 0.8,
                    "ntrajectories": 100,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 10.0,
                },
                "runner": {"type": "asyncio"},
                "model": {"noise_amplitude": 0.8},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    # Platform dependent: likely round-off amplified near the double-well saddle
    if is_mac_os():
        assert re_proba == 0.46578571201130625
    else:
        assert re_proba == 0.4519052977933693
    Path("input.toml").unlink(missing_ok=True)


@pytest.mark.usefixtures("skip_on_windows")
def test_doublewell_deterministic_sampler_with_pltdiags(caplog: pytest.LogCaptureFixture):
    """Test sampler with tams on the doublewell model."""
    caplog.set_level(logging.WARNING)
    fmodel = DoubleWellModel
    Path("Score_k00001.png").touch()
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams", "deterministic": True},
                "runtime": {"walltime": 500.0, "plot_diagnostics": True},
                "ams": {
                    "target_score": 0.8,
                    "ntrajectories": 5,
                    "nsplititer": 5,
                    "variant": "tams",
                    "end_time": 10.0,
                },
                "runner": {"type": "asyncio"},
                "model": {"noise_amplitude": 0.4},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    # Re-attach pytest handler for testing purposes
    logging.getLogger().addHandler(caplog.handler)
    _ = sampler.run()
    assert "Attempting to overwrite the plot file" in caplog.text
    Path("input.toml").unlink(missing_ok=True)
    for p in Path().glob("Score*.png"):
        p.unlink()


@pytest.mark.dependency
def test_doublewell_2_workers_tams():
    """Test TAMS with the doublewell model using two workers."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams", "deterministic": True},
                "runtime": {"walltime": 500.0},
                "ams": {
                    "target_score": 0.5,
                    "ntrajectories": 50,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 5.0,
                    "l_j": 2,
                },
                "runner": {"type": "dask", "nworkers": 2},
                "model": {"noise_amplitude": 0.8},
                "database": {"path": "dwTest2W.tdb", "archive_discarded": True},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 0.7213895789838335
    del sampler
    Path("input.toml").unlink(missing_ok=True)


@pytest.mark.dependency(depends=["test_doublewell_2_workers_tams"])
def test_doublewell_2_workers_load_db():
    """Load the database from previous test."""
    tdb = Database.load(Path("dwTest2W.tdb"))
    tdb.load_data(True)
    assert tdb.traj_list_len() == 50
    assert tdb.archived_traj_list_len() == 16
    del tdb


@pytest.mark.dependency(depends=["test_doublewell_2_workers_tams"])
def test_doublewell_2_workers_restore_sampler():
    """Test TAMS with the doublewell model using two workers and restoring."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams", "deterministic": True},
                "runtime": {"walltime": 500.0},
                "ams": {
                    "target_score": 0.5,
                    "ntrajectories": 50,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 5.0,
                    "l_j": 2,
                },
                "runner": {"type": "dask", "nworkers": 2},
                "model": {"noise_amplitude": 0.8},
                "database": {"path": "dwTest2W.tdb", "archive_discarded": True},
                "trajectory": {"step_size": 0.01},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 0.7213895789838335
    Path("input.toml").unlink(missing_ok=True)
    del sampler
    if not is_windows_os():
        shutil.rmtree("dwTest2W.tdb")


def test_doublewell_very_slow_model():
    """Test sampler with tams run out of time with a slow doublewell."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 3.0},
                "ams": {
                    "target_score": 0.7,
                    "ntrajectories": 10,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 10.0,
                },
                "database": {"path": "vslowdwTest.tdb"},
                "runner": {"type": "dask"},
                "trajectory": {"step_size": 0.01},
                "model": {"slow_factor": 0.01, "noise_amplitude": 0.1},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba <= 0.0
    Path("input.toml").unlink(missing_ok=True)
    del sampler
    if not is_windows_os():
        shutil.rmtree("vslowdwTest.tdb")


@pytest.mark.dependency
def test_doublewell_slow_model_stop():
    """Test sampler run out of time with a slow doublewell."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 5.0},
                "ams": {
                    "target_score": 0.9,
                    "ntrajectories": 10,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 8.0,
                },
                "database": {"path": "slowdwTest.tdb"},
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.01},
                "model": {"slow_factor": 0.0005, "noise_amplitude": 0.05},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba <= 0.0
    del sampler
    Path("input.toml").unlink(missing_ok=True)


@pytest.mark.dependency(depends=["test_doublewell_slow_model_stop"])
def test_doublewell_slow_tams_restore_during_initial_ensemble():
    """Test TAMS restarting a slow doublewell."""
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 15.0, "loglevel": "INFO"},
                "ams": {
                    "target_score": 0.9,
                    "ntrajectories": 10,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 8.0,
                },
                "database": {"path": "slowdwTest.tdb"},
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.01},
                "model": {"slow_factor": 0.0001, "noise_amplitude": 0.05},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba <= 0.0
    del sampler
    Path("input.toml").unlink(missing_ok=True)


@pytest.mark.usefixtures("skip_on_windows")
@pytest.mark.dependency(depends=["test_doublewell_slow_tams_restore_during_initial_ensemble"])
def test_doublewell_slow_tams_restore_during_splitting(caplog: pytest.LogCaptureFixture):
    """Test TAMS restarting a slow doublewell."""
    caplog.set_level(logging.INFO)
    fmodel = DoubleWellModel
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"walltime": 2.0, "loglevel": "INFO"},
                "ams": {
                    "target_score": 0.9,
                    "ntrajectories": 10,
                    "nsplititer": 400,
                    "variant": "tams",
                    "end_time": 8.0,
                },
                "database": {"path": "slowdwTest.tdb"},
                "runner": {"type": "asyncio"},
                "trajectory": {"step_size": 0.01},
                "model": {"slow_factor": 0.0005, "noise_amplitude": 0.05},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    # Re-attach pytest handler for testing purposes
    logging.getLogger().addHandler(caplog.handler)
    _ = sampler.run()
    assert "Unfinished splitting iteration detected" in caplog.text
    Path("input.toml").unlink(missing_ok=True)
    del sampler
    shutil.rmtree("slowdwTest.tdb")


@pytest.mark.usefixtures("skip_on_windows")
def test_doublewell_slow_tams_restore_more_split():
    """Test restart TAMS more splitting iterations."""
    fmodel = DoubleWellModel
    params_dict = {
        "sampler": {"strategy": "ams", "deterministic": True},
        "runtime": {"walltime": 20.0},
        "ams": {"target_score": 0.6, "ntrajectories": 20, "nsplititer": 20, "variant": "tams", "end_time": 6.0},
        "database": {"path": "dwTestrest.tdb"},
        "runner": {"type": "asyncio", "nworkers": 2},
        "trajectory": {"step_size": 0.01},
        "model": {"slow_factor": 0.00000001, "noise_amplitude": 0.6},
    }
    with Path("input.toml").open("w") as f:
        toml.dump(params_dict, f)
    sampler = build_sampler(fmodel_t=fmodel, a_args=[])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    del sampler
    assert re_proba == 0.14339436896341684

    params_dict["ams"]["nsplititer"] = 30
    with Path("input.toml").open("w") as f:
        toml.dump(params_dict, f)

    sampler = build_sampler(fmodel_t=fmodel, a_args=["-ov"])
    sampler.run()
    re_proba = sampler.database.get_event_probability()
    assert re_proba == 0.12878325836576246
    Path("input.toml").unlink(missing_ok=True)
    del sampler
    if not is_windows_os():
        shutil.rmtree("dwTestrest.tdb")


@pytest.mark.parametrize("chkfile_format", ["xml", "jsonl"])
def test_tams_on_disk_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chkfile_format: str):
    """A TAMS run on an on-disk database gives the same result in both formats, and reloads."""
    monkeypatch.chdir(tmp_path)
    with Path("input.toml").open("w") as f:
        toml.dump(
            {
                "sampler": {"strategy": "ams"},
                "runtime": {"loglevel": "WARNING"},
                "ams": {
                    "target_score": 0.15,
                    "ntrajectories": 20,
                    "nsplititer": 40,
                    "variant": "tams",
                    "end_time": 0.02,
                },
                "runner": {"type": "asyncio", "nworkers": 2},
                "database": {"path": "test.tdb"},
                "trajectory": {"step_size": 0.001, "sparse_freq": 3, "chkfile_format": chkfile_format},
            },
            f,
        )
    sampler = build_sampler(fmodel_t=SimpleFModel, a_args=["-i", "input.toml"])
    sampler.run()
    assert sampler.database.get_event_probability() == 1
    del sampler

    chkfiles = list(Path("test.tdb/trajectories").glob("*.*"))
    assert chkfiles
    assert {p.suffix for p in chkfiles} == {f".{chkfile_format}"}

    tdb = Database.load(Path("test.tdb"))
    tdb.load_data()
    assert tdb.n_traj() == 20
    for traj in tdb.traj_list():
        if chkfile_format == "jsonl":
            # The chkfile holds exactly the trajectory history, without duplicate
            _, snaps = read_trajectory(traj.get_checkfile())
            assert [s[1] for s in snaps] == list(traj.get_score_array())
        assert traj.score_max() == max(traj.get_score_array())


def test_restart_database_created_before_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A database created before the chkfile_format option cannot be restarted."""
    monkeypatch.chdir(tmp_path)
    params = {
        "sampler": {"strategy": "ams"},
        "runtime": {"loglevel": "WARNING"},
        "ams": {"target_score": 0.15, "ntrajectories": 10, "nsplititer": 5, "variant": "tams", "end_time": 0.02},
        "runner": {"type": "asyncio", "nworkers": 2},
        "database": {"path": "test.tdb"},
        "trajectory": {"step_size": 0.001, "chkfile_format": "xml"},
    }
    Path("input.toml").write_text(toml.dumps(params))
    build_sampler(fmodel_t=SimpleFModel, a_args=["-i", "input.toml"]).run()

    # Databases created before the chkfile_format option store chkfile_dump_all = false
    stored = Path("test.tdb/input_params.toml")
    stored_cfg = toml.loads(stored.read_text())
    del stored_cfg["trajectory"]["chkfile_format"]
    stored_cfg["trajectory"]["chkfile_dump_all"] = False
    stored.write_text(toml.dumps(stored_cfg))

    # Refused whatever the input, even when the trajectory parameters would match
    del params["trajectory"]["chkfile_format"]
    for traj_options, extra_args in [({}, []), ({"chkfile_dump_all": False}, []), ({}, ["-ov"])]:
        params["trajectory"] = {"step_size": 0.001, **traj_options}
        Path("input.toml").write_text(toml.dumps(params))
        with pytest.raises(ValueError, match="created by an earlier pyREVS version"):
            build_sampler(fmodel_t=SimpleFModel, a_args=["-i", "input.toml", *extra_args])
