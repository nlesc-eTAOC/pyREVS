"""Tests for the pyrevs.trajectory class."""

import pickle
from dataclasses import FrozenInstanceError
from math import isclose
from pathlib import Path
import numpy as np
import pytest
from pyrevs.core import Config
from pyrevs.core import ForwardModelBaseClass
from pyrevs.core import Snapshot
from pyrevs.diagnostics import DiagnosticAnalyst
from pyrevs.strategies.base import TargetScoreConvergenceCriterion
from pyrevs.trajectory import Trajectory
from pyrevs.trajectory import TrajectoryConfig
from pyrevs.utils import jsonlutils
from pyrevs.utils.jsonlutils import read_trajectory
from pyrevs.utils.utils import moving_avg
from tests.dwmodel import DoubleWellModel
from tests.models import SimpleFModel


def test_init_snapshot():
    """Test initialization of a snapshot."""
    snap = Snapshot(time=0.1, score=0.1, noise="Noisy", state="State")
    assert snap.time == 0.1
    assert snap.has_state


def test_init_snapshot_nostate():
    """Test initialization of a stateless snapshot."""
    snap = Snapshot(time=0.1, score=0.1, noise="Noisy")
    assert not snap.has_state


def test_init_snapshot_negtime():
    """Test initialization with a negative time."""
    with pytest.raises(ValueError):
        _ = Snapshot(time=-0.1, score=0.1, noise="Noisy")


def test_modifying_snap():
    """Test modifying a snapshot."""
    snap = Snapshot(time=0.1, score=0.1, noise="Noisy", state="State")
    with pytest.raises(FrozenInstanceError):
        snap.state = "OtherState"


def test_init_missing_basic_inputs():
    """Test lack of minimal params in TrajectoryConfig."""
    parameters = {}
    cfg = Config(parameters)
    with pytest.raises(ValueError):
        cfg.load(TrajectoryConfig).validate()


def test_init_baseclasserror():
    """Test using base class fmodel during trajectory creation."""
    fmodel = ForwardModelBaseClass
    cfg = Config({"trajectory": {"end_time": 2.0, "step_size": 0.01}})
    with pytest.raises(TypeError):
        _ = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))


def test_init_blank_traj():
    """Test blank trajectory creation."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 2.0, "step_size": 0.01}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    assert t_test.id() == 1
    assert t_test.idstr() == "traj000001_0000"
    assert t_test.current_time() == 0.0
    assert t_test.score_max() == -1000000000000.0


def test_init_parametrized_traj():
    """Test parametrized trajectory creation."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 2.0, "step_size": 0.01}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.set_workdir(Path())
    assert t_test.step_size() == 0.01


def test_restart_empty_traj():
    """Test (empty) trajectory restart."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 2.0, "step_size": 0.01}})
    from_traj = Trajectory(1, 0.5, fmodel, cfg.load(TrajectoryConfig))
    rst_traj = Trajectory(2, 0.5, fmodel, cfg.load(TrajectoryConfig))
    rst_test = Trajectory.branch_from_trajectory(from_traj, rst_traj, 0.1, 0.25)
    assert rst_test.current_time() == 0.0


def test_simple_model_traj():
    """Test trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.01, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert isclose(t_test.score_max(), 0.1, abs_tol=1e-9)
    assert t_test.is_converged() is False
    t_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert t_test.is_converged() is True


def test_simple_model_traj_with_diag():
    """Test trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config(
        {
            "trajectory": {"end_time": 0.04, "step_size": 0.001},
            "testd": {"score_min": 0.0, "score_max": 0.25, "n_levels": 11},
        }
    )
    diagdict = {"testd": cfg.section("testd")}
    t_test_1 = Trajectory(1, 0.5, fmodel, cfg.load(TrajectoryConfig), diag_configs=diagdict)
    t_test_1.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    t_test_2 = Trajectory(2, 0.5, fmodel, cfg.load(TrajectoryConfig), diag_configs=diagdict)
    t_test_2.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    analyst = DiagnosticAnalyst("./diagDB.db")
    _ = analyst.get_all_diagnostic_data("testd")
    dstat = analyst.compute_weighted_stats("testd")
    assert dstat[0.0]["mean"] == 42.0
    _ = analyst.get_conditional_means("testd")
    analyst = None
    Path("./diagDB.db").unlink(missing_ok=True)


def test_branch_simple_model_traj():
    """Test branching a trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.0002}})
    t_ancestor = Trajectory(1, 0.5, fmodel, cfg.load(TrajectoryConfig))
    t_ancestor.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.45)])
    assert t_ancestor.get_computed_steps_count() == 200
    t_branched = Trajectory(2, 0.5, fmodel, cfg.load(TrajectoryConfig))
    t_branched = Trajectory.branch_from_trajectory(t_ancestor, t_branched, 0.1, 0.25)
    assert t_branched.get_computed_steps_count() == 0
    t_branched.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.45)])
    assert t_branched.get_computed_steps_count() == 149


@pytest.mark.parametrize("sparse_freq", [1, 4])
def test_branch_diverges_at_level_crossing(sparse_freq: int):
    """Test that a branched trajectory diverges right after the first snapshot above the level."""
    fmodel = DoubleWellModel
    cfg = Config({"trajectory": {"end_time": 3.0, "step_size": 0.01, "sparse_freq": sparse_freq}})
    t_ancestor = Trajectory(
        1,
        0.5,
        fmodel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 1.0},
        deterministic=True,
    )
    t_ancestor.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    level = 0.5 * t_ancestor.score_max()
    ancestor_scores = t_ancestor.get_score_array()
    high_idx = int(np.argmax(ancestor_scores > level))
    t_branched = Trajectory(
        2,
        0.5,
        fmodel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 1.0},
        deterministic=True,
    )
    t_branched = Trajectory.branch_from_trajectory(t_ancestor, t_branched, level, 0.25)

    # The last snapshot holds the noise of the next model step
    assert np.array_equal(t_branched._snaps[-1].noise, t_branched._fmodel.noise)

    t_branched.advance(nstep_end=high_idx + 2, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    branched_scores = t_branched.get_score_array()
    assert np.array_equal(branched_scores[: high_idx + 1], ancestor_scores[: high_idx + 1])
    assert branched_scores[high_idx + 1] != ancestor_scores[high_idx + 1]


def _sparse_ancestor_with_tail_crossing(cfg: Config) -> tuple[Trajectory, float, int]:
    """Return a sparse trajectory and a level first crossed after its last state."""
    for tid in range(1, 50):
        t_ancestor = Trajectory(
            tid,
            0.5,
            DoubleWellModel,
            cfg.load(TrajectoryConfig),
            model_params={"noise_amplitude": 0.8},
            deterministic=True,
        )
        t_ancestor.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
        scores = t_ancestor.get_score_array()
        last_state_idx = t_ancestor.get_last_state_id()
        # The level is first crossed after the last state, and before the last snapshot
        level = np.max(scores[: last_state_idx + 1])
        high_idx = int(np.argmax(scores > level))
        if last_state_idx < high_idx < len(scores) - 1:
            return t_ancestor, level, high_idx
    pytest.fail("No trajectory with a level crossing after its last state")


def test_branch_restored_sparse_traj_crossing_in_tail(tmp_path: Path):
    """Test branching a restored sparse trajectory, with the level crossing after its last state."""
    cfg = Config({"trajectory": {"end_time": 15.0, "step_size": 0.01, "sparse_freq": 10}})
    t_ancestor, level, high_idx = _sparse_ancestor_with_tail_crossing(cfg)
    ancestor_scores = t_ancestor.get_score_array()
    chkfile = tmp_path / "ancestor.xml"
    t_ancestor.store(chkfile)
    t_restored = Trajectory.restore_from_checkfile(
        chkfile,
        t_ancestor.get_metadata(),
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
    )
    # The restored trajectory holds its complete history
    assert np.allclose(t_restored.get_score_array(), ancestor_scores, rtol=0.0, atol=1e-12)

    t_branched = Trajectory(
        100,
        0.5,
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
        deterministic=True,
    )
    t_branched = Trajectory.branch_from_trajectory(t_restored, t_branched, level, 0.25)
    assert t_branched.score_max() > level

    t_branched.advance(nstep_end=high_idx + 2, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    branched_scores = t_branched.get_score_array()
    assert np.allclose(branched_scores[: high_idx + 1], ancestor_scores[: high_idx + 1], rtol=0.0, atol=1e-12)
    assert abs(branched_scores[high_idx + 1] - ancestor_scores[high_idx + 1]) > 1e-9


def test_store_and_restore_branched_traj_before_replay(tmp_path: Path):
    """Test restoring a branched trajectory which has not replayed its ancestor history yet."""
    cfg = Config({"trajectory": {"end_time": 15.0, "step_size": 0.01, "sparse_freq": 10}})
    t_ancestor, level, high_idx = _sparse_ancestor_with_tail_crossing(cfg)
    t_branched = Trajectory(
        100,
        0.5,
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
        deterministic=True,
    )
    t_branched = Trajectory.branch_from_trajectory(t_ancestor, t_branched, level, 0.25)
    chkfile = tmp_path / "branched.xml"
    t_branched.store(chkfile)
    t_restored = Trajectory.restore_from_checkfile(
        chkfile,
        t_branched.get_metadata(),
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
    )
    assert t_restored.get_length() == high_idx + 1

    # Both replay the ancestor history up to the crossing, and take the same (new) step from it
    t_branched.advance(nstep_end=high_idx + 1, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    t_restored.advance(nstep_end=high_idx + 1, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    assert np.allclose(t_restored.get_score_array(), t_branched.get_score_array(), rtol=0.0, atol=1e-12)


def test_replay_mismatch_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    """Test the warning issued when replaying the tail of a trajectory does not reproduce it."""
    cfg = Config({"trajectory": {"end_time": 15.0, "step_size": 0.01, "sparse_freq": 10}})
    t_ancestor, level, _ = _sparse_ancestor_with_tail_crossing(cfg)
    t_branched = Trajectory(
        100,
        0.5,
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
        deterministic=True,
    )
    t_branched = Trajectory.branch_from_trajectory(t_ancestor, t_branched, level, 0.25)
    chkfile = tmp_path / "branched.xml"
    t_branched.store(chkfile)
    # Restore with a different noise amplitude: the replayed history differs
    t_restored = Trajectory.restore_from_checkfile(
        chkfile,
        t_branched.get_metadata(),
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={},
    )
    t_restored.advance(
        nstep_end=t_restored.current_step() + 1, termination_criteria=[TargetScoreConvergenceCriterion(0.95)]
    )
    assert "replay mismatch" in caplog.text


class NegativeScoreModel(SimpleFModel):
    """Simple forward model with a negative score."""

    def score(self) -> float:
        """Override the template."""
        return super().score() - 2.0


def test_branch_negative_score_max():
    """Test the score maximum of a branched trajectory with negative scores."""
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.0002}})
    t_ancestor = Trajectory(1, 0.5, NegativeScoreModel, cfg.load(TrajectoryConfig))
    t_ancestor.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.5)])
    assert t_ancestor.score_max() == pytest.approx(-1.6)
    t_branched = Trajectory(2, 0.5, NegativeScoreModel, cfg.load(TrajectoryConfig))
    t_branched = Trajectory.branch_from_trajectory(t_ancestor, t_branched, -1.8, 0.25)
    assert t_branched.score_max() == pytest.approx(np.max(t_branched.get_score_array()))
    assert t_branched.score_max() < 0.0
    t_branched.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.5)])
    assert t_branched.score_max() == pytest.approx(-1.6)


def test_target_score_convergence_criterion():
    """Test convergence driven by the target score criterion."""
    cfg = Config({"trajectory": {"end_time": 0.2, "step_size": 0.001}})
    converge = [TargetScoreConvergenceCriterion(0.5)]

    # Without the criterion, the trajectory never converges
    t_free = Trajectory(1, 1.0, SimpleFModel, cfg.load(TrajectoryConfig))
    t_free.advance()
    assert t_free.score_max() == pytest.approx(1.0)
    assert not t_free.is_converged()
    assert isclose(t_free.current_time(), 0.2, abs_tol=1e-9)

    # With it, the trajectory stops on the first snapshot reaching the target score
    t_target = Trajectory(2, 1.0, SimpleFModel, cfg.load(TrajectoryConfig))
    t_target.advance(termination_criteria=converge)
    assert t_target.is_converged()
    assert t_target.is_terminated()
    assert t_target.score_max() >= 0.5
    assert isclose(t_target.current_time(), 0.05, abs_tol=1.5e-3)

    # A trajectory branched on the converged snapshot is converged without taking any step
    t_branched = Trajectory(3, 1.0, SimpleFModel, cfg.load(TrajectoryConfig))
    t_branched = Trajectory.branch_from_trajectory(t_target, t_branched, 0.499, 0.5)
    assert not t_branched.is_converged()
    t_branched.advance(termination_criteria=converge)
    assert t_branched.is_converged()
    assert t_branched.get_computed_steps_count() == 0


def test_simple_model_traj_end_nstep():
    """Test trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"step_size": 0.001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(nstep_end=20, termination_criteria=[TargetScoreConvergenceCriterion(0.55)])
    assert isclose(t_test.score_max(), 0.2, abs_tol=1e-9)
    assert t_test.is_converged() is False
    assert t_test.is_terminated() is True
    t_test.advance(t_end=0.03, termination_criteria=[TargetScoreConvergenceCriterion(0.55)])
    assert isclose(t_test.score_max(), 0.3, abs_tol=1e-9)
    assert t_test.is_converged() is False


def test_store_and_restore_simple_traj():
    """Test store and restoring trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.05, "step_size": 0.001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.02, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert isclose(t_test.score_max(), 0.2, abs_tol=1e-9)
    assert t_test.is_converged() is False
    chkfile = Path("./test.xml")
    t_test.store(chkfile)
    assert chkfile.exists() is True
    metadata = t_test.get_metadata()
    rst_test = Trajectory.restore_from_checkfile(chkfile, metadata, fmodel, cfg.load(TrajectoryConfig))
    assert isclose(rst_test.score_max(), 0.2, abs_tol=1e-9)
    rst_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert rst_test.is_converged() is True
    chkfile.unlink(missing_ok=True)


def test_store_and_restore_frozen_simple_traj():
    """Test store and restoring frozen trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.05, "step_size": 0.001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.02, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert isclose(t_test.score_max(), 0.2, abs_tol=1e-9)
    assert t_test.is_converged() is False
    chkfile = Path("./test.xml")
    t_test.store(chkfile)
    assert chkfile.exists() is True
    metadata = t_test.get_metadata()
    rst_test = Trajectory.restore_from_checkfile(chkfile, metadata, fmodel, cfg.load(TrajectoryConfig), frozen=True)
    assert isclose(rst_test.score_max(), 0.2, abs_tol=1e-9)
    with pytest.raises(RuntimeError):
        rst_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    with pytest.raises(RuntimeError):
        rst_test._one_step()
    chkfile.unlink(missing_ok=True)


def test_restart_simple_traj():
    """Test trajectory restart."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.001}})
    from_traj = Trajectory(1, 0.5, fmodel, cfg.load(TrajectoryConfig))
    from_traj.advance(t_end=0.01, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    rst_traj = Trajectory(2, 0.5, fmodel, cfg.load(TrajectoryConfig))
    rst_test = Trajectory.branch_from_trajectory(from_traj, rst_traj, 0.05, 0.25)
    assert rst_test.current_time() == 0.006


def test_access_data_simple_traj():
    """Test trajectory data access."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.01, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert t_test.get_length() == 11
    assert isclose(t_test.get_time_array()[-1], 0.01, abs_tol=1e-9)
    assert isclose(t_test.get_score_array()[-1], 0.1, abs_tol=1e-9)


def test_sparse_simple_traj():
    """Test a sparse trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.001, "sparse_freq": 5}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.012, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert isclose(t_test.score_max(), 0.12, abs_tol=1e-9)
    assert t_test.is_converged() is False
    assert isclose(t_test.get_last_state(), 0.01, abs_tol=1e-9)
    t_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert t_test.is_converged() is True
    assert isclose(t_test.get_last_state(), 0.025, abs_tol=1e-9)


def test_sparse_simple_traj_access_states():
    """Test a sparse trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.0002, "sparse_freq": 5}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert len(t_test.get_state_list()) == 26


def test_store_and_restart_sparse_simple_traj():
    """Test a sparse trajectory with simple model."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.04, "step_size": 0.001, "sparse_freq": 5}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(t_end=0.013, termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert isclose(t_test.score_max(), 0.13, abs_tol=1e-9)
    assert t_test.is_converged() is False
    chkfile = Path("./test.xml")
    t_test.store(chkfile)
    assert chkfile.exists() is True
    metadata = t_test.get_metadata()
    rst_test = Trajectory.restore_from_checkfile(chkfile, metadata, fmodel, cfg.load(TrajectoryConfig))
    rst_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.25)])
    assert rst_test.is_converged() is True
    chkfile.unlink()


def test_score_moving_average():
    """Test using a moving average on a score array."""
    fmodel = SimpleFModel
    cfg = Config({"trajectory": {"end_time": 0.9, "step_size": 0.0001}})
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig))
    t_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    score = t_test.get_score_array()
    avg_score = moving_avg(score, 10)
    assert isclose(avg_score[0], 0.0045, abs_tol=1e-9)


def test_sparse_dw_traj_with_restore():
    """Test restore a sparse trajectory with DW model."""
    fmodel = DoubleWellModel
    cfg = Config(
        {
            "trajectory": {"end_time": 15.0, "step_size": 0.01, "sparse_freq": 10},
            "model": {"noise_amplitude": 0.8},
        }
    )
    model_params = cfg.section_dict("model")
    t_test = Trajectory(1, 1.0, fmodel, cfg.load(TrajectoryConfig), model_params=model_params, deterministic=True)
    t_test.advance(t_end=4.07, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    chkfile = Path("./test.xml")
    t_test.store(chkfile, write_metadata_json=True)
    assert isclose(t_test.score_max(), 0.5384037112515893, abs_tol=1e-9)
    assert not t_test.is_converged()
    metadata = t_test.get_metadata()
    rst_test = Trajectory.restore_from_checkfile(
        chkfile,
        metadata,
        fmodel,
        cfg.load(TrajectoryConfig),
        model_params=model_params,
        frozen=False,
    )
    rst_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    assert rst_test.score_max() > 0.95
    assert rst_test.is_converged()
    chkfile.unlink(missing_ok=True)
    Path("test.json").unlink(missing_ok=True)


def test_dw_traj_with_restore_and_diags():
    """Test restore a trajectory with DW model and diagnostics."""
    fmodel = DoubleWellModel
    cfg = Config(
        {
            "trajectory": {"end_time": 15.0, "step_size": 0.01},
            "model": {"noise_amplitude": 0.8},
            "testd": {"type": "FirstAndLastEveryCrossing", "score_min": 0.0, "score_max": 0.85, "n_levels": 11},
            "testd2": {"type": "EveryTimeCrossing", "time_start": 0.005, "time_interval": 0.02},
        }
    )
    model_params = cfg.section_dict("model")
    diagdict = {"testd": cfg.section("testd"), "testd2": cfg.section("testd2")}
    t_test = Trajectory(
        1,
        1.0,
        fmodel,
        cfg.load(TrajectoryConfig),
        diag_configs=diagdict,
        model_params=model_params,
        deterministic=True,
    )
    t_test.advance(t_end=4.07, termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    chkfile = Path("./test.xml")
    t_test.store(chkfile, write_metadata_json=True)
    with Path("./test.json").open("r") as f:
        metadata_str = f.read()
    metadata = Trajectory.deserialize_metadata(metadata_str)
    rst_test = Trajectory.restore_from_checkfile(
        chkfile,
        metadata,
        fmodel,
        cfg.load(TrajectoryConfig),
        diag_configs=diagdict,
        model_params=model_params,
        frozen=False,
    )
    rst_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    analyst = DiagnosticAnalyst("./diagDB.db")
    _ = analyst.get_traj_diagnostic_data("testd", 1)
    _ = analyst.get_traj_diagnostic_data("testd2", 1, time_ordered=True)
    analyst.db.dump_to_json("test_ddb.json")
    analyst = None
    chkfile.unlink(missing_ok=True)
    Path("test.json").unlink(missing_ok=True)
    Path("./diagDB.db").unlink(missing_ok=True)
    Path("test_ddb.json").unlink(missing_ok=True)


def test_sparse_dw_traj_with_branching():
    """Test branching a sparse trajectory with simple model."""
    fmodel = DoubleWellModel
    cfg = Config(
        {
            "trajectory": {"end_time": 2.0, "step_size": 0.01, "sparse_freq": 10},
            "model": {"noise_amplitude": 0.3},
        }
    )
    model_params = cfg.section_dict("model")
    t_test = [
        Trajectory(1, 0.5, fmodel, cfg.load(TrajectoryConfig), model_params=model_params, deterministic=True),
        Trajectory(2, 0.5, fmodel, cfg.load(TrajectoryConfig), model_params=model_params, deterministic=True),
    ]
    t_test[0].advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    t_test[1].advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    if t_test[0].score_max() > t_test[1].score_max():
        rst_idx = 1
        from_idx = 0
        rst_val = t_test[1].score_max()
    else:
        rst_idx = 0
        from_idx = 1
        rst_val = t_test[0].score_max()
    branched_test = Trajectory.branch_from_trajectory(t_test[from_idx], t_test[rst_idx], rst_val, 0.25)
    branched_test.advance(termination_criteria=[TargetScoreConvergenceCriterion(0.95)])
    assert branched_test.score_max() > t_test[rst_idx].score_max()


# Trajectories stored in the JSON Lines chkfile format

NO_CONVERGENCE = [TargetScoreConvergenceCriterion(10.0)]


def _dw_traj(traj_cfg: dict, tid: int = 1) -> Trajectory:
    """A deterministic double-well trajectory."""
    cfg = Config({"trajectory": {"end_time": 15.0, "step_size": 0.01, **traj_cfg}})
    return Trajectory(
        tid,
        1.0,
        DoubleWellModel,
        cfg.load(TrajectoryConfig),
        model_params={"noise_amplitude": 0.8},
        deterministic=True,
    )


def _assert_file_matches(traj: Trajectory, path: Path) -> None:
    """The chkfile holds exactly the trajectory history, without duplicate."""
    _, snaps = read_trajectory(path)
    assert len(snaps) == traj.get_length()
    assert np.array_equal([s[0] for s in snaps], traj.get_time_array())
    assert np.array_equal([s[1] for s in snaps], traj.get_score_array())


def _count_calls(monkeypatch: pytest.MonkeyPatch, name: str) -> list[int]:
    """Count the calls to a jsonlutils function."""
    calls: list[int] = []
    original = getattr(jsonlutils, name)

    def wrapper(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(jsonlutils, name, wrapper)
    return calls


def test_config_rejects_unknown_format():
    """Only xml and jsonl chkfile formats are accepted."""
    cfg = Config({"trajectory": {"step_size": 0.01, "chkfile_format": "yaml"}}).load(TrajectoryConfig)
    with pytest.raises(ValueError, match="chkfile_format"):
        cfg.validate()


def test_checkfile_name_follows_format():
    """The chkfile extension follows the chkfile format, jsonl by default."""
    assert _dw_traj({}).checkfile_name().endswith(".jsonl")
    assert _dw_traj({"chkfile_format": "xml"}).checkfile_name().endswith(".xml")


def test_jsonl_appended_every_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An on-disk jsonl trajectory is appended at every step, written in full only once."""
    writes = _count_calls(monkeypatch, "write_trajectory")
    appends = _count_calls(monkeypatch, "append_snapshots")
    traj = _dw_traj({"chkfile_format": "jsonl"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)

    traj.advance(nstep_end=20, termination_criteria=NO_CONVERGENCE)
    assert len(writes) == 1
    assert len(appends) == 19
    _assert_file_matches(traj, chkfile)

    # Storing again appends nothing new
    traj.store()
    _assert_file_matches(traj, chkfile)


def test_jsonl_not_written_when_not_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A jsonl trajectory outside of an on-disk database is not written at every step."""
    monkeypatch.chdir(tmp_path)
    traj = _dw_traj({"chkfile_format": "jsonl"})
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    assert list(tmp_path.iterdir()) == []


def test_jsonl_dump_all_disabled(tmp_path: Path):
    """With chkfile_dump_all = false, a jsonl trajectory is only written when stored."""
    traj = _dw_traj({"chkfile_format": "jsonl", "chkfile_dump_all": False})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    assert not chkfile.exists()
    traj.store()
    _assert_file_matches(traj, chkfile)


def test_xml_dump_all_still_opt_in(tmp_path: Path):
    """An on-disk xml trajectory is still only written when stored by default."""
    traj = _dw_traj({"chkfile_format": "xml"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=5, termination_criteria=NO_CONVERGENCE)
    assert not chkfile.exists()


def test_jsonl_restore_and_replay_sparse(tmp_path: Path):
    """A restored sparse trajectory replays its tail without duplicating snapshots on disk."""
    traj = _dw_traj({"chkfile_format": "jsonl", "sparse_freq": 10})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=25, termination_criteria=NO_CONVERGENCE)

    restored = Trajectory.restore_from_checkfile(
        chkfile,
        traj.get_metadata(),
        DoubleWellModel,
        traj._traj_cfg,
        model_params={"noise_amplitude": 0.8},
    )
    restored.set_checkfile(chkfile)
    assert restored.get_length() == traj.get_length()
    assert np.array_equal(restored.get_score_array(), traj.get_score_array())

    # Replaying the tail (steps 21 to 25), then taking new steps. The original
    # trajectory, used as a reference, continues in its own chkfile
    restored.advance(nstep_end=40, termination_criteria=NO_CONVERGENCE)
    traj.set_checkfile(tmp_path / "reference.jsonl")
    traj.advance(nstep_end=40, termination_criteria=NO_CONVERGENCE)
    _assert_file_matches(restored, chkfile)
    assert np.allclose(restored.get_score_array()[:26], traj.get_score_array()[:26], rtol=0.0, atol=1e-12)


def test_jsonl_resume_after_crash(tmp_path: Path):
    """A trajectory resumes from its chkfile after a crash left an incomplete last line."""
    traj = _dw_traj({"chkfile_format": "jsonl"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=15, termination_criteria=NO_CONVERGENCE)
    with chkfile.open("a") as f:
        f.write('{"k": 16, "time": 0.1')

    restored = Trajectory.restore_from_checkfile(
        chkfile,
        traj.get_metadata(),
        DoubleWellModel,
        traj._traj_cfg,
        model_params={"noise_amplitude": 0.8},
    )
    restored.set_checkfile(chkfile)
    assert restored.get_length() == 16
    restored.advance(nstep_end=25, termination_criteria=NO_CONVERGENCE)
    _assert_file_matches(restored, chkfile)


def test_jsonl_stale_copy_does_not_duplicate(tmp_path: Path):
    """Storing an outdated copy of a trajectory leaves the chkfile untouched."""
    traj = _dw_traj({"chkfile_format": "jsonl"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    stale = pickle.loads(pickle.dumps(traj))
    traj.advance(nstep_end=20, termination_criteria=NO_CONVERGENCE)

    before = chkfile.read_text()
    stale.store()
    assert chkfile.read_text() == before


def test_jsonl_store_to_other_path(tmp_path: Path):
    """Storing to another path writes a complete file, leaving the chkfile as is."""
    traj = _dw_traj({"chkfile_format": "jsonl"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    other = tmp_path / "copy.jsonl"
    other.write_text("leftover\n")
    traj.store(other)
    _assert_file_matches(traj, other)
    _assert_file_matches(traj, chkfile)


def test_jsonl_branched_traj(tmp_path: Path):
    """A branched trajectory gets its own jsonl chkfile, appended from then on."""
    ancestor = _dw_traj({"chkfile_format": "jsonl", "sparse_freq": 5})
    ancestor.set_checkfile(tmp_path / ancestor.checkfile_name())
    ancestor.set_workdir(tmp_path / "ancestor")
    ancestor.advance(nstep_end=40, termination_criteria=NO_CONVERGENCE)
    level = float(np.median(ancestor.get_score_array()))

    discarded = _dw_traj({"chkfile_format": "jsonl", "sparse_freq": 5}, tid=2)
    discarded.set_checkfile(tmp_path / discarded.checkfile_name())
    discarded.set_workdir(tmp_path / "discarded")
    child = Trajectory.branch_from_trajectory(ancestor, discarded, level, 0.5)

    chkfile = child.get_checkfile()
    assert chkfile.suffix == ".jsonl"
    assert chkfile != discarded.get_checkfile()
    child.store()
    _assert_file_matches(child, chkfile)
    child.advance(nstep_end=child.get_length() + 15, termination_criteria=NO_CONVERGENCE)
    _assert_file_matches(child, chkfile)


def test_xml_chkfile_still_restored(tmp_path: Path):
    """Existing xml chkfiles are still read."""
    traj = _dw_traj({})
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    chkfile = tmp_path / "traj.xml"
    traj.store(chkfile)
    restored = Trajectory.restore_from_checkfile(
        chkfile, traj.get_metadata(), DoubleWellModel, traj._traj_cfg, model_params={"noise_amplitude": 0.8}
    )
    assert np.array_equal(restored.get_score_array(), traj.get_score_array())


def test_jsonl_diverging_copy_raises(tmp_path: Path):
    """A copy of a trajectory taking different steps cannot append to the chkfile."""
    traj = _dw_traj({"chkfile_format": "jsonl"})
    chkfile = tmp_path / traj.checkfile_name()
    traj.set_checkfile(chkfile)
    traj.advance(nstep_end=10, termination_criteria=NO_CONVERGENCE)
    copy = pickle.loads(pickle.dumps(traj))
    # The copy draws a different noise from now on
    copy._fmodel._rng = np.random.default_rng(1234)
    traj.advance(nstep_end=20, termination_criteria=NO_CONVERGENCE)

    before = chkfile.read_text()
    with pytest.raises(RuntimeError, match="different history"):
        copy.advance(nstep_end=25, termination_criteria=NO_CONVERGENCE)
    assert chkfile.read_text() == before


@pytest.mark.parametrize("chkfile_format", ["xml", "jsonl"])
def test_restore_wrong_trajectory_raises(tmp_path: Path, chkfile_format: str):
    """Restoring a trajectory from the chkfile of another trajectory raises."""
    traj = _dw_traj({"chkfile_format": chkfile_format})
    traj.advance(nstep_end=5, termination_criteria=NO_CONVERGENCE)
    chkfile = tmp_path / traj.checkfile_name()
    traj.store(chkfile)
    other = _dw_traj({"chkfile_format": chkfile_format}, tid=2)
    with pytest.raises(ValueError, match="holds trajectory traj000001_0000, not traj000002_0000"):
        Trajectory.restore_from_checkfile(
            chkfile, other.get_metadata(), DoubleWellModel, traj._traj_cfg, model_params={"noise_amplitude": 0.8}
        )
