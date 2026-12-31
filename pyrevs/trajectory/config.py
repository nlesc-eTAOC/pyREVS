from dataclasses import dataclass
from dataclasses import field
from pyrevs.core import MergePolicy


@dataclass(frozen=True)
class TrajectoryConfig:
    """Trajectory configuration."""

    __section__ = "trajectory"
    __merge_policy__ = MergePolicy.IMMUTABLE

    step_size: float = field(
        default=-1.0,
        metadata={
            "doc": "The stochastic time step size. Needs to be > 0.",
        },
    )
    end_time: float = field(
        default=-1.0,
        metadata={
            "doc": "The end time of the trajectory.",
        },
    )
    targetscore: float = field(
        default=0.95,
        metadata={
            "doc": "The target score for the trajectory.",
        },
    )
    sparse_freq: int = field(
        default=1,
        metadata={
            "doc": "The frequency at which the model state is stored in the trajectory.",
        },
    )
    sparse_start: int = field(
        default=0,
        metadata={
            "doc": "The first step at which the model state is stored in the trajectory.",
        },
    )
    chkfile_format: str = field(
        default="jsonl",
        metadata={
            "doc": (
                "The trajectory chkfile format: `jsonl` (JSON Lines, new snapshots are appended to the file) "
                "or `xml` (the entire file is written when stored)."
            ),
        },
    )
    chkfile_dump_all: bool | None = field(
        default=None,
        metadata={
            "doc": (
                "Whether to update the trajectory chkfile at every step. "
                "Defaults to true for the `jsonl` format and false for the `xml` format."
            ),
        },
    )

    def validate(self) -> None:
        """Validate trajectory configuration."""
        if self.step_size <= 0:
            err_msg = "TrajectoryConfig.step_size must be > 0"
            raise ValueError(err_msg)
        if self.chkfile_format not in ("xml", "jsonl"):
            err_msg = f"TrajectoryConfig.chkfile_format must be 'xml' or 'jsonl', got '{self.chkfile_format}'"
            raise ValueError(err_msg)
