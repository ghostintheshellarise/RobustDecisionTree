"""Robust / stabilized single decision trees with a scikit-learn API."""

from .tree import RobustDecisionTreeClassifier, RobustDecisionTreeRegressor
from ._gosdt import GOSDTNotAvailableError
from ._oct import OCTNotAvailableError
from ._oct_accel import (
    AcceleratorChoice,
    OCTAcceleratorNotAvailableError,
    OCTSolverNotAvailableError,
    SolverChoice,
    available_accelerators,
    probe_accelerators,
    resolve_accelerator,
    resolve_mip_solver,
)

__all__ = [
    "RobustDecisionTreeClassifier",
    "RobustDecisionTreeRegressor",
    "GOSDTNotAvailableError",
    "OCTNotAvailableError",
    "OCTAcceleratorNotAvailableError",
    "OCTSolverNotAvailableError",
    "AcceleratorChoice",
    "SolverChoice",
    "available_accelerators",
    "probe_accelerators",
    "resolve_accelerator",
    "resolve_mip_solver",
]

__version__ = "0.3.0"
