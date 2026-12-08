"""Pluggable OCT accelerators / MIP solvers.

Gradient / hybrid soft training can run on:

* **NumPy** — always available (portable CPU fallback)
* **PyTorch** — CUDA / MPS (Apple Metal via PyTorch) / CPU when installed
* **MLX** — Apple Silicon Metal when ``mlx`` is installed

MILP / LP certification stays on **SciPy HiGHS** by default (CPU). Commercial
MIP solvers are not required; ``oct_solver`` is reserved for a future optional
plug-in and currently only accepts ``highs`` / ``auto``.

Selection precedence for ``oct_accelerator='auto'``:

1. MLX (Metal) if importable
2. PyTorch + CUDA if available
3. PyTorch + MPS if available
4. NumPy CPU
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


ACCELERATORS = ("auto", "numpy", "torch", "mlx")
DEVICES = ("auto", "cpu", "cuda", "mps", "metal")
MIP_SOLVERS = ("auto", "highs")


class OCTAcceleratorNotAvailableError(ImportError):
    """Raised when a requested accelerator / device cannot be used."""


class OCTSolverNotAvailableError(ImportError):
    """Raised when a requested MIP solver cannot be used."""


@dataclass(frozen=True)
class AcceleratorChoice:
    """Resolved soft-training backend."""

    name: str  # numpy | torch | mlx
    device: str  # cpu | cuda | mps | metal
    requested_accelerator: str
    requested_device: str

    @property
    def label(self) -> str:
        return f"{self.name}:{self.device}"


@dataclass(frozen=True)
class SolverChoice:
    """Resolved LP/MILP solver backend."""

    name: str  # highs
    requested: str

    @property
    def label(self) -> str:
        return self.name


def _torch_probe() -> Dict[str, Any]:
    try:
        import torch  # type: ignore
    except Exception as exc:  # noqa: BLE001 — probe only
        return {
            "available": False,
            "cuda": False,
            "mps": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    cuda = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    mps = False
    try:
        mps = bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        )
    except Exception:  # noqa: BLE001
        mps = False
    return {
        "available": True,
        "cuda": cuda,
        "mps": mps,
        "version": getattr(torch, "__version__", None),
    }


def _mlx_probe() -> Dict[str, Any]:
    try:
        import mlx.core as mx  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return {
            "available": False,
            "metal": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    # MLX runs on Apple Silicon Metal; a successful import is treated as ready.
    return {
        "available": True,
        "metal": True,
        "version": getattr(mx, "__version__", None),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def _scipy_highs_probe() -> Dict[str, Any]:
    try:
        from scipy.optimize import linprog, milp  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "name": "highs"}


def probe_accelerators() -> Dict[str, Any]:
    """Return a JSON-serializable snapshot of what this machine can run."""
    return {
        "numpy": {"available": True, "device": "cpu"},
        "torch": _torch_probe(),
        "mlx": _mlx_probe(),
        "mip_solvers": {"highs": _scipy_highs_probe()},
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
        },
    }


def available_accelerators() -> List[str]:
    """Names of soft-training accelerators that can be selected right now."""
    probe = probe_accelerators()
    out = ["numpy"]
    if probe["torch"]["available"]:
        out.append("torch")
    if probe["mlx"]["available"]:
        out.append("mlx")
    return out


def _best_auto() -> Tuple[str, str]:
    probe = probe_accelerators()
    if probe["mlx"]["available"]:
        return "mlx", "metal"
    torch_info = probe["torch"]
    if torch_info["available"] and torch_info["cuda"]:
        return "torch", "cuda"
    if torch_info["available"] and torch_info["mps"]:
        return "torch", "mps"
    return "numpy", "cpu"


def _resolve_torch_device(requested_device: str, probe: Dict[str, Any]) -> str:
    if not probe["available"]:
        raise OCTAcceleratorNotAvailableError(
            "oct_accelerator='torch' requires PyTorch "
            "(pip install 'robust-decision-tree[torch]'). "
            f"Import failed: {probe.get('error', 'unknown')}"
        )
    if requested_device in ("auto",):
        if probe["cuda"]:
            return "cuda"
        if probe["mps"]:
            return "mps"
        return "cpu"
    if requested_device == "cpu":
        return "cpu"
    if requested_device == "cuda":
        if not probe["cuda"]:
            raise OCTAcceleratorNotAvailableError(
                "oct_device='cuda' requested but torch.cuda.is_available() is False"
            )
        return "cuda"
    if requested_device == "mps":
        if not probe["mps"]:
            raise OCTAcceleratorNotAvailableError(
                "oct_device='mps' requested but torch MPS is unavailable"
            )
        return "mps"
    if requested_device == "metal":
        # Alias: Metal via PyTorch MPS
        if not probe["mps"]:
            raise OCTAcceleratorNotAvailableError(
                "oct_device='metal' with torch maps to MPS, which is unavailable"
            )
        return "mps"
    raise ValueError(
        f"oct_device must be one of {DEVICES} (got {requested_device!r})"
    )


def resolve_accelerator(
    accelerator: str = "auto",
    device: str = "auto",
) -> AcceleratorChoice:
    """User override → best available → NumPy/CPU fallback.

    Explicit ``oct_accelerator`` / ``oct_device`` values raise if unavailable.
    ``auto`` never raises for the soft path (falls back to NumPy).
    """
    acc = (accelerator or "auto").lower().strip()
    dev = (device or "auto").lower().strip()
    if acc not in ACCELERATORS:
        raise ValueError(
            f"oct_accelerator must be one of {ACCELERATORS} (got {accelerator!r})"
        )
    if dev not in DEVICES:
        raise ValueError(f"oct_device must be one of {DEVICES} (got {device!r})")

    probe = probe_accelerators()

    if acc == "auto":
        if dev != "auto":
            # Device hint with auto library: pick a stack that can host it.
            if dev == "cpu":
                return AcceleratorChoice("numpy", "cpu", acc, dev)
            if dev in ("cuda", "mps", "metal"):
                name, resolved = _force_device(dev, probe)
                return AcceleratorChoice(name, resolved, acc, dev)
        name, resolved = _best_auto()
        return AcceleratorChoice(name, resolved, acc, dev)

    if acc == "numpy":
        if dev not in ("auto", "cpu"):
            raise OCTAcceleratorNotAvailableError(
                "oct_accelerator='numpy' only supports oct_device 'cpu' or 'auto'"
            )
        return AcceleratorChoice("numpy", "cpu", acc, dev)

    if acc == "torch":
        resolved = _resolve_torch_device(dev, probe["torch"])
        return AcceleratorChoice("torch", resolved, acc, dev)

    # mlx
    mlx_info = probe["mlx"]
    if not mlx_info["available"]:
        raise OCTAcceleratorNotAvailableError(
            "oct_accelerator='mlx' requires Apple MLX "
            "(pip install 'robust-decision-tree[mlx]' on Apple Silicon). "
            f"Import failed: {mlx_info.get('error', 'unknown')}"
        )
    if dev not in ("auto", "metal", "mps"):
        raise OCTAcceleratorNotAvailableError(
            "oct_accelerator='mlx' only supports oct_device 'metal', 'mps', or 'auto'"
        )
    return AcceleratorChoice("mlx", "metal", acc, dev)


def _force_device(dev: str, probe: Dict[str, Any]) -> Tuple[str, str]:
    if dev == "cuda":
        if probe["torch"]["available"] and probe["torch"]["cuda"]:
            return "torch", "cuda"
        raise OCTAcceleratorNotAvailableError(
            "oct_device='cuda' requested under oct_accelerator='auto', "
            "but PyTorch CUDA is unavailable"
        )
    if dev in ("mps", "metal"):
        if probe["mlx"]["available"] and dev == "metal":
            return "mlx", "metal"
        if probe["torch"]["available"] and probe["torch"]["mps"]:
            return "torch", "mps"
        if probe["mlx"]["available"]:
            return "mlx", "metal"
        raise OCTAcceleratorNotAvailableError(
            f"oct_device={dev!r} requested under oct_accelerator='auto', "
            "but neither MLX nor PyTorch MPS is available"
        )
    raise ValueError(f"unsupported device force {dev!r}")


def resolve_mip_solver(solver: str = "auto") -> SolverChoice:
    """Resolve the LP/MILP backend. Default / only open stack: SciPy HiGHS."""
    name = (solver or "auto").lower().strip()
    if name not in MIP_SOLVERS:
        raise ValueError(
            f"oct_solver must be one of {MIP_SOLVERS} (got {solver!r}). "
            "Commercial MIP solvers are optional future plugs; open default is HiGHS."
        )
    probe = _scipy_highs_probe()
    if not probe["available"]:
        raise OCTSolverNotAvailableError(
            "OCT LP/MILP requires SciPy HiGHS "
            "(pip install 'robust-decision-tree[oct]'). "
            f"Import failed: {probe.get('error', 'unknown')}"
        )
    return SolverChoice(name="highs", requested=name)
