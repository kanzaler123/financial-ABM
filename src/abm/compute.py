"""Hardware-aware compute backend layer for GPU and CPU (no-GPU) Stage 1 batches.

Design goals:
- Zero additional mandatory dependencies: works out-of-the-box with only ``numpy``
  and ``duckdb`` (``numpy`` single-process 0-ULP reference and ``numpy-mp``
  multi-core CPU parallelism).
- Clean separation between no-GPU (``backend="cpu"`` / ``"numba"`` / ``"numpy-mp"``)
  and GPU (``backend="gpu"`` / ``"cuda"`` / ``"mps"`` via PyTorch).
- Lazy optional imports so ``core-only`` environments never import ``torch`` or
  ``numba``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .config import Stage1Config, load_stage1_config

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

VALID_BACKENDS = (
    "auto",
    "gpu",
    "cuda",
    "mps",
    "torch-gpu",
    "cpu",
    "no-gpu",
    "numba",
    "torch-cpu",
    "numpy-mp",
    "numpy",
)

_FAST_FP64_GPU_MARKERS = ("A100", "H100", "H200", "B100", "B200", "V100", "MI250", "MI300", "MI325")
_HARDWARE_CACHE: HardwareInfo | None = None


@dataclass(frozen=True, slots=True)
class HardwareInfo:
    cpu_count: int
    numba_available: bool
    numba_version: str | None
    torch_available: bool
    torch_version: str | None
    gpu_available: bool
    gpu_backend: str | None
    gpu_name: str | None
    gpu_memory_gb: float | None
    gpu_fp64_fast: bool
    available_backends: tuple[str, ...]
    recommended_single_backend: str
    recommended_batch_backend: str

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["available_backends"] = list(self.available_backends)
        return payload

    def format_report(self) -> str:
        gpu_line = (
            f"{self.gpu_name} ({self.gpu_backend}, {self.gpu_memory_gb:.1f} GB VRAM, "
            f"default_dtype={'float64' if self.gpu_fp64_fast else 'float32'})"
            if self.gpu_available and self.gpu_name is not None and self.gpu_memory_gb is not None
            else (
                f"{self.gpu_name} ({self.gpu_backend})"
                if self.gpu_available
                else "none detected (no-GPU mode)"
            )
        )
        lines = [
            f"CPU cores:          {self.cpu_count}",
            f"GPU:                {gpu_line}",
            f"Numba (CPU JIT):    {self.numba_version or 'not installed (pip install -e \".[cpu]\")'}",
            f"PyTorch (GPU/CPU):  {self.torch_version or 'not installed (pip install -e \".[gpu]\")'}",
            f"Available backends: {', '.join(self.available_backends)}",
            f"Recommended single: {self.recommended_single_backend}",
            f"Recommended batch:  {self.recommended_batch_backend}",
        ]
        return "\n".join(lines)


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _is_fast_fp64_gpu(name: str, capability: tuple[int, int] | None) -> bool:
    upper = name.upper()
    if any(marker in upper for marker in _FAST_FP64_GPU_MARKERS):
        return True
    # Datacenter NVIDIA architectures (Volta sm_70, Ampere GA100 sm_80, Hopper sm_90, Blackwell B100/B200 sm_100)
    if capability in ((7, 0), (8, 0), (9, 0), (10, 0)):
        return True
    return False


def detect_hardware(*, refresh: bool = False) -> HardwareInfo:
    """Inspect available CPU cores and optional GPU/CPU acceleration packages.

    Safe to call in ``core-only`` environments: uses ``find_spec`` before
    importing optional packages so absent dependencies are never loaded.
    """
    global _HARDWARE_CACHE
    if _HARDWARE_CACHE is not None and not refresh:
        return _HARDWARE_CACHE

    cpu_count = max(1, os.cpu_count() or 1)
    numba_available = importlib.util.find_spec("numba") is not None
    numba_version = _package_version("numba") if numba_available else None

    torch_spec = importlib.util.find_spec("torch")
    torch_available = False
    torch_version: str | None = None
    gpu_available = False
    gpu_backend: str | None = None
    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    gpu_fp64_fast = False

    if torch_spec is not None:
        try:
            import torch

            torch_available = True
            torch_version = str(getattr(torch, "__version__", _package_version("torch") or "unknown"))
            if torch.cuda.is_available():
                gpu_available = True
                gpu_backend = "cuda"
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                gpu_memory_gb = float(props.total_memory) / (1024.0**3)
                gpu_fp64_fast = _is_fast_fp64_gpu(gpu_name, (int(props.major), int(props.minor)))
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                gpu_available = True
                gpu_backend = "mps"
                gpu_name = "Apple Silicon MPS"
                gpu_memory_gb = None
                gpu_fp64_fast = False
        except Exception:
            # A broken optional torch install must not prevent CPU/NumPy execution.
            torch_available = False
            torch_version = None

    backends: list[str] = []
    if gpu_available and gpu_backend is not None:
        backends.append(f"gpu:{gpu_backend}")
    if numba_available:
        backends.append("numba:cpu")
    if torch_available:
        backends.append("torch:cpu")
    if cpu_count >= 2:
        backends.append("numpy-mp:cpu")
    backends.append("numpy:cpu")

    recommended_single = "numba:cpu" if numba_available else "numpy:cpu"
    if gpu_available and gpu_backend is not None:
        recommended_batch = f"gpu:{gpu_backend}"
    elif numba_available:
        recommended_batch = "numba:cpu"
    elif cpu_count >= 2:
        recommended_batch = "numpy-mp:cpu"
    else:
        recommended_batch = "numpy:cpu"

    info = HardwareInfo(
        cpu_count=cpu_count,
        numba_available=numba_available,
        numba_version=numba_version,
        torch_available=torch_available,
        torch_version=torch_version,
        gpu_available=gpu_available,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_memory_gb=gpu_memory_gb,
        gpu_fp64_fast=gpu_fp64_fast,
        available_backends=tuple(backends),
        recommended_single_backend=recommended_single,
        recommended_batch_backend=recommended_batch,
    )
    _HARDWARE_CACHE = info
    return info


def resolve_backend(
    backend: str | None = None,
    *,
    batch_size: int = 1,
    hardware: HardwareInfo | None = None,
) -> str:
    """Resolve a user-facing backend selector into a concrete execution target.

    Canonical targets:
    - ``gpu:cuda`` / ``gpu:mps``: GPU vectorized batch execution via PyTorch.
    - ``numba:cpu``: No-GPU fused LLVM JIT multi-core CPU execution.
    - ``torch:cpu``: Vectorized PyTorch CPU execution (useful for GPU-kernel validation).
    - ``numpy-mp:cpu``: Zero-dependency multi-process NumPy (0-ULP bit-exact).
    - ``numpy:cpu``: Zero-dependency single-process NumPy (0-ULP bit-exact).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    hw = detect_hardware() if hardware is None else hardware
    requested = (os.environ.get("ABM_BACKEND", "auto") if backend is None else backend).strip().lower()

    if requested == "auto":
        # GPU shines on multi-seed batches; single small runs avoid launch overhead.
        if hw.gpu_available and hw.gpu_backend is not None and batch_size >= 8:
            return f"gpu:{hw.gpu_backend}"
        if hw.numba_available:
            return "numba:cpu"
        if batch_size >= 2 and hw.cpu_count >= 2:
            return "numpy-mp:cpu"
        return "numpy:cpu"

    if requested in ("gpu", "torch-gpu"):
        if hw.gpu_available and hw.gpu_backend is not None:
            return f"gpu:{hw.gpu_backend}"
        hint = (
            'PyTorch is installed without an active CUDA/MPS GPU. Install a CUDA-enabled PyTorch build '
            'or use backend="cpu" / backend="auto".'
            if hw.torch_available
            else 'No GPU backend available. Install GPU support with `pip install -e ".[gpu]"` '
            '(with CUDA wheel on NVIDIA GPUs) or use backend="cpu" / backend="auto".'
        )
        raise RuntimeError(hint)

    if requested in ("cuda", "gpu:cuda"):
        if hw.gpu_backend == "cuda":
            return "gpu:cuda"
        raise RuntimeError(
            'CUDA GPU backend requested, but no CUDA-enabled GPU is available. '
            'Install a CUDA PyTorch build or run with backend="cpu" / backend="auto".'
        )

    if requested in ("mps", "gpu:mps"):
        if hw.gpu_backend == "mps":
            return "gpu:mps"
        raise RuntimeError(
            'Apple MPS GPU backend requested, but MPS is unavailable on this machine. '
            'Use backend="cpu" or backend="auto".'
        )

    if requested in ("cpu", "no-gpu"):
        if hw.numba_available:
            return "numba:cpu"
        if batch_size >= 2 and hw.cpu_count >= 2:
            return "numpy-mp:cpu"
        return "numpy:cpu"

    if requested in ("numba", "numba:cpu"):
        if hw.numba_available:
            return "numba:cpu"
        raise RuntimeError(
            'Numba CPU backend requested, but `numba` is not installed. '
            'Install no-GPU acceleration with `pip install -e ".[cpu]"` or use backend="cpu".'
        )

    if requested in ("torch-cpu", "torch:cpu"):
        if hw.torch_available:
            return "torch:cpu"
        raise RuntimeError(
            'PyTorch CPU backend requested, but `torch` is not installed. '
            'Install with `pip install -e ".[gpu]"` or use backend="cpu".'
        )

    if requested in ("numpy-mp", "numpy-mp:cpu"):
        return "numpy-mp:cpu"

    if requested in ("numpy", "numpy:cpu"):
        return "numpy:cpu"

    raise ValueError(f"unknown backend {requested!r}; expected one of {VALID_BACKENDS}")


def resolve_dtype(
    dtype: str | None,
    resolved_backend: str,
    hardware: HardwareInfo | None = None,
) -> str:
    """Choose compute precision appropriate for the target backend and hardware."""
    hw = detect_hardware() if hardware is None else hardware
    requested = (os.environ.get("ABM_DTYPE", "auto") if dtype is None else dtype).strip().lower()
    if requested == "auto":
        if resolved_backend == "gpu:mps":
            return "float32"
        if resolved_backend == "gpu:cuda":
            return "float64" if hw.gpu_fp64_fast else "float32"
        return "float64"
    if requested not in ("float32", "float64"):
        raise ValueError("dtype must be 'auto', 'float32', or 'float64'")
    if requested == "float64" and resolved_backend == "gpu:mps":
        raise ValueError("Apple MPS does not support float64; use dtype='float32' or backend='cpu'")
    if requested == "float32" and resolved_backend in ("numpy:cpu", "numpy-mp:cpu"):
        raise ValueError(
            f"backend {resolved_backend!r} is the exact float64 reference implementation; "
            "use dtype='float64' (or dtype='auto')"
        )
    return requested


def _normalize_seeds(config: Stage1Config, seeds: Sequence[int] | int) -> tuple[int, ...]:
    if isinstance(seeds, bool):
        raise ValueError("seeds must be a positive integer count or a sequence of nonnegative integer seeds")
    if isinstance(seeds, int):
        if seeds < 1:
            raise ValueError("seed count must be positive")
        return tuple(config.seed + offset for offset in range(seeds))
    normalized: list[int] = []
    for value in seeds:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
            raise ValueError(f"every seed must be a nonnegative integer, got {value!r}")
        normalized.append(int(value))
    if not normalized:
        raise ValueError("seeds sequence must not be empty")
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class BatchSimulationResult:
    """Compact, auditable output container shared across GPU and CPU backends."""

    backend: str
    device: str
    dtype: str
    seeds: tuple[int, ...]
    burn_in_days: int
    population_size: int
    trading_days: int
    prices: FloatArray
    execution_prices: FloatArray
    fundamentals: FloatArray
    volumes: FloatArray
    spreads: FloatArray
    depths: FloatArray
    strategy_counts: IntArray
    max_cash_error: FloatArray
    max_share_error: FloatArray
    elapsed_seconds: float

    @property
    def batch_size(self) -> int:
        return len(self.seeds)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(
            f"{self.backend}:{self.dtype}:{self.burn_in_days}:{self.population_size}:{self.trading_days}".encode(
                "utf-8"
            )
        )
        digest.update(np.asarray(self.seeds, dtype=np.int64).tobytes())
        for name in (
            "prices",
            "execution_prices",
            "fundamentals",
            "volumes",
            "spreads",
            "depths",
            "strategy_counts",
            "max_cash_error",
            "max_share_error",
        ):
            digest.update(np.ascontiguousarray(getattr(self, name)).tobytes())
        return digest.hexdigest()

    def stylized_moments(self) -> FloatArray:
        """Compute the 9 MSM stylized-fact moments for every trajectory after burn-in."""
        from .msm import compute_moments

        out = np.empty((self.batch_size, 9), dtype=np.float64)
        for idx in range(self.batch_size):
            prices_eval = self.prices[idx, self.burn_in_days :]
            returns = np.diff(np.log(prices_eval))
            out[idx] = compute_moments(returns)
        return out

    def summary(self) -> dict[str, object]:
        elapsed = max(self.elapsed_seconds, 1e-9)
        total_agent_days = self.batch_size * self.trading_days * self.population_size
        return {
            "backend": self.backend,
            "device": self.device,
            "dtype": self.dtype,
            "batch_size": self.batch_size,
            "population_size": self.population_size,
            "trading_days": self.trading_days,
            "burn_in_days": self.burn_in_days,
            "mean_final_price": float(np.mean(self.prices[:, -1])),
            "std_final_price": float(np.std(self.prices[:, -1])),
            "mean_daily_volume": float(np.mean(self.volumes)),
            "max_cash_error": float(np.max(self.max_cash_error)),
            "max_share_error": float(np.max(self.max_share_error)),
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "trajectories_per_second": round(self.batch_size / elapsed, 3),
            "million_agent_days_per_second": round(total_agent_days / elapsed / 1e6, 3),
            "fingerprint": self.fingerprint(),
        }

    def write(self, output_dir: str | Path) -> Path:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            destination / "batch_arrays.npz",
            seeds=np.asarray(self.seeds, dtype=np.int64),
            prices=self.prices,
            execution_prices=self.execution_prices,
            fundamentals=self.fundamentals,
            volumes=self.volumes,
            spreads=self.spreads,
            depths=self.depths,
            strategy_counts=self.strategy_counts,
            max_cash_error=self.max_cash_error,
            max_share_error=self.max_share_error,
        )
        (destination / "batch_summary.json").write_text(
            json.dumps(self.summary(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return destination


def simulate_batch(
    config: Stage1Config | str | Path,
    seeds: Sequence[int] | int,
    *,
    backend: str | None = None,
    dtype: str | None = None,
    device: str | None = None,
    workers: int | None = None,
    chunk_size: int | None = None,
) -> BatchSimulationResult:
    """Run a batch of Stage 1 trajectories on GPU or CPU (no-GPU) automatically.

    Parameters
    ----------
    config:
        Validated :class:`Stage1Config` or path to a Stage 1 JSON config file.
    seeds:
        Either an explicit sequence of nonnegative integer seeds or a positive
        integer count ``B`` (expanded to ``range(config.seed, config.seed + B)``).
    backend:
        ``"auto"`` (default, or ``ABM_BACKEND`` env var), ``"gpu"`` / ``"cuda"`` /
        ``"mps"``, ``"cpu"`` / ``"no-gpu"``, ``"numba"``, ``"torch-cpu"``,
        ``"numpy-mp"``, or ``"numpy"``.
    dtype:
        ``"auto"`` (default, or ``ABM_DTYPE`` env var), ``"float32"``, or
        ``"float64"``. Consumer/MPS GPUs default to ``"float32"`` (with float64
        scalar ledger accumulation on CUDA); CPU and datacenter FP64 GPUs default
        to ``"float64"``.
    device:
        Optional explicit PyTorch device string (e.g. ``"cuda:0"``, ``"cuda:1"``,
        ``"mps"``, ``"cpu"``) or ``ABM_DEVICE`` env var.
    workers:
        Optional CPU worker count for ``numpy-mp`` / ``numba``.
    chunk_size:
        Optional explicit GPU batch chunk size; ``None`` auto-sizes from free VRAM.
    """
    cfg = load_stage1_config(config) if isinstance(config, (str, Path)) else config
    seed_tuple = _normalize_seeds(cfg, seeds)
    hw = detect_hardware()
    resolved = resolve_backend(backend, batch_size=len(seed_tuple), hardware=hw)
    resolved_dtype = resolve_dtype(dtype, resolved, hardware=hw)

    if resolved == "numpy:cpu":
        from ._kernels.stage1_cpu import run_stage1_batch_numpy

        return run_stage1_batch_numpy(cfg, seed_tuple)

    if resolved == "numpy-mp:cpu":
        from ._kernels.stage1_cpu import run_stage1_batch_numpy_mp

        return run_stage1_batch_numpy_mp(cfg, seed_tuple, workers=workers)

    if resolved == "numba:cpu":
        from ._kernels.stage1_cpu import run_stage1_batch_numba

        return run_stage1_batch_numba(cfg, seed_tuple, dtype=resolved_dtype, workers=workers)

    if resolved in ("gpu:cuda", "gpu:mps", "torch:cpu"):
        from ._kernels.stage1_gpu import run_stage1_batch_torch

        target_device = device or os.environ.get("ABM_DEVICE")
        if target_device is None:
            if resolved == "gpu:cuda":
                target_device = "cuda:0"
            elif resolved == "gpu:mps":
                target_device = "mps"
            else:
                target_device = "cpu"
        return run_stage1_batch_torch(
            cfg,
            seed_tuple,
            backend_name=resolved,
            device=target_device,
            dtype=resolved_dtype,
            chunk_size=chunk_size,
        )

    raise RuntimeError(f"unhandled resolved backend: {resolved!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect GPU/CPU acceleration support or run a batched Stage 1 simulation."
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="print detected CPU/GPU hardware, installed backends, and exit",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stage1.json"),
        help="Stage 1 JSON configuration",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=16,
        help="number of trajectories to run starting from config.seed",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=None,
        help="optional override for trading_days",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=None,
        help="optional override for population_size",
    )
    parser.add_argument(
        "--backend",
        default=None,
        choices=VALID_BACKENDS,
        help="compute backend (default: auto / ABM_BACKEND)",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=("auto", "float32", "float64"),
        help="floating-point precision (default: auto / ABM_DTYPE)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="explicit PyTorch device such as cuda:0, mps, or cpu",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="CPU worker count for no-GPU parallel execution",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional new output directory for batch_arrays.npz and batch_summary.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.info:
        print(detect_hardware(refresh=True).format_report())
        return 0
    from dataclasses import replace

    cfg = load_stage1_config(args.config)
    overrides: dict[str, object] = {}
    if args.days is not None:
        overrides["trading_days"] = args.days
        if cfg.burn_in_days >= args.days:
            overrides["burn_in_days"] = 0
        overrides["announcements"] = tuple(e for e in cfg.announcements if e.day <= args.days)
    if args.population is not None:
        overrides["population_size"] = args.population
    if overrides:
        cfg = replace(cfg, **overrides)
    result = simulate_batch(
        cfg,
        args.seeds,
        backend=args.backend,
        dtype=args.dtype,
        device=args.device,
        workers=args.workers,
    )
    if args.output is not None:
        result.write(args.output)
    print(json.dumps(result.summary(), ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
