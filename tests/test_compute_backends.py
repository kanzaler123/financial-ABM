"""Tests for GPU and no-GPU (CPU) hardware-adaptive Stage 1 compute backends."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import sys

import numpy as np
import pytest

from abm import (
    BatchSimulationResult,
    HardwareInfo,
    detect_hardware,
    load_stage1_config,
    resolve_backend,
    simulate_batch,
)
from abm._kernels.stage1_cpu import _pack_stage1_scalars, _run_single_trajectory_scalar
from abm.compute import main as compute_main, resolve_dtype


def _hw(
    *,
    cpu_count: int = 8,
    numba_available: bool = False,
    torch_available: bool = False,
    gpu_available: bool = False,
    gpu_backend: str | None = None,
    gpu_name: str | None = None,
    gpu_fp64_fast: bool = False,
) -> HardwareInfo:
    return HardwareInfo(
        cpu_count=cpu_count,
        numba_available=numba_available,
        numba_version="0.61.0" if numba_available else None,
        torch_available=torch_available,
        torch_version="2.6.0" if torch_available else None,
        gpu_available=gpu_available,
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        gpu_memory_gb=8.0 if gpu_backend == "cuda" else None,
        gpu_fp64_fast=gpu_fp64_fast,
        available_backends=("numpy:cpu",),
        recommended_single_backend="numpy:cpu",
        recommended_batch_backend="numpy:cpu",
    )


def _tiny_config(**overrides: object):
    base = load_stage1_config("configs/stage1.json")
    params: dict[str, object] = {
        "population_size": 40,
        "trading_days": 25,
        "burn_in_days": 5,
        "announcements": (),
    }
    params.update(overrides)
    return replace(base, **params)


def test_backend_resolution_distinguishes_gpu_and_no_gpu() -> None:
    hw_gpu = _hw(
        cpu_count=16,
        numba_available=True,
        torch_available=True,
        gpu_available=True,
        gpu_backend="cuda",
        gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU",
        gpu_fp64_fast=False,
    )
    hw_datacenter = _hw(
        cpu_count=32,
        torch_available=True,
        gpu_available=True,
        gpu_backend="cuda",
        gpu_name="NVIDIA H100",
        gpu_fp64_fast=True,
    )
    hw_mps = _hw(
        cpu_count=10,
        torch_available=True,
        gpu_available=True,
        gpu_backend="mps",
        gpu_name="Apple Silicon MPS",
        gpu_fp64_fast=False,
    )
    hw_cpu_numba = _hw(cpu_count=16, numba_available=True)
    hw_cpu_bare = _hw(cpu_count=16)
    hw_cpu_single = _hw(cpu_count=1)

    # Auto mode: GPU for large batches, CPU for tiny runs
    assert resolve_backend("auto", batch_size=16, hardware=hw_gpu) == "gpu:cuda"
    assert resolve_backend("auto", batch_size=1, hardware=hw_gpu) == "numba:cpu"
    assert resolve_backend("auto", batch_size=16, hardware=hw_mps) == "gpu:mps"
    assert resolve_backend("auto", batch_size=16, hardware=hw_cpu_numba) == "numba:cpu"
    assert resolve_backend("auto", batch_size=4, hardware=hw_cpu_bare) == "numpy-mp:cpu"
    assert resolve_backend("auto", batch_size=1, hardware=hw_cpu_bare) == "numpy:cpu"
    assert resolve_backend("auto", batch_size=4, hardware=hw_cpu_single) == "numpy:cpu"

    # Explicit no-GPU mode never touches GPU even when GPU exists
    assert resolve_backend("cpu", batch_size=64, hardware=hw_gpu) == "numba:cpu"
    assert resolve_backend("no-gpu", batch_size=64, hardware=hw_datacenter) == "numpy-mp:cpu"
    assert resolve_backend("no-gpu", batch_size=1, hardware=hw_datacenter) == "numpy:cpu"

    # Explicit GPU mode works when available and gives actionable error when missing
    assert resolve_backend("gpu", batch_size=1, hardware=hw_gpu) == "gpu:cuda"
    assert resolve_backend("gpu", batch_size=1, hardware=hw_mps) == "gpu:mps"
    with pytest.raises(RuntimeError, match=r"\.\[gpu\]"):
        resolve_backend("gpu", batch_size=8, hardware=hw_cpu_bare)
    with pytest.raises(RuntimeError, match=r"\.\[cpu\]"):
        resolve_backend("numba", batch_size=8, hardware=hw_cpu_bare)
    with pytest.raises(ValueError, match="unknown backend"):
        resolve_backend("tpu-magic", batch_size=4, hardware=hw_cpu_bare)

    # Dtype auto selection & validation
    assert resolve_dtype("auto", "gpu:cuda", hw_gpu) == "float32"
    assert resolve_dtype("auto", "gpu:cuda", hw_datacenter) == "float64"
    assert resolve_dtype("auto", "gpu:mps", hw_mps) == "float32"
    assert resolve_dtype("auto", "numba:cpu", hw_cpu_numba) == "float64"
    assert resolve_dtype("auto", "numpy:cpu", hw_cpu_bare) == "float64"
    with pytest.raises(ValueError, match="MPS"):
        resolve_dtype("float64", "gpu:mps", hw_mps)
    with pytest.raises(ValueError, match="float64 reference"):
        resolve_dtype("float32", "numpy:cpu", hw_cpu_bare)


def test_env_var_overrides_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ABM_BACKEND", "numpy")
    assert resolve_backend(None, batch_size=32, hardware=_hw(cpu_count=16, numba_available=True)) == "numpy:cpu"


def test_numpy_and_numpy_mp_are_bit_exact() -> None:
    cfg = _tiny_config(learning_enabled=True, learning_interval=10)
    seeds = [101, 102, 103]
    seq = simulate_batch(cfg, seeds, backend="numpy")
    par = simulate_batch(cfg, seeds, backend="numpy-mp", workers=2)
    assert isinstance(seq, BatchSimulationResult)
    assert seq.backend == "numpy:cpu"
    assert par.backend == "numpy-mp:cpu"
    np.testing.assert_array_equal(seq.prices, par.prices)
    np.testing.assert_array_equal(seq.execution_prices, par.execution_prices)
    np.testing.assert_array_equal(seq.fundamentals, par.fundamentals)
    np.testing.assert_array_equal(seq.volumes, par.volumes)
    np.testing.assert_array_equal(seq.spreads, par.spreads)
    np.testing.assert_array_equal(seq.depths, par.depths)
    np.testing.assert_array_equal(seq.strategy_counts, par.strategy_counts)
    assert float(np.max(seq.max_cash_error)) < 1e-6
    assert float(np.max(seq.max_share_error)) < 1e-8


def test_fused_scalar_cpu_kernel_conservation_and_determinism() -> None:
    """Validate the Numba-compatible scalar kernel even when Numba is not installed."""
    configs = [
        _tiny_config(learning_enabled=True, learning_interval=10),
        _tiny_config(
            fundamental_process="garch_t",
            fundamental_shock_df=6.0,
            fundamental_arch=0.1,
            fundamental_garch=0.8,
            reference_position_basis="notional",
            liquidity_depth_basis="notional",
            value_order_constraint="valuation_direction",
            value_inventory_control="budget_priority",
            permanent_impact_basis="net_shares",
        ),
    ]
    def _run_scalar(cfg) -> tuple[np.ndarray, np.ndarray, float, float]:
        fparams, iparams, ann_deltas = _pack_stage1_scalars(cfg)
        t = cfg.trading_days
        prices = np.empty(t + 1, dtype=np.float64)
        exec_p = np.empty(t, dtype=np.float64)
        fund = np.empty(t + 1, dtype=np.float64)
        vol = np.empty(t, dtype=np.float64)
        spr = np.empty(t, dtype=np.float64)
        dep = np.empty(t, dtype=np.float64)
        sc = np.empty((t + 1, 3), dtype=np.int64)
        ce, se = _run_single_trajectory_scalar(42, fparams, iparams, ann_deltas, prices, exec_p, fund, vol, spr, dep, sc)
        return prices, sc, ce, se

    for cfg in configs:
        p1, sc1, ce1, se1 = _run_scalar(cfg)
        p2, sc2, ce2, se2 = _run_scalar(cfg)
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_array_equal(sc1, sc2)
        assert np.all(np.isfinite(p1)) and np.all(p1 > 0.0)
        assert ce1 < 1e-5 and se1 < 1e-7
        assert ce1 == ce2 and se1 == se2


def test_core_only_detection_avoids_importing_missing_optional_libs() -> None:
    hw = detect_hardware(refresh=True)
    assert hw.cpu_count >= 1
    assert "numpy:cpu" in hw.available_backends
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules
    if importlib.util.find_spec("numba") is None:
        assert "numba" not in sys.modules


def test_compute_cli_info_and_batch_write(tmp_path, capsys) -> None:
    assert compute_main(["--info"]) == 0
    out_info = capsys.readouterr().out
    assert "CPU cores:" in out_info
    assert "Available backends:" in out_info

    out_dir = tmp_path / "batch_out"
    rc = compute_main(
        [
            "--config",
            "configs/stage1.json",
            "--seeds",
            "2",
            "--days",
            "15",
            "--population",
            "30",
            "--backend",
            "numpy",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "numpy:cpu"
    assert payload["batch_size"] == 2
    assert (out_dir / "batch_arrays.npz").is_file()
    assert (out_dir / "batch_summary.json").is_file()


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch optional [gpu] extra not installed")
def test_torch_cpu_and_gpu_backends_determinism_and_conservation() -> None:
    cfg = _tiny_config(
        learning_enabled=True,
        learning_interval=10,
        reference_position_basis="notional",
        liquidity_depth_basis="notional",
        value_order_constraint="valuation_direction",
        value_inventory_control="budget_priority",
    )
    r1 = simulate_batch(cfg, [11, 12, 13, 14], backend="torch-cpu", dtype="float64", chunk_size=2)
    r2 = simulate_batch(cfg, [11, 12, 13, 14], backend="torch-cpu", dtype="float64", chunk_size=2)
    assert r1.fingerprint() == r2.fingerprint()
    assert np.all(np.isfinite(r1.prices)) and np.all(r1.prices > 0.0)
    assert float(np.max(r1.max_cash_error)) < 1e-5
    assert float(np.max(r1.max_share_error)) < 1e-7

    hw = detect_hardware(refresh=True)
    if hw.gpu_available:
        g1 = simulate_batch(cfg, [11, 12, 13, 14, 15], backend="gpu", dtype="float32", chunk_size=3)
        g2 = simulate_batch(cfg, [11, 12, 13, 14, 15], backend="gpu", dtype="float32", chunk_size=3)
        assert g1.backend.startswith("gpu:")
        assert g1.fingerprint() == g2.fingerprint()
        assert np.all(np.isfinite(g1.prices)) and np.all(g1.prices > 0.0)
        # Relative conservation error well below 1e-4 even in fp32
        initial_cash = cfg.population_size * cfg.initial_agent_cash + cfg.market_maker_cash
        assert float(np.max(g1.max_cash_error)) / initial_cash < 1e-4
        if hw.gpu_backend == "cuda":
            g64 = simulate_batch(cfg, [11, 12], backend="gpu", dtype="float64")
            assert float(np.max(g64.max_cash_error)) < 1e-5
            assert float(np.max(g64.max_share_error)) < 1e-7
            # Explicitly exercise the CUDA Graph steady-state path (days > trend_long_lookback_max)
            cfg_graph = _tiny_config(trading_days=140, burn_in_days=10, learning_enabled=True, learning_interval=20)
            cg1 = simulate_batch(cfg_graph, [1, 2, 3, 4], backend="gpu", dtype="float32")
            cg2 = simulate_batch(cfg_graph, [1, 2, 3, 4], backend="gpu", dtype="float32")
            assert cg1.fingerprint() == cg2.fingerprint()
            assert np.all(np.isfinite(cg1.prices)) and np.all(cg1.prices > 0.0)
            assert np.all(cg1.strategy_counts.sum(axis=2) == cfg_graph.population_size)
