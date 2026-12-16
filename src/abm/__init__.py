"""Auditable artificial financial market primitives."""

from typing import TYPE_CHECKING

from .config import Announcement, Stage1Config, load_stage1_config
from .harness import MarketHarness, SimulationResult, run_stage1
from .manifest import build_run_manifest, sha256_file
from .scenario import SyntheticScenario, load_synthetic_scenario
from .telemetry import (
    NonBlockingQueueSink,
    TelemetryEvent,
    VisualizerConfig,
    read_telemetry,
)
from .schemas import (
    AgentState,
    CompanyState,
    Edge,
    FactorEvent,
    MarketState,
    Message,
    Order,
    RunManifest,
)

if TYPE_CHECKING:
    from .compute import (
        BatchSimulationResult,
        HardwareInfo,
        detect_hardware,
        resolve_backend,
        simulate_batch,
    )

_COMPUTE_EXPORTS = frozenset(
    {
        "BatchSimulationResult",
        "HardwareInfo",
        "detect_hardware",
        "resolve_backend",
        "simulate_batch",
    }
)


def __getattr__(name: str):
    if name in _COMPUTE_EXPORTS:
        from . import compute

        return getattr(compute, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AgentState",
    "Announcement",
    "BatchSimulationResult",
    "CompanyState",
    "Edge",
    "FactorEvent",
    "HardwareInfo",
    "MarketState",
    "MarketHarness",
    "Message",
    "NonBlockingQueueSink",
    "Order",
    "RunManifest",
    "SimulationResult",
    "Stage1Config",
    "SyntheticScenario",
    "TelemetryEvent",
    "VisualizerConfig",
    "build_run_manifest",
    "detect_hardware",
    "load_synthetic_scenario",
    "load_stage1_config",
    "resolve_backend",
    "run_stage1",
    "read_telemetry",
    "sha256_file",
    "simulate_batch",
]
