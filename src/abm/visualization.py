"""Reproducible static visualizations for a completed Stage 1 run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#E5E7EB"
BLUE = "#2F5D8C"
GOLD = "#C9941A"
ORANGE = "#D97706"
PINK = "#B65378"
OLIVE = "#788542"
STRATEGY_COLORS = {"value": BLUE, "trend": GOLD, "noise": PINK}
STRATEGY_HATCHES = {"value": "", "trend": "//", "noise": ".."}
_MICROSTRUCTURE_KEYS = {
    "execution_prices", "spreads", "depths", "order_flow_imbalance",
    "order_flow_surprise", "permanent_impacts", "transient_impacts",
}


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_arrays(run_path: Path, keys: Sequence[str], cached: dict[str, np.ndarray] | None) -> tuple[np.ndarray, ...]:
    if cached is not None:
        return tuple(cached[k] for k in keys)
    with np.load(run_path / "state_arrays.npz") as arrays:
        return tuple(arrays[k] for k in keys)


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 12,
        "axes.titleweight": "bold", "font.family": "DejaVu Sans", "font.size": 9,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def _finish_axis(
    axis: plt.Axes,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    legend_loc: str | None = None,
    legend_ncols: int = 1,
) -> None:
    if title is not None:
        axis.set_title(title)
    if xlabel is not None:
        axis.set_xlabel(xlabel)
    if ylabel is not None:
        axis.set_ylabel(ylabel)
    if legend_loc is not None:
        axis.legend(loc=legend_loc, ncols=legend_ncols)
    axis.grid(axis="y", alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _setup_figure(
    rows: int, cols: int, figsize: tuple[float, float], title: str,
    *, subtitle: str | None = None, adjust: dict[str, float] | None = None, title_y: float = 0.97,
) -> tuple[plt.Figure, np.ndarray]:
    _apply_style()
    figure, axes = plt.subplots(rows, cols, figsize=figsize)
    if adjust:
        figure.subplots_adjust(**adjust)
    figure.suptitle(title, x=0.025, y=title_y, ha="left", fontsize=18, fontweight="bold", color=INK)
    if subtitle:
        figure.text(0.025, 0.925, subtitle, ha="left", va="top", color=MUTED, fontsize=10)
    return figure, axes


def _save_figure(figure: plt.Figure, base_path: Path) -> tuple[Path, Path]:
    png_path, svg_path = base_path.with_suffix(".png"), base_path.with_suffix(".svg")
    figure.savefig(png_path, dpi=180, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)
    return png_path, svg_path


def plot_stage1_overview(
    run_dir: str | Path,
    *,
    _arrays: dict[str, np.ndarray] | None = None,
    _learning_audits: list[object] | None = None,
) -> tuple[Path, Path]:
    """Plot market path, activity, strategy composition, and invariants."""
    run_path = Path(run_dir)
    config = _load_json(run_path / "config.json")
    if not isinstance(config, dict):
        raise TypeError("config.json must contain an object")
    prices, fundamentals, volumes, total_cash, total_shares, counts = _load_arrays(
        run_path, ("prices", "fundamentals", "volumes", "total_cash", "total_shares", "strategy_counts"), _arrays
    )
    days = np.arange(prices.size)
    trade_days = np.arange(1, prices.size)
    composition = counts / counts.sum(axis=1, keepdims=True)
    cash_err = np.maximum(np.abs(total_cash - total_cash[0]) / total_cash[0], 1e-18)
    share_err = np.maximum(np.abs(total_shares - total_shares[0]) / total_shares[0], 1e-18)

    figure, axes = _setup_figure(
        2, 2, (14, 9), "Stage 1 Artificial Market — Simulation Overview",
        subtitle=f"{config['population_size']:,} traders · {config['trading_days']} daily steps · seed {config['seed']}",
        adjust={"left": 0.075, "right": 0.98, "bottom": 0.07, "top": 0.86, "hspace": 0.34, "wspace": 0.16},
    )

    price_ax = axes[0, 0]
    price_ax.plot(days, prices, color=BLUE, linewidth=2.2, label="Market price")
    price_ax.plot(days, fundamentals, color=GOLD, linewidth=1.8, linestyle="--", label="Fundamental value")
    for ann in config["announcements"]:
        day = int(ann["day"])
        price_ax.axvline(day, color=MUTED, linewidth=0.8, linestyle=":")
        price_ax.annotate(f"{float(ann['fundamental_delta']):+g}", xy=(day, fundamentals[day]),
                          xytext=(0, 8), textcoords="offset points", ha="center", color=MUTED, fontsize=8)
    _finish_axis(price_ax, title="Market price and fundamental value", xlabel="Trading day", ylabel="Price level",
                 legend_loc="upper left", legend_ncols=2)

    vol_ax = axes[0, 1]
    if trade_days.size <= 60:
        vol_ax.bar(trade_days, volumes, width=1.0, color=ORANGE, edgecolor="#9A5504", linewidth=0.2)
    else:
        vol_ax.fill_between(trade_days, 0.0, volumes, step="mid", color=ORANGE, edgecolor="#9A5504", linewidth=0.25)
    vol_ax.axhline(float(volumes.mean()), color=INK, linestyle="--", linewidth=1.2, label=f"Mean {volumes.mean():.1f}")
    _finish_axis(vol_ax, title="Executed trading volume", xlabel="Trading day", ylabel="Shares per day", legend_loc="upper right")

    strat_ax = axes[1, 0]
    strat_ax.stackplot(
        days, composition[:, 0], composition[:, 1], composition[:, 2],
        labels=("Value", "Trend", "Noise"),
        colors=(STRATEGY_COLORS["value"], STRATEGY_COLORS["trend"], STRATEGY_COLORS["noise"]),
        alpha=0.88, linewidth=0.6, edgecolor="white",
    )
    for audit in (_load_json(run_path / "learning_audit.json") if _learning_audits is None else _learning_audits):
        strat_ax.axvline(int(audit["day"]), color=INK, linestyle=":", linewidth=0.8, alpha=0.7)
    strat_ax.set_ylim(0, 1)
    strat_ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    _finish_axis(
        strat_ax,
        title="Strategy composition" + (" after Logit updates" if bool(config.get("learning_enabled", False)) else " (fixed population)"),
        xlabel="Trading day", ylabel="Share of traders", legend_loc="upper left", legend_ncols=3,
    )

    inv_ax = axes[1, 1]
    inv_ax.plot(days, cash_err, color=OLIVE, linewidth=1.7, label="Cash relative error")
    inv_ax.plot(days, share_err, color=BLUE, linewidth=1.5, linestyle="--", label="Share relative error")
    inv_ax.set_yscale("log")
    _finish_axis(inv_ax, title="Accounting conservation error", xlabel="Trading day",
                 ylabel="Absolute relative error (log scale)", legend_loc="upper left")
    return _save_figure(figure, run_path / "stage1_overview")


def plot_learning_diagnostics(
    run_dir: str | Path, *, _learning_audits: list[object] | None = None,
) -> tuple[Path, Path]:
    """Plot strategy fitness and the resulting Logit probabilities."""
    run_path = Path(run_dir)
    audits = _load_json(run_path / "learning_audit.json") if _learning_audits is None else _learning_audits
    if not isinstance(audits, list) or not audits:
        raise ValueError("learning_audit.json contains no learning updates")
    update_days = np.array([int(a["day"]) for a in audits])
    names = ("value", "trend", "noise")
    fitness = {n: np.array([float(a["mean_fitness_by_strategy"][n]) if a["mean_fitness_by_strategy"][n] is not None else np.nan for a in audits]) for n in names}
    probs = {n: np.array([float(a["choice_probabilities"][n]) for a in audits]) for n in names}

    figure, axes = _setup_figure(
        2, 1, (12, 9), "Stage 1 Logit Imitation — Learning Diagnostics",
        subtitle="Mean strategy fitness drives the probability used to redraw trader strategies every 60 days.",
        adjust={"left": 0.08, "right": 0.98, "bottom": 0.07, "top": 0.85, "hspace": 0.36},
    )
    positions = np.arange(update_days.size)
    tick_labels = [f"Day {day}" for day in update_days]

    fit_ax = axes[0]
    for index, name in enumerate(names):
        fit_ax.bar(positions + (index - 1) * 0.24, fitness[name], 0.24, label=name.title(),
                   color=STRATEGY_COLORS[name], edgecolor=INK, linewidth=0.5, hatch=STRATEGY_HATCHES[name])
    fit_ax.axhline(0, color=INK, linewidth=1)
    fit_ax.set_xticks(positions, tick_labels)
    _finish_axis(fit_ax, title="Mean fitness by strategy at each update", ylabel="Fitness per trading day",
                 legend_loc="lower left", legend_ncols=3)

    prob_ax = axes[1]
    bottom = np.zeros(update_days.size)
    for name in names:
        prob_ax.bar(positions, probs[name], bottom=bottom, width=0.62, label=name.title(),
                    color=STRATEGY_COLORS[name], edgecolor="white", linewidth=0.8, hatch=STRATEGY_HATCHES[name])
        bottom += probs[name]
    prob_ax.set_xticks(positions, tick_labels)
    prob_ax.set_ylim(0, 1)
    prob_ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    _finish_axis(prob_ax, title="Logit strategy-choice probability", ylabel="Probability",
                 legend_loc="upper center", legend_ncols=3)
    return _save_figure(figure, run_path / "stage1_learning")


def plot_microstructure_diagnostics(
    run_dir: str | Path, *, _arrays: dict[str, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    """Plot persisted quote, depth, order-flow, and impact diagnostics."""
    run_path = Path(run_dir)
    prices, exec_p, spreads, depths, ofi, ofi_surp, perm, trans = _load_arrays(
        run_path,
        ("prices", "execution_prices", "spreads", "depths", "order_flow_imbalance",
         "order_flow_surprise", "permanent_impacts", "transient_impacts"),
        _arrays,
    )
    days = np.arange(1, prices.size)
    figure, axes = _setup_figure(2, 2, (14, 9), "Stage 1 Quasi-Order-Book — Microstructure Diagnostics", title_y=0.98)

    axes[0, 0].plot(days, prices[1:], color=BLUE, linewidth=1.8, label="Mid")
    axes[0, 0].plot(days, exec_p, color=ORANGE, linewidth=0.8, alpha=0.8, label="Execution")
    _finish_axis(axes[0, 0], title="Mid and execution price", xlabel="Trading day", ylabel="Price", legend_loc="upper left")

    liq_ax = axes[0, 1]
    liq_ax.plot(days, spreads / prices[1:] * 1e4, color=PINK, linewidth=1.2)
    depth_ax = liq_ax.twinx()
    depth_ax.plot(days, depths, color=OLIVE, linewidth=1.0, alpha=0.7)
    depth_ax.set_ylabel("Quoted depth", color=OLIVE)
    _finish_axis(liq_ax, title="Bid-ask spread", xlabel="Trading day", ylabel="Basis points")

    axes[1, 0].plot(days, ofi, color=BLUE, linewidth=1.0, label="OFI")
    axes[1, 0].plot(days, ofi_surp, color=GOLD, linewidth=0.9, alpha=0.8, label="Unexpected OFI")
    axes[1, 0].axhline(0.0, color=MUTED, linewidth=0.8)
    _finish_axis(axes[1, 0], title="Order-flow imbalance", xlabel="Trading day", ylabel="Normalized imbalance", legend_loc="upper left")

    axes[1, 1].plot(days, perm, color=BLUE, linewidth=1.0, label="Permanent impact")
    axes[1, 1].plot(days, trans, color=ORANGE, linewidth=1.0, label="Transient state")
    axes[1, 1].axhline(0.0, color=MUTED, linewidth=0.8)
    _finish_axis(axes[1, 1], title="Price-impact decomposition", xlabel="Trading day", ylabel="Log-price impact", legend_loc="upper left")

    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return _save_figure(figure, run_path / "stage1_microstructure")


def create_stage1_visualizations(run_dir: str | Path) -> tuple[Path, ...]:
    run_path = Path(run_dir)
    with np.load(run_path / "state_arrays.npz") as arrays:
        loaded = {key: arrays[key] for key in arrays.files}
    audits = _load_json(run_path / "learning_audit.json")
    audits_list = audits if isinstance(audits, list) else []
    overview = plot_stage1_overview(run_path, _arrays=loaded, _learning_audits=audits_list)
    micro = plot_microstructure_diagnostics(run_path, _arrays=loaded) if _MICROSTRUCTURE_KEYS.issubset(loaded) else ()
    learning = plot_learning_diagnostics(run_path, _learning_audits=audits_list) if audits_list else ()
    return (*overview, *micro, *learning)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="completed Stage 1 output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for path in create_stage1_visualizations(args.run_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
