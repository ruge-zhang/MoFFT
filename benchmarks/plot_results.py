#!/usr/bin/env python3
"""Plot one or two benchmark result files without bundling private data.

The default layout is the compact two-column view used by the original
command line interface.  ``--layout overall`` adds the four-column physical
platform view used by the README: FP64 powers of two, FP64 non-powers of two,
FP32 powers of two, and FP32 non-powers of two.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path


GFLOPS_RE = re.compile(
    r"GFLOPS\s+(fp\d+)\s+(\S+)\s+n=(\d+)\s+gflops=([0-9.eE+-]+)"
)


def _pick_implementation(payload: dict, precision: str, candidates: tuple[str, ...]) -> str:
    available = {
        result["implementation"]
        for result in payload["results"]
        if result["precision"] == precision
    }
    for candidate in candidates:
        if candidate in available:
            return candidate
    names = ", ".join(sorted(available)) or "none"
    raise ValueError(
        f"no supported implementation for {precision}; available: {names}"
    )


def _nice_ylim(vmax: float, min_top: float = 0.0) -> tuple[float, list[float]]:
    """Choose a clean upper y-limit and evenly spaced major ticks."""
    target = max(1.0, vmax * 1.12, min_top)
    candidates = [
        (20, 5),
        (25, 5),
        (30, 10),
        (40, 10),
        (45, 15),
        (50, 10),
        (60, 15),
        (60, 20),
        (80, 20),
        (100, 20),
        (120, 20),
        (140, 20),
        (160, 40),
        (200, 50),
    ]
    # Prefer (60, 20) for Apple M4/M5 FP64 (~50 GFLOP/s) and (60, 15) for ~46 GFLOP/s.
    if 47.0 <= vmax <= 54.0 and target <= 60.0:
        return 60.0, [0, 20, 40, 60]
    for top, step in candidates:
        if top >= target:
            return float(top), list(range(0, top + 1, step))
    top = int(((target // 50) + 1) * 50)
    step = max(25, top // 4)
    return float(top), list(range(0, top + 1, step))


def _plot_overall(payloads: list[dict], labels: list[str], output: Path) -> None:
    """Render the four-column physical-platform figure."""
    import matplotlib.pyplot as plt
    import numpy as np

    if not payloads:
        raise ValueError("--layout overall requires at least one --results file")

    columns = (
        ("fp64", False, "FP64, powers of two"),
        ("fp64", True, "FP64, non-powers"),
        ("fp32", False, "FP32, powers of two"),
        ("fp32", True, "FP32, non-powers"),
    )
    n_rows = len(payloads)
    fig_h = {1: 3.5, 2: 6.2, 3: 8.8}.get(n_rows, 2.8 * n_rows + 0.6)

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Avenir Next", "Arial", "DejaVu Sans"],
    }
    with plt.rc_context(rc):
        figure, axes = plt.subplots(
            n_rows, len(columns),
            figsize=(13.6, fig_h),
            constrained_layout=False,
            squeeze=False,
            facecolor="#FFFFFF",
        )
        handles = {}

        # Precompute series per (row, col) so powers-of-two and non-powers share
        # a unified y-scale per (row, precision) with headroom for top-left labels.
        panel_data: dict[tuple[int, int], tuple[list[int], dict[int, float], dict[int, float]]] = {}
        row_prec_max: dict[tuple[int, str], float] = {}
        row_col0_head: dict[int, float] = {}

        for row, payload in enumerate(payloads):
            for col, (precision, non_power, _title) in enumerate(columns):
                mofft = _pick_implementation(payload, precision, ("mofft", "MoFFT"))
                baseline_candidates = (
                    ("fftw-3.3.11-neon", "fftw-3.3.11", "fftw-neon", "fftw")
                    if precision == "fp32" else
                    ("fftw-3.3.11", "fftw", "fftw-scalar")
                )
                fftw = _pick_implementation(payload, precision, baseline_candidates)
                mofft_ns = {
                    int(result["n"]): float(result["gflops"])
                    for result in payload["results"]
                    if result["precision"] == precision
                    and result["implementation"] == mofft
                }
                fftw_ns = {
                    int(result["n"]): float(result["gflops"])
                    for result in payload["results"]
                    if result["precision"] == precision
                    and result["implementation"] == fftw
                }
                sizes = sorted(set(mofft_ns) & set(fftw_ns))
                sizes = [
                    n for n in sizes
                    if n != 144 and ((n & (n - 1)) != 0) == non_power
                ]
                panel_data[(row, col)] = (sizes, mofft_ns, fftw_ns)
                if sizes:
                    vals = [mofft_ns[n] for n in sizes] + [fftw_ns[n] for n in sizes]
                    key = (row, precision)
                    row_prec_max[key] = max(row_prec_max.get(key, 0.0), max(vals))
                    if col == 0:
                        head_vals = [mofft_ns[n] for n in sizes[:3]]
                        row_col0_head[row] = max(head_vals) if head_vals else 0.0

        for row, label in enumerate(labels):
            for col, (precision, _non_power, title) in enumerate(columns):
                ax = axes[row, col]
                ax.set_facecolor("#FFFFFF")
                sizes, mofft_ns, fftw_ns = panel_data[(row, col)]
                if not sizes:
                    ax.set_visible(False)
                    continue
                xs = np.arange(len(sizes))
                h_m = ax.plot(
                    xs,
                    [mofft_ns[n] for n in sizes],
                    label="MoFFT",
                    color="#3B5BDB",
                    linestyle="-",
                    linewidth=2.2,
                    marker="D",
                    markersize=5.7,
                    markerfacecolor="#4C6EF5",
                    markeredgecolor="#1E3A8A",
                    markeredgewidth=0.95,
                    zorder=4,
                )[0]
                handles["mofft"] = h_m
                h_f = ax.plot(
                    xs,
                    [fftw_ns[n] for n in sizes],
                    label="FFTW 3.3.11",
                    color="#64748B",
                    linestyle=(0, (3.2, 2.0)),
                    linewidth=1.8,
                    marker="^",
                    markersize=5.9,
                    markerfacecolor="#FFFFFF",
                    markeredgecolor="#475569",
                    markeredgewidth=1.4,
                    zorder=3,
                )[0]
                handles["fftw"] = h_f

                vmax = row_prec_max.get((row, precision), 1.0)
                min_top = row_col0_head.get(row, 0.0) * 1.18 if precision == "fp64" else 0.0
                ytop, yticks = _nice_ylim(vmax, min_top=min_top)
                ax.set_ylim(0, ytop)
                ax.set_yticks(yticks)
                ax.set_xticks(
                    xs, [str(n) for n in sizes],
                    rotation=55, ha="right", rotation_mode="anchor",
                )
                ax.grid(axis="y", linestyle="--", linewidth=0.7,
                        color="#CBD5E1", alpha=0.85, zorder=1)
                ax.tick_params(direction="out", labelsize=10.5, pad=2.5, colors="#1E293B")
                ax.tick_params(axis="x", labelsize=10.0)
                for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                    lbl.set_fontweight("bold")
                if row == 0:
                    ax.set_title(title, pad=7.5, fontsize=12.5, fontweight="bold", color="#0F172A")
                if row < n_rows - 1:
                    ax.tick_params(axis="x", labelbottom=False)
                else:
                    ax.set_xlabel("N", fontsize=11.8, fontweight="bold", color="#1E293B", labelpad=4.0)
                if col == 0:
                    ax.set_ylabel("GFLOP/s", fontsize=11.8, fontweight="bold", color="#1E293B", labelpad=5.0)
                    ax.text(
                        0.036, 0.955, f"({chr(97 + row)}) {label}",
                        transform=ax.transAxes, ha="left", va="top",
                        fontsize=11.5, fontweight="bold", color="#0F172A",
                        bbox={"facecolor": "#FFFFFF", "alpha": 0.86, "edgecolor": "none", "pad": 1.6},
                        zorder=5,
                    )
                for spine in ax.spines.values():
                    spine.set_linewidth(0.85)
                    spine.set_edgecolor("#64748B")

        order = [("mofft", "MoFFT"), ("fftw", "FFTW 3.3.11")]
        legend = figure.legend(
            [handles[key] for key, _ in order if key in handles],
            [name for key, name in order if key in handles],
            loc="upper center", ncol=2, frameon=False,
            bbox_to_anchor=(0.5, 0.992), fontsize=13.0,
            handlelength=2.5, markerscale=1.15, columnspacing=2.2,
        )
        for text in legend.get_texts():
            text.set_fontweight("bold")
            text.set_color("#0F172A")
        top_margin = 0.915 if n_rows >= 3 else 0.88
        bottom_margin = 0.135 if n_rows >= 3 else 0.20
        figure.subplots_adjust(
            left=0.058, right=0.994, top=top_margin, bottom=bottom_margin,
            wspace=0.15, hspace=0.13,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=220, bbox_inches="tight", metadata={})
        plt.close(figure)


def load_results(path: Path) -> dict:
    text = path.read_text(errors="replace")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        results = [
            {
                "precision": match.group(1),
                "implementation": match.group(2),
                "n": int(match.group(3)),
                "gflops": float(match.group(4)),
            }
            for match in GFLOPS_RE.finditer(text)
        ]
        if not results:
            raise ValueError(f"{path} is neither benchmark JSON nor a GFLOPS log")
        return {"results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, action="append", required=True,
                        help="benchmark JSON or captured GFLOPS log; repeat to compare platforms")
    parser.add_argument("--label", action="append",
                        help="panel label matching each --results argument")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--layout", choices=("compact", "overall"), default="compact",
        help="plot layout; default preserves the original two-column view",
    )
    args = parser.parse_args()
    import matplotlib.pyplot as plt

    labels = args.label or [path.stem for path in args.results]
    if len(labels) != len(args.results):
        parser.error("provide either zero labels or one --label per --results")
    payloads = [load_results(path) for path in args.results]
    if args.layout == "overall":
        _plot_overall(payloads, labels, args.output)
        return

    fig, axes = plt.subplots(len(payloads), 2, figsize=(12, 3.5 * len(payloads)),
                             constrained_layout=True, squeeze=False)
    for row, (payload, panel_label) in enumerate(zip(payloads, labels)):
        for col, precision in enumerate(("fp32", "fp64")):
            ax = axes[row, col]
            implementations = sorted({result["implementation"]
                                      for result in payload["results"]})
            for implementation in implementations:
                values = sorted(
                    (result for result in payload["results"]
                     if result["precision"] == precision and
                     result["implementation"] == implementation),
                    key=lambda result: result["n"])
                if values:
                    ax.plot([result["n"] for result in values],
                            [result["gflops"] for result in values], "o-",
                            label=implementation)
            ax.set(title=f"{panel_label} — {precision.upper()}", xscale="log",
                   xlabel="FFT length", ylabel="GFLOP/s")
            ax.grid(True, alpha=.25)
            ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
