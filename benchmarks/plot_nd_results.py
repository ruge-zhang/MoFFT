#!/usr/bin/env python3
"""Plot 2D and 3D MoFFT vs FFTW benchmark results in the 4-column README style.

Row (a): 2D Complex FFT (FP64 powers of two, FP64 non-powers, FP32 powers of two, FP32 non-powers)
Row (b): 3D Complex FFT (FP64 powers of two, FP64 non-powers, FP32 powers of two, FP32 non-powers)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pick_implementation(rows: list[dict], precision: str, candidates: tuple[str, ...]) -> str | None:
    available = {r["implementation"] for r in rows if r["precision"] == precision}
    for cand in candidates:
        if cand in available:
            return cand
    return None


def _nice_ylim(vmax: float, min_top: float = 0.0) -> tuple[float, list[float]]:
    target = max(1.0, vmax * 1.15, min_top)
    candidates = [
        (16, 4),
        (20, 5),
        (25, 5),
        (30, 10),
        (40, 10),
        (45, 15),
        (50, 10),
        (60, 15),
        (80, 20),
        (100, 20),
        (120, 20),
        (140, 20),
    ]
    for top, step in candidates:
        if top >= target:
            return float(top), list(range(0, top + 1, step))
    top = int(((target // 50) + 1) * 50)
    step = max(25, top // 4)
    return float(top), list(range(0, top + 1, step))


def plot_nd(payload: dict, label: str, output: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    rows = payload["results"]
    dims_present = [d for d in (2, 3) if any(int(r["dim"]) == d for r in rows)]
    if not dims_present:
        raise ValueError("no 2D or 3D results found in JSON payload")

    columns = (
        ("fp64", False, "FP64, powers of two"),
        ("fp64", True, "FP64, non-powers"),
        ("fp32", False, "FP32, powers of two"),
        ("fp32", True, "FP32, non-powers"),
    )

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Avenir Next", "Arial", "DejaVu Sans"],
    }
    with plt.rc_context(rc):
        figure, axes = plt.subplots(
            len(dims_present),
            len(columns),
            figsize=(13.6, 6.6 if len(dims_present) == 2 else 3.6),
            constrained_layout=False,
            squeeze=False,
            facecolor="#FFFFFF",
        )
        handles = {}

        panel_data: dict[tuple[int, int], tuple[list[str], dict[str, tuple[int, float]], dict[str, tuple[int, float]]]] = {}
        row_prec_max: dict[tuple[int, str], float] = {}
        row_col0_head: dict[int, float] = {}

        for row_idx, dim in enumerate(dims_present):
            dim_rows = [r for r in rows if int(r["dim"]) == dim]
            for col_idx, (precision, non_power, _title) in enumerate(columns):
                mofft_impl = _pick_implementation(dim_rows, precision, ("mofft", "MoFFT"))
                fftw_candidates = (
                    ("fftw-3.3.11-neon", "fftw-3.3.11", "fftw-neon", "fftw")
                    if precision == "fp32"
                    else ("fftw-3.3.11", "fftw", "fftw-scalar")
                )
                fftw_impl = _pick_implementation(dim_rows, precision, fftw_candidates)

                mofft_map = {
                    r["shape"]: (int(r["n"]), float(r["gflops"]))
                    for r in dim_rows
                    if r["precision"] == precision
                    and r["implementation"] == mofft_impl
                    and bool(r["non_power"]) == non_power
                }
                fftw_map = {
                    r["shape"]: (int(r["n"]), float(r["gflops"]))
                    for r in dim_rows
                    if fftw_impl
                    and r["precision"] == precision
                    and r["implementation"] == fftw_impl
                    and bool(r["non_power"]) == non_power
                }
                common = sorted(
                    (set(mofft_map) & set(fftw_map)) if fftw_map else set(mofft_map),
                    key=lambda s: (mofft_map[s][0], s),
                )
                panel_data[(row_idx, col_idx)] = (common, mofft_map, fftw_map)
                if common:
                    vals = [mofft_map[s][1] for s in common]
                    if fftw_map:
                        vals.extend(fftw_map[s][1] for s in common)
                    key = (row_idx, precision)
                    row_prec_max[key] = max(row_prec_max.get(key, 0.0), max(vals))
                    if col_idx == 0:
                        row_col0_head[row_idx] = max(mofft_map[s][1] for s in common[:2])

        for row_idx, dim in enumerate(dims_present):
            for col_idx, (precision, _non_power, title) in enumerate(columns):
                ax = axes[row_idx, col_idx]
                ax.set_facecolor("#FFFFFF")
                common, mofft_map, fftw_map = panel_data[(row_idx, col_idx)]
                if not common:
                    ax.set_visible(False)
                    continue

                xs = np.arange(len(common))
                h_m = ax.plot(
                    xs,
                    [mofft_map[s][1] for s in common],
                    label="MoFFT",
                    color="#3B5BDB",
                    linestyle="-",
                    linewidth=2.2,
                    marker="D",
                    markersize=6.1,
                    markerfacecolor="#4C6EF5",
                    markeredgecolor="#1E3A8A",
                    markeredgewidth=0.95,
                    zorder=4,
                )[0]
                handles["mofft"] = h_m

                if fftw_map:
                    h_f = ax.plot(
                        xs,
                        [fftw_map[s][1] for s in common],
                        label="FFTW 3.3.11",
                        color="#64748B",
                        linestyle=(0, (3.2, 2.0)),
                        linewidth=1.8,
                        marker="^",
                        markersize=6.3,
                        markerfacecolor="#FFFFFF",
                        markeredgecolor="#475569",
                        markeredgewidth=1.4,
                        zorder=3,
                    )[0]
                    handles["fftw"] = h_f

                vmax = row_prec_max.get((row_idx, precision), 1.0)
                min_top = row_col0_head.get(row_idx, 0.0) * 1.24 if precision == "fp64" else 0.0
                ytop, yticks = _nice_ylim(vmax, min_top=min_top)
                ax.set_ylim(0, ytop)
                ax.set_yticks(yticks)
                pretty_labels = [s.replace("x", "×") for s in common]
                ax.set_xticks(xs, pretty_labels, rotation=44, ha="right", rotation_mode="anchor")
                ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#CBD5E1", alpha=0.85, zorder=1)
                ax.tick_params(direction="out", labelsize=10.5, pad=2.5, colors="#1E293B")
                ax.tick_params(axis="x", labelsize=10.2)
                for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                    lbl.set_fontweight("bold")
                if row_idx == 0:
                    ax.set_title(title, pad=7.5, fontsize=12.5, fontweight="bold", color="#0F172A")
                if row_idx == len(dims_present) - 1:
                    ax.set_xlabel("Shape", fontsize=11.8, fontweight="bold", color="#1E293B", labelpad=5.0)
                if col_idx == 0:
                    ax.set_ylabel("GFLOP/s", fontsize=11.8, fontweight="bold", color="#1E293B", labelpad=5.0)
                    row_tag = f"({chr(97 + row_idx)}) {label} — {dim}D" if label else f"({chr(97 + row_idx)}) {dim}D FFT"
                    ax.text(
                        0.036,
                        0.955,
                        row_tag,
                        transform=ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=11.5,
                        fontweight="bold",
                        color="#0F172A",
                        bbox={"facecolor": "#FFFFFF", "alpha": 0.86, "edgecolor": "none", "pad": 1.6},
                        zorder=5,
                    )
                for spine in ax.spines.values():
                    spine.set_linewidth(0.85)
                    spine.set_edgecolor("#64748B")

        order = [("mofft", "MoFFT"), ("fftw", "FFTW 3.3.11")]
        legend = figure.legend(
            [handles[k] for k, _ in order if k in handles],
            [name for k, name in order if k in handles],
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 0.992),
            fontsize=13.0,
            handlelength=2.5,
            markerscale=1.15,
            columnspacing=2.2,
        )
        for text in legend.get_texts():
            text.set_fontweight("bold")
            text.set_color("#0F172A")
        figure.subplots_adjust(
            left=0.058,
            right=0.994,
            top=0.885,
            bottom=0.18,
            wspace=0.15,
            hspace=0.46,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=220, bbox_inches="tight", metadata={})
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.results.read_text(encoding="utf-8"))
    plot_nd(payload, args.label, args.output)


if __name__ == "__main__":
    main()
