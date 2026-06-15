"""
plot.py – Generate benchmark visualisation charts.

Reads results/benchmark.csv (and optionally results/tuned_benchmark.csv) and
produces two PNG files in results/:

throughput.png
    GB/s vs n_cols for Triton, Torch, Naive (and optionally Triton-tuned).
    Filtered to rows=4096 shapes only. Y-axis capped at 0–700 GB/s.

speedup.png
    Grouped bar chart of speedup_vs_torch and speedup_vs_naive across all shapes.

Usage
-----
    python plot.py

Notes
-----
* matplotlib.use("Agg") is called before importing pyplot — required on WSL2
  (no display server).
* Output PNGs are written at 150 dpi.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")  # Must be before pyplot import – no display on WSL2

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
BENCH_CSV = os.path.join(RESULTS_DIR, "benchmark.csv")
TUNED_CSV = os.path.join(RESULTS_DIR, "tuned_benchmark.csv")
THROUGHPUT_PNG = os.path.join(RESULTS_DIR, "throughput.png")
SPEEDUP_PNG = os.path.join(RESULTS_DIR, "speedup.png")

PEAK_BW = 608  # GB/s  RTX 3070 Ti theoretical peak
Y_MAX = 700    # GB/s  ceiling for plots (above this is a measurement artefact)


def load_bench(path: str) -> pd.DataFrame | None:
    """Load a benchmark CSV; return None if the file does not exist."""
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    return df


def plot_throughput(df: pd.DataFrame, df_tuned: pd.DataFrame | None) -> None:
    """Plot GB/s vs n_cols for rows==4096 shapes.

    Parameters
    ----------
    df       : main benchmark DataFrame
    df_tuned : tuned benchmark DataFrame, or None
    """
    df4096 = df[df["rows"] == 4096].copy().sort_values("cols")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(df4096["cols"], df4096["triton_gbps"], marker="o", linewidth=2,
            color="#1f77b4", label="Triton (baseline)")
    ax.plot(df4096["cols"], df4096["torch_gbps"], marker="s", linewidth=2,
            color="#2ca02c", label="PyTorch (torch.softmax)")
    ax.plot(df4096["cols"], df4096["naive_gbps"], marker="^", linewidth=2,
            color="#d62728", label="Naive (multi-pass)")

    if df_tuned is not None:
        df_tuned4096 = df_tuned[df_tuned["rows"] == 4096].copy().sort_values("cols")
        if not df_tuned4096.empty:
            ax.plot(df_tuned4096["cols"], df_tuned4096["triton_tuned_gbps"],
                    marker="D", linewidth=2, linestyle="--",
                    color="#ff7f0e", label="Triton (tuned)")

    # Peak bandwidth reference line
    ax.axhline(PEAK_BW, color="gray", linestyle=":", linewidth=1.2, label=f"HW peak ({PEAK_BW} GB/s)")

    ax.set_xlabel("Number of columns (n_cols)", fontsize=12)
    ax.set_ylabel("Throughput (GB/s)", fontsize=12)
    ax.set_title("Softmax throughput vs sequence length (rows=4096, float32, RTX 3070 Ti)", fontsize=13)
    ax.set_ylim(0, Y_MAX)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(THROUGHPUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved {THROUGHPUT_PNG}")


def plot_speedup(df: pd.DataFrame) -> None:
    """Plot grouped bar chart of speedup_vs_torch and speedup_vs_naive.

    Parameters
    ----------
    df : main benchmark DataFrame (all shapes)
    """
    df = df.copy()
    df["shape"] = df["rows"].astype(str) + "x" + df["cols"].astype(str)
    labels = df["shape"].tolist()

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))

    bars1 = ax.bar(x - width / 2, df["speedup_vs_torch"], width,
                   label="vs PyTorch", color="#1f77b4", alpha=0.85)
    bars2 = ax.bar(x + width / 2, df["speedup_vs_naive"], width,
                   label="vs Naive", color="#d62728", alpha=0.85)

    # Annotate bars with values
    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}x",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}x",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Shape (rows x cols)", fontsize=12)
    ax.set_ylabel("Speedup (higher is better)", fontsize=12)
    ax.set_title("Triton fused softmax speedup vs PyTorch and Naive (float32, RTX 3070 Ti)", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=9)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    ax.legend(fontsize=11)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(SPEEDUP_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved {SPEEDUP_PNG}")


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = load_bench(BENCH_CSV)
    if df is None:
        print(f"ERROR: {BENCH_CSV} not found. Run bench.py first.", file=sys.stderr)
        sys.exit(1)

    df_tuned = load_bench(TUNED_CSV)
    if df_tuned is not None:
        print(f"Found tuned results at {TUNED_CSV} – adding to throughput plot.")
    else:
        print(f"No tuned results found at {TUNED_CSV} – skipping tuned line.")

    plot_throughput(df, df_tuned)
    plot_speedup(df)
    print("\nAll plots generated successfully.")


if __name__ == "__main__":
    main()
