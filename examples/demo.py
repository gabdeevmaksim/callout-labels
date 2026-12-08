#!/usr/bin/env python3
"""
Runnable demo for `callout_labels` showing all three callout topologies
("ellipse", "circle", and "bank") on a synthetic multi-cluster scatter dataset.

Usage:
    python3 examples/demo.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import callout_labels  # registers ax.callout_labels(...) on matplotlib.axes.Axes
from callout_labels import audit_label_placement


def make_synthetic_dataset(seed: int = 42) -> pd.DataFrame:
    """Create a 26-point dataset combining a vertical chain, a diagonal cluster, a 2D blob, and isolated points."""
    rng = np.random.default_rng(seed)

    # 1. Elongated vertical chain (7 points)
    chain_y = np.linspace(0.05, 0.35, 7)
    chain_x = -0.35 + rng.normal(0.0, 0.012, size=7)

    # 2. Diagonal 45-degree cluster (7 points)
    t_diag = np.linspace(-0.08, 0.14, 7)
    diag_x = 0.25 + t_diag + rng.normal(0.0, 0.015, size=7)
    diag_y = -0.22 + t_diag + rng.normal(0.0, 0.015, size=7)

    # 3. Round 2D blob (7 points)
    blob = rng.normal(loc=[0.26, 0.22], scale=[0.032, 0.035], size=(7, 2))

    # 4. Isolated points (5 points)
    isolated = np.array([
        [-0.42, -0.32],
        [-0.08, -0.24],
        [-0.04, 0.34],
        [0.02, 0.04],
        [-0.22, -0.10],
    ])

    xs = np.concatenate([chain_x, diag_x, blob[:, 0], isolated[:, 0]])
    ys = np.concatenate([chain_y, diag_y, blob[:, 1], isolated[:, 1]])
    groups = ["Chain"] * 7 + ["Diagonal"] * 7 + ["Blob"] * 7 + ["Isolated"] * 5
    labels = [f"Item-{i + 1:02d}" for i in range(len(xs))]

    return pd.DataFrame({"x": xs, "y": ys, "group": groups, "label": labels})


def main() -> None:
    df = make_synthetic_dataset()
    palette = {
        "Chain": "#4C72B0",
        "Diagonal": "#DD8452",
        "Blob": "#55A868",
        "Isolated": "#8172B3",
    }

    styles = [
        ("ellipse", 'style="ellipse" (Adaptive PCA-Oriented Ellipse)'),
        ("circle", 'style="circle" (Circular Perimeter)'),
        ("bank", 'style="bank" (1D / 2-Sided Sloped Bank)'),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 6.4), dpi=200)
    fig.suptitle("callout_labels — Comparison of Callout Topologies", fontsize=14, fontweight="bold", y=0.99)

    for ax, (style, title) in zip(axes, styles):
        for group, sub in df.groupby("group", sort=False):
            ax.scatter(
                sub["x"],
                sub["y"],
                s=75,
                color=palette[group],
                edgecolors="white",
                linewidths=0.6,
                label=group,
                zorder=3,
            )

        ax.set_xlim(-0.68, 0.65)
        ax.set_ylim(-0.48, 0.52)
        ax.axhline(0, color="0.88", lw=0.7, zorder=0)
        ax.axvline(0, color="0.88", lw=0.7, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.canvas.draw()

    for ax, (style, _) in zip(axes, styles):
        texts, segs = ax.callout_labels(
            df["x"],
            df["y"],
            df["label"],
            style=style,
            cluster_radius_pt=32.0,
            draw_outline=True,
            fontsize=8.0,
        )
        metrics = audit_label_placement(ax, df["x"], df["y"], texts, segs, marker_radius_pt=4.5)
        ax.set_xlabel(
            f"Issues: {metrics['total_issues']} "
            f"(Box-Box:{metrics['text_text']}, Box-Dot:{metrics['text_marker']}, "
            f"Line-Box:{metrics['line_text']}, Line-Cross:{metrics['line_line']}, Line-Dot:{metrics['line_marker']})",
            fontsize=9.0,
        )
        print(f"style={style!r}: {metrics}")

    out_path = Path("demo_comparison.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path.resolve()}")


if __name__ == "__main__":
    main()
