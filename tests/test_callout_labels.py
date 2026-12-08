"""Automated tests for callout_labels (compatible with both `unittest` and `pytest`)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import callout_labels
from callout_labels import audit_label_placement, callout_scatterplot


def _clustered_points() -> tuple[np.ndarray, np.ndarray, list[str]]:
    # One vertical cluster (6 points) + one pair (2 points) + 3 isolated points
    pts = np.array([
        [-0.20, 0.00],
        [-0.19, 0.05],
        [-0.21, 0.10],
        [-0.18, 0.15],
        [-0.20, 0.20],
        [-0.19, 0.25],
        [0.18, -0.15],
        [0.21, -0.18],
        [0.40, 0.30],
        [-0.45, -0.35],
        [0.35, -0.35],
    ])
    names = [f"Label-{i + 1:02d}" for i in range(len(pts))]
    return pts[:, 0], pts[:, 1], names


class TestCalloutLabels(unittest.TestCase):
    def test_styles_zero_crossing_and_no_overlaps(self) -> None:
        x, y, names = _clustered_points()
        for style in ("ellipse", "circle", "bank"):
            with self.subTest(style=style):
                fig, ax = plt.subplots(figsize=(8.0, 6.5), dpi=150)
                ax.scatter(x, y, s=80, zorder=3)
                ax.set_xlim(-0.75, 0.75)
                ax.set_ylim(-0.60, 0.55)

                texts, segs = ax.callout_labels(
                    x, y, names, style=style, cluster_radius_pt=32.0, fontsize=8.5
                )
                self.assertEqual(len(texts), len(names))
                self.assertGreater(len(segs), 0)

                metrics = audit_label_placement(ax, x, y, texts, segs, marker_radius_pt=4.5)
                plt.close(fig)

                self.assertEqual(metrics["text_text"], 0, f"{style}: text-text overlap: {metrics}")
                self.assertEqual(metrics["text_marker"], 0, f"{style}: text-marker overlap: {metrics}")
                self.assertEqual(metrics["line_line"], 0, f"{style}: crossing leader lines: {metrics}")

    def test_empty_and_single_point(self) -> None:
        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        texts, segs = ax.callout_labels([], [], [])
        self.assertEqual(texts, [])
        self.assertEqual(segs, [])

        ax.scatter([0.5], [0.5])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        texts, segs = ax.callout_labels([0.5], [0.5], ["Solo"])
        self.assertEqual(len(texts), 1)
        self.assertEqual(segs, [])
        plt.close(fig)

    def test_invalid_style_raises(self) -> None:
        fig, ax = plt.subplots(figsize=(5, 4), dpi=100)
        with self.assertRaisesRegex(ValueError, "style must be"):
            ax.callout_labels([0.0, 0.1], [0.0, 0.1], ["A", "B"], style="hexagon")
        plt.close(fig)

    def test_callout_scatterplot_wrapper(self) -> None:
        x, y, names = _clustered_points()
        df = pd.DataFrame({"x": x, "y": y, "label": names, "group": ["G1"] * 6 + ["G2"] * 5})
        ax = callout_scatterplot(data=df, x="x", y="y", label="label", hue="group", style="ellipse")
        rendered_labels = [t.get_text() for t in ax.texts if t.get_text()]
        self.assertEqual(rendered_labels, names)
        plt.close(ax.figure)

    def test_preserves_axis_limits(self) -> None:
        x, y, names = _clustered_points()
        fig, ax = plt.subplots(figsize=(8.0, 6.5), dpi=150)
        ax.scatter(x, y, s=80)
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.7, 0.7)

        ax.callout_labels(x, y, names, style="ellipse", draw_outline=True)
        self.assertAlmostEqual(ax.get_xlim()[0], -0.8)
        self.assertAlmostEqual(ax.get_xlim()[1], 0.8)
        self.assertAlmostEqual(ax.get_ylim()[0], -0.7)
        self.assertAlmostEqual(ax.get_ylim()[1], 0.7)
        plt.close(fig)

    def test_cli_end_to_end(self) -> None:
        x, y, names = _clustered_points()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            csv_path = tmp_path / "points.csv"
            out_png = tmp_path / "out.png"
            pd.DataFrame({"x": x, "y": y, "name": names}).to_csv(csv_path, index=False)

            script = Path(callout_labels.__file__).resolve()
            result = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    str(csv_path),
                    "--x",
                    "x",
                    "--y",
                    "y",
                    "--label",
                    "name",
                    "-o",
                    str(out_png),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(out_png.exists())
            self.assertGreater(out_png.stat().st_size, 1000)
            self.assertIn("Saved:", result.stdout)


if __name__ == "__main__":
    unittest.main()
