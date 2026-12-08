#!/usr/bin/env python3
"""
callout_labels: Non-Crossing Cluster Callout Label Placement for Matplotlib & Seaborn.

Provides three mathematical callout topologies for dense 2D scatter plots:
  - style="ellipse" (default): Adaptive PCA-Oriented Enclosing Ellipse perimeter callouts
    with box-normalized arc-length spacing + Minimum-Weight Euclidean Bipartite Matching.
  - style="bank": 1D / 2-Sided Sloped Callout Banks solved via Pool-Adjacent-Violators
    isotonic quadratic programming + Minimum-Weight Euclidean Bipartite Matching.
  - style="circle": Circular perimeter callouts around each connected cluster.

Usage with Matplotlib / Seaborn:
--------------------------------
    import seaborn as sns
    import callout_labels  # automatically registers `ax.callout_labels(...)`

    ax = sns.scatterplot(data=df, x="x", y="y", hue="group")
    ax.callout_labels(df["x"], df["y"], df["name"], style="ellipse")

Or as a one-liner Seaborn wrapper:
----------------------------------
    from callout_labels import callout_scatterplot
    ax = callout_scatterplot(data=df, x="x", y="y", label="name", hue="group", style="ellipse")

Or from the command line:
-------------------------
    python3 callout_labels.py data.csv --x score_a --y score_b --label name --style ellipse -o out.png
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, Sequence

if "MPLCONFIGDIR" not in os.environ and not os.access(Path.home() / ".matplotlib", os.W_OK):
    os.environ["MPLCONFIGDIR"] = "/tmp/mplconfig"
    os.makedirs("/tmp/mplconfig", exist_ok=True)

import matplotlib
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from matplotlib.transforms import Bbox
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    import seaborn as sns
except ImportError:
    sns = None

__version__ = "0.1.0"
__all__ = [
    "callout_labels",
    "callout_scatterplot",
    "audit_label_placement",
    "register_matplotlib_accessor",
]


# ---------------------------------------------------------------------------
# Low-Level Geometry Primitives (Typographic Point Space: 1 pt = 1/72 inch)
# ---------------------------------------------------------------------------
def _solve_1d_min_separation(targets: np.ndarray, min_gap: float) -> np.ndarray:
    """
    Exact Pool-Adjacent-Violators (isotonic quadratic program) solver for:
        min_t  sum_i (t_i - targets_i)^2   subject to   t_{i+1} - t_i >= min_gap
    Runs in O(m) time.
    """
    n = len(targets)
    if n <= 1:
        return targets.copy()
    u_target = targets - np.arange(n, dtype=float) * min_gap
    blocks: list[list[float]] = []
    for val in u_target:
        blocks.append([float(val), 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1]])
    u = np.empty(n, dtype=float)
    idx = 0
    for total, count in blocks:
        u[idx : idx + count] = total / count
        idx += count
    return u + np.arange(n, dtype=float) * min_gap


def _ccw(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _segments_properly_cross(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> bool:
    va = a1 - a0
    vb = b1 - b0
    p0, p1 = a0 + 0.03 * va, a1 - 0.03 * va
    q0, q1 = b0 + 0.03 * vb, b1 - 0.03 * vb
    d1 = _ccw(p0, p1, q0)
    d2 = _ccw(p0, p1, q1)
    d3 = _ccw(q0, q1, p0)
    d4 = _ccw(q0, q1, p1)
    return (d1 * d2 < -1e-7) and (d3 * d4 < -1e-7)


def _segment_circle_dist(p0: np.ndarray, p1: np.ndarray, center: np.ndarray) -> float:
    v = p1 - p0
    len_sq = float(np.dot(v, v))
    if len_sq < 1e-12:
        return float(np.hypot(*(center - p0)))
    t = float(np.clip(np.dot(center - p0, v) / len_sq, 0.0, 1.0))
    proj = p0 + t * v
    return float(np.hypot(*(center - proj)))


def _segment_intersects_bbox(p0: np.ndarray, p1: np.ndarray, bbox: Bbox) -> bool:
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    p = [-dx, dx, -dy, dy]
    q = [
        float(p0[0] - bbox.x0),
        float(bbox.x1 - p0[0]),
        float(p0[1] - bbox.y0),
        float(bbox.y1 - p0[1]),
    ]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-12:
            if qi < 0:
                return False
        else:
            t = qi / pi
            if pi < 0:
                if t > u2:
                    return False
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return False
                if t < u2:
                    u2 = t
    return u1 <= u2


def _outward_align(nx: float, ny: float) -> tuple[str, str]:
    ha = "left" if nx >= 0.0 else "right"
    va = "bottom" if ny >= 0.0 else "top"
    if abs(nx) < 0.20:
        ha = "center"
    elif abs(ny) < 0.60:
        va = "center"
    return ha, va


def _make_box_pt(anchor_x: float, anchor_y: float, w: float, h: float, ha: str, va: str):
    if ha == "left":
        x0, x1 = anchor_x, anchor_x + w
    elif ha == "right":
        x0, x1 = anchor_x - w, anchor_x
    else:
        x0, x1 = anchor_x - 0.5 * w, anchor_x + 0.5 * w
    if va == "bottom":
        y0, y1 = anchor_y, anchor_y + h
    elif va == "top":
        y0, y1 = anchor_y - h, anchor_y
    else:
        y0, y1 = anchor_y - 0.5 * h, anchor_y + 0.5 * h
    return (x0, y0, x1, y1)


def _boxes_overlap(b1, b2, pad: float = 1.2) -> bool:
    return not (
        b1[2] + pad < b2[0]
        or b2[2] + pad < b1[0]
        or b1[3] + pad < b2[1]
        or b2[3] + pad < b1[1]
    )


def _fit_oriented_ellipse_pt(
    c_pts: np.ndarray, force_circle: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Fit a PCA-oriented enclosing ellipse to `c_pts` (m x 2) in typographic point space.
    When `force_circle=True`, returns equal semi-axes `a_tight == b_tight == R`.
    """
    m = len(c_pts)
    mean_pt = c_pts.mean(axis=0)
    if force_circle:
        center_pt = 0.5 * (c_pts.min(axis=0) + c_pts.max(axis=0))
        r = max(5.0, float(np.max(np.hypot(c_pts[:, 0] - center_pt[0], c_pts[:, 1] - center_pt[1]))))
        return center_pt, np.array([1.0, 0.0]), np.array([0.0, 1.0]), r, r

    if m == 2:
        diff = c_pts[1] - c_pts[0]
        norm = float(np.hypot(*diff))
        u1 = diff / norm if norm > 1e-9 else np.array([0.0, 1.0])
        u2 = np.array([-u1[1], u1[0]])
    else:
        centered = c_pts - mean_pt
        cov = (centered.T @ centered) / max(1, m - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        u1 = eigvecs[:, order[0]]
        u2 = np.array([-u1[1], u1[0]])

    xi = (c_pts - mean_pt) @ u1
    eta = (c_pts - mean_pt) @ u2
    xi_mid = 0.5 * float(xi.min() + xi.max())
    eta_mid = 0.5 * float(eta.min() + eta.max())
    center_pt = mean_pt + xi_mid * u1 + eta_mid * u2

    xi_c = xi - xi_mid
    eta_c = eta - eta_mid
    s1 = max(5.0, float(np.max(np.abs(xi_c))))
    s2 = max(4.0, float(np.max(np.abs(eta_c))))

    lam = max(1.0, float(np.max(np.hypot(xi_c / s1, eta_c / s2))))
    return center_pt, u1, u2, lam * s1, lam * s2


# ---------------------------------------------------------------------------
# Main Public Function: callout_labels(...)
# ---------------------------------------------------------------------------
def callout_labels(
    ax: matplotlib.axes.Axes,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    labels: Sequence[str],
    *,
    style: str = "ellipse",
    cluster_radius_pt: float = 28.5,
    draw_outline: bool = True,
    outline_color: str = "#6E8294",
    fontsize: float = 8.5,
    fontsizes: Sequence[float] | None = None,
    textcolor: Sequence[str] | str = "#111111",
    linecolor: Sequence[str] | str = "0.35",
    fontweight: Sequence[str] | str = "normal",
    marker_radii_pt: Sequence[float] | float = 4.8,
) -> tuple[list[matplotlib.text.Text], list[tuple[int, np.ndarray, np.ndarray]]]:
    """
    Place non-overlapping, non-crossing labels on a Matplotlib/Seaborn scatter plot `ax`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target Matplotlib Axes containing the scatter plot.
    x, y : array-like of float
        1D arrays of point coordinates in data units.
    labels : sequence of str
        Text label for each point `(x[i], y[i])`.
    style : {"ellipse", "circle", "bank"}, default="ellipse"
        Callout topology for multi-point clusters:
        - "ellipse": Adaptive PCA-oriented enclosing ellipse with box-metric equal arc spacing.
        - "circle": Enclosing circle with equal arc spacing.
        - "bank": 1D / 2-sided sloped callout banks solved via Pool-Adjacent-Violators QP.
    cluster_radius_pt : float, default=28.5
        Single-linkage neighborhood threshold in typographic points (1 pt = 1/72 inch).
    draw_outline : bool, default=True
        Whether to draw a subtle dashed outline for the enclosing ellipse/circle around clusters.
    outline_color : str, default="#6E8294"
        Edge color for cluster ellipse/circle outlines and perimeter anchor dots.
    fontsize : float, default=8.5
        Default font size in points.
    fontsizes : sequence of float, optional
        Per-point font sizes (overrides `fontsize`).
    textcolor : str or sequence of str, default="#111111"
        Text color(s).
    linecolor : str or sequence of str, default="0.35"
        Leader line color(s).
    fontweight : str or sequence of str, default="normal"
        Font weight(s) (e.g., `"normal"` or `"bold"`).
    marker_radii_pt : float or sequence of float, default=4.8
        Scatter marker radius in typographic points for collision avoidance.

    Returns
    -------
    texts : list of matplotlib.text.Text
        Created Matplotlib Text artists.
    leader_segments : list of (owner_index, start_xy_data, end_xy_data)
        Leader line segments in data coordinates.
    """
    if style not in {"ellipse", "circle", "bank"}:
        raise ValueError(f"style must be 'ellipse', 'circle', or 'bank'; got {style!r}")

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    inv = ax.transData.inverted()

    pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    names = [str(s) for s in labels]
    n = len(pts)
    if n == 0:
        return [], []

    pts_pt = ax.transData.transform(pts) / px_per_pt

    def pt_to_data(pt_xy: np.ndarray | tuple[float, float]) -> np.ndarray:
        return inv.transform(np.asarray(pt_xy, dtype=float) * px_per_pt)

    ax_bbox_px = ax.get_window_extent(renderer)
    ax_x0_pt = ax_bbox_px.x0 / px_per_pt
    ax_x1_pt = ax_bbox_px.x1 / px_per_pt
    ax_y0_pt = ax_bbox_px.y0 / px_per_pt
    ax_y1_pt = ax_bbox_px.y1 / px_per_pt

    text_colors = [textcolor] * n if isinstance(textcolor, str) else list(textcolor)
    line_colors = [linecolor] * n if isinstance(linecolor, str) else list(linecolor)
    fontweights = [fontweight] * n if isinstance(fontweight, str) else list(fontweight)
    fsizes = [fontsize] * n if fontsizes is None else list(fontsizes)
    m_radii = (
        np.full(n, float(marker_radii_pt), dtype=float)
        if isinstance(marker_radii_pt, (int, float))
        else np.asarray(marker_radii_pt, dtype=float)
    )

    text_widths_pt = np.zeros(n, dtype=float)
    text_heights_pt = np.zeros(n, dtype=float)
    for i in range(n):
        t_tmp = ax.text(0, 0, names[i], fontsize=fsizes[i], fontweight=fontweights[i])
        b = t_tmp.get_window_extent(renderer)
        text_widths_pt[i] = b.width / px_per_pt + 3.5
        text_heights_pt[i] = b.height / px_per_pt + 1.8
        t_tmp.remove()

    # 1. Single-linkage connected components in typographic points
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.hypot(*(pts_pt[i] - pts_pt[j]))) <= cluster_radius_pt:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    comps_dict: dict[int, list[int]] = {}
    for i in range(n):
        comps_dict.setdefault(find(i), []).append(i)

    comps = sorted(comps_dict.values(), key=lambda c: -len(c))

    placed_boxes_pt: list[tuple[float, float, float, float]] = []
    placed_segs_pt: list[tuple[int, np.ndarray, np.ndarray]] = []
    placed_ellipses_pt: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
    final_placements: dict[int, tuple[np.ndarray, str, str, np.ndarray | None]] = {}

    # 2A. Ellipse / Circle Cluster Solver
    if style in {"ellipse", "circle"}:
        force_circ = style == "circle"
        for comp in comps:
            if len(comp) <= 1:
                continue

            c_pts = pts_pt[comp]
            center_pt, u1, u2, a_tight, b_tight = _fit_oriented_ellipse_pt(c_pts, force_circle=force_circ)
            for other_c in comps:
                if len(other_c) == 1:
                    j = other_c[0]
                    if j not in comp and j not in final_placements:
                        xj = float((pts_pt[j] - center_pt) @ u1)
                        yj = float((pts_pt[j] - center_pt) @ u2)
                        if (xj / (a_tight + 9.0)) ** 2 + (yj / (b_tight + 8.0)) ** 2 <= 1.0:
                            comp.append(j)
                            other_c.clear()

            c_pts = pts_pt[comp]
            m = len(comp)
            center_pt, u1, u2, a_tight, b_tight = _fit_oriented_ellipse_pt(c_pts, force_circle=force_circ)
            avg_w = float(np.mean(text_widths_pt[comp]))
            avg_h = float(np.mean(text_heights_pt[comp]))
            comp_set = set(comp)

            best_ellipse = None
            for pad_scale in (0.0, 5.0, 10.0, 16.0, 22.0, 30.0):
                if force_circ:
                    a = b = max(a_tight + 13.0 + pad_scale, (m * (avg_h + 3.0)) / (2.0 * np.pi))
                else:
                    a = a_tight + 11.0 + 0.90 * pad_scale
                    b = b_tight + 8.5 + 0.50 * pad_scale

                n_grid = 360
                t_grid = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)
                cos_g, sin_g = np.cos(t_grid), np.sin(t_grid)
                e_pts = (
                    center_pt[None, :]
                    + (a * cos_g)[:, None] * u1[None, :]
                    + (b * sin_g)[:, None] * u2[None, :]
                )
                normals = (cos_g / a)[:, None] * u1[None, :] + (sin_g / b)[:, None] * u2[None, :]
                normals = normals / np.maximum(np.hypot(normals[:, 0], normals[:, 1])[:, None], 1e-12)

                diffs = np.roll(e_pts, -1, axis=0) - e_pts
                ds_eff = np.hypot(diffs[:, 0] / (1.28 * avg_w), diffs[:, 1] / (avg_h + 1.8))

                valid_mask = np.ones(n_grid, dtype=bool)
                for g_i in range(n_grid):
                    qx, qy = float(e_pts[g_i, 0]), float(e_pts[g_i, 1])
                    nx, ny = float(normals[g_i, 0]), float(normals[g_i, 1])
                    ha, va = _outward_align(nx, ny)
                    tx, ty = qx + 2.5 * nx, qy + 2.5 * ny
                    box = _make_box_pt(tx, ty, avg_w + 2.0, avg_h, ha, va)
                    if (
                        box[0] < ax_x0_pt + 3.0
                        or box[2] > ax_x1_pt - 3.0
                        or box[1] < ax_y0_pt + 5.0
                        or box[3] > ax_y1_pt - 3.0
                    ):
                        valid_mask[g_i] = False
                        continue
                    for j in range(n):
                        if j not in comp_set:
                            r_m = float(m_radii[j]) + 1.0
                            if (box[0] - r_m <= pts_pt[j, 0] <= box[2] + r_m) and (
                                box[1] - r_m <= pts_pt[j, 1] <= box[3] + r_m
                            ):
                                valid_mask[g_i] = False
                                break

                valid_indices = np.flatnonzero(valid_mask)
                if len(valid_indices) < m:
                    valid_indices = np.arange(n_grid)

                ds_valid = ds_eff[valid_indices]
                s_valid_cum = np.concatenate([[0.0], np.cumsum(ds_valid[:-1])])
                total_s_valid = max(1e-9, float(np.sum(ds_valid)))

                for phase_i in range(24):
                    s0 = (phase_i / 24.0) * (total_s_valid / m)
                    target_s = (s0 + np.arange(m) * (total_s_valid / m)) % total_s_valid
                    chosen_g = [int(valid_indices[int(np.argmin(np.abs(s_valid_cum - ts)))]) for ts in target_s]

                    slots = e_pts[chosen_g]
                    slot_normals = normals[chosen_g]

                    dist_mat = cdist(c_pts, slots, metric="euclidean")
                    r_ind, c_ind = linear_sum_assignment(dist_mat)

                    p_matched = c_pts[r_ind]
                    q_matched = slots[c_ind]
                    v = q_matched - p_matched
                    len_sq = np.sum(v * v, axis=1, keepdims=True)
                    diff = pts_pt[None, :, :] - p_matched[:, None, :]
                    t_proj = np.clip(np.sum(diff * v[:, None, :], axis=2) / np.maximum(len_sq, 1e-12), 0.0, 1.0)
                    proj = p_matched[:, None, :] + t_proj[:, :, None] * v[:, None, :]
                    d_seg = np.hypot(pts_pt[None, :, 0] - proj[:, :, 0], pts_pt[None, :, 1] - proj[:, :, 1])
                    for row_k in range(m):
                        d_seg[row_k, comp[r_ind[row_k]]] = 1e6
                    pen_mat = np.maximum(0.0, (m_radii[None, :] + 0.8) - d_seg)
                    marker_pen = float(np.sum(35000.0 * pen_mat[pen_mat > 0.0]))

                    ext_swallow_pen = 0.0
                    for j in range(n):
                        if j not in comp_set:
                            xj = float((pts_pt[j] - center_pt) @ u1)
                            yj = float((pts_pt[j] - center_pt) @ u2)
                            if (xj / a) ** 2 + (yj / b) ** 2 <= 1.05:
                                ext_swallow_pen += 70000.0

                    cost = float(np.sum(dist_mat[r_ind, c_ind])) + 1.3 * pad_scale * m + marker_pen + ext_swallow_pen
                    items = []
                    boxes_local = []
                    for row_k in range(m):
                        pt_idx = comp[r_ind[row_k]]
                        c_k = c_ind[row_k]
                        qx, qy = float(slots[c_k, 0]), float(slots[c_k, 1])
                        nx, ny = float(slot_normals[c_k, 0]), float(slot_normals[c_k, 1])
                        ha, va = _outward_align(nx, ny)
                        tx, ty = qx + 2.5 * nx, qy + 2.5 * ny
                        box = _make_box_pt(tx, ty, float(text_widths_pt[pt_idx]), float(text_heights_pt[pt_idx]), ha, va)
                        boxes_local.append(box)
                        items.append((pt_idx, slots[c_k].copy(), np.array([tx, ty]), ha, va, box))
                        if box[0] < ax_x0_pt + 2.0 or box[2] > ax_x1_pt - 2.0:
                            cost += 200000.0
                        if box[1] < ax_y0_pt + 4.0 or box[3] > ax_y1_pt - 2.0:
                            cost += 200000.0
                        for j in range(n):
                            r_m = float(m_radii[j]) + 0.8
                            if j != pt_idx and (box[0] - r_m <= pts_pt[j, 0] <= box[2] + r_m) and (
                                box[1] - r_m <= pts_pt[j, 1] <= box[3] + r_m
                            ):
                                cost += 90000.0
                        for pb in placed_boxes_pt:
                            if _boxes_overlap(box, pb):
                                cost += 120000.0
                    for b_i in range(m):
                        for b_j in range(b_i + 1, m):
                            if _boxes_overlap(boxes_local[b_i], boxes_local[b_j]):
                                cost += 150000.0

                    if best_ellipse is None or cost < best_ellipse[0]:
                        best_ellipse = (cost, e_pts.copy(), items, (center_pt.copy(), u1.copy(), u2.copy(), a, b))

            _, chosen_e_pts, chosen_items, chosen_eparams = best_ellipse
            placed_ellipses_pt.append(chosen_eparams)

            if draw_outline:
                e_data = pt_to_data(chosen_e_pts)
                poly = Polygon(
                    e_data,
                    closed=True,
                    fill=False,
                    edgecolor=outline_color,
                    linestyle=(0, (3.5, 3.0)),
                    linewidth=0.95,
                    alpha=0.80,
                    zorder=1.8,
                )
                ax.add_patch(poly)

            for pt_idx, slot_pt, text_pt, ha, va, box_pt in chosen_items:
                placed_boxes_pt.append(box_pt)
                placed_segs_pt.append((pt_idx, pts_pt[pt_idx].copy(), slot_pt.copy()))
                final_placements[pt_idx] = (text_pt, ha, va, slot_pt)

    # 2B. Linear / Sloped Callout Bank Solver
    else:
        def optimize_sloped_bank(member_indices: list[int], place_right: bool):
            m = len(member_indices)
            c_pts = pts_pt[member_indices]
            ha = "left" if place_right else "right"
            min_gap_pt = float(np.max(text_heights_pt[member_indices])) + 1.8

            y_sorted_order = np.argsort(c_pts[:, 1])
            base_slot_y = _solve_1d_min_separation(c_pts[y_sorted_order, 1], min_gap=min_gap_pt)
            t_mean = float(base_slot_y.mean())

            slope_candidates = [-0.45, -0.25, -0.10, 0.0, 0.14] if place_right else [0.0, 0.14, 0.26]
            best = None
            max_w = float(np.max(text_widths_pt[member_indices]))

            for slope in slope_candidates:
                for x_extra in (6.0, 12.0, 18.0, 26.0):
                    for shift_pt in np.linspace(-24.0, 36.0, 49):
                        slot_y = base_slot_y + shift_pt
                        if place_right:
                            x_bound = float(np.max(c_pts[:, 0] - slope * (c_pts[:, 1] - t_mean)))
                            slot_x = np.minimum((x_bound + x_extra) + slope * (slot_y - t_mean), ax_x1_pt - max_w - 4.0)
                        else:
                            x_bound = float(np.min(c_pts[:, 0] - slope * (c_pts[:, 1] - t_mean)))
                            slot_x = np.maximum((x_bound - x_extra) + slope * (slot_y - t_mean), ax_x0_pt + max_w + 4.0)

                        slots = np.column_stack([slot_x, slot_y])
                        dist_mat = cdist(c_pts, slots, metric="euclidean")
                        r_ind, c_ind = linear_sum_assignment(dist_mat)

                        p_matched = c_pts[r_ind]
                        q_matched = slots[c_ind]
                        v = q_matched - p_matched
                        len_sq = np.sum(v * v, axis=1, keepdims=True)
                        diff = pts_pt[None, :, :] - p_matched[:, None, :]
                        t_proj = np.clip(np.sum(diff * v[:, None, :], axis=2) / np.maximum(len_sq, 1e-12), 0.0, 1.0)
                        proj = p_matched[:, None, :] + t_proj[:, :, None] * v[:, None, :]
                        d_seg = np.hypot(pts_pt[None, :, 0] - proj[:, :, 0], pts_pt[None, :, 1] - proj[:, :, 1])
                        for row_k in range(m):
                            d_seg[row_k, member_indices[r_ind[row_k]]] = 1e6

                        pen_mat = np.maximum(0.0, (m_radii[None, :] + 1.2) - d_seg)
                        marker_pen = float(np.sum(45000.0 * pen_mat[pen_mat > 0.0]))
                        total_cost = float(np.sum(dist_mat[r_ind, c_ind])) + marker_pen

                        bank_boxes = []
                        for row_k in range(m):
                            pt_idx = member_indices[r_ind[row_k]]
                            qx, qy = float(q_matched[row_k, 0]), float(q_matched[row_k, 1])
                            tx = qx + (2.2 if place_right else -2.2)
                            box = _make_box_pt(tx, qy, float(text_widths_pt[pt_idx]), float(text_heights_pt[pt_idx]), ha, "center")
                            bank_boxes.append((pt_idx, q_matched[row_k].copy(), np.array([tx, qy]), ha, "center", box))
                            if box[0] < ax_x0_pt + 2.0 or box[2] > ax_x1_pt - 2.0 or box[1] < ax_y0_pt + 4.0 or box[3] > ax_y1_pt - 3.0:
                                total_cost += 400000.0
                            for j in range(n):
                                r_m = float(m_radii[j]) + 1.0
                                if (box[0] - r_m <= pts_pt[j, 0] <= box[2] + r_m) and (box[1] - r_m <= pts_pt[j, 1] <= box[3] + r_m):
                                    total_cost += 120000.0
                            for pb in placed_boxes_pt:
                                if _boxes_overlap(box, pb):
                                    total_cost += 150000.0

                        if best is None or total_cost < best[0]:
                            best = (total_cost, bank_boxes)
            return best

        for comp in comps:
            if len(comp) <= 1:
                continue
            cost_r, plan_r = optimize_sloped_bank(comp, True)
            cost_l, plan_l = optimize_sloped_bank(comp, False)
            best_plan = (cost_r, plan_r) if cost_r <= cost_l else (cost_l, plan_l)
            if len(comp) >= 4:
                for diag_s in (0.0, 0.55, 0.85):
                    order_d = sorted(comp, key=lambda i: pts_pt[i, 0] - diag_s * pts_pt[i, 1])
                    mid = len(comp) // 2
                    c1, p1 = optimize_sloped_bank(order_d[:mid], False)
                    c2, p2 = optimize_sloped_bank(order_d[mid:], True)
                    if c1 + c2 < best_plan[0]:
                        best_plan = (c1 + c2, p1 + p2)
            for pt_idx, slot_pt, text_pt, ha, va, box_pt in best_plan[1]:
                placed_boxes_pt.append(box_pt)
                placed_segs_pt.append((pt_idx, pts_pt[pt_idx].copy(), slot_pt.copy()))
                final_placements[pt_idx] = (text_pt, ha, va, slot_pt)

    # 3. Place remaining isolated points (size-1 components)
    for comp in comps:
        if len(comp) != 1:
            continue
        i = comp[0]
        p = pts_pt[i]
        w = float(text_widths_pt[i])
        h = float(text_heights_pt[i])
        pad = float(m_radii[i]) + 3.2
        candidates = [
            (pad, 0.0, "left", "center"),
            (-pad, 0.0, "right", "center"),
            (0.0, pad, "center", "bottom"),
            (0.0, -pad - 0.5, "center", "top"),
            (0.8 * pad, 0.8 * pad, "left", "bottom"),
            (-0.8 * pad, 0.8 * pad, "right", "bottom"),
            (0.8 * pad, -0.8 * pad, "left", "top"),
            (-0.8 * pad, -0.8 * pad, "right", "top"),
        ]
        best_cand = None
        for dx, dy, ha, va in candidates:
            tx, ty = p[0] + dx, p[1] + dy
            box = _make_box_pt(tx, ty, w, h, ha, va)
            c_box = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])
            min_d = min(float(np.hypot(*(c_box - pts_pt[j]))) for j in range(n) if j != i) if n > 1 else 1e6
            pen = 0.0
            if box[0] < ax_x0_pt + 2.0 or box[2] > ax_x1_pt - 2.0 or box[1] < ax_y0_pt + 4.0 or box[3] > ax_y1_pt - 2.0:
                pen += 300000.0
            for j in range(n):
                r_m = float(m_radii[j]) + 0.8
                if j != i and (box[0] - r_m <= pts_pt[j, 0] <= box[2] + r_m) and (box[1] - r_m <= pts_pt[j, 1] <= box[3] + r_m):
                    pen += 100000.0
            for pb in placed_boxes_pt:
                if _boxes_overlap(box, pb):
                    pen += 120000.0
            box_bb = Bbox.from_extents(*box)
            for _, s0, s1 in placed_segs_pt:
                if _segment_intersects_bbox(s0, s1, box_bb):
                    pen += 120000.0
            for ec, eu1, eu2, ea, eb in placed_ellipses_pt:
                xc = float((c_box - ec) @ eu1)
                yc = float((c_box - ec) @ eu2)
                rho = float(np.hypot(xc / ea, yc / eb))
                if rho < 1.35:
                    pen += 120000.0 * (1.35 - rho)
                else:
                    pen -= 25.0 * min(rho, 3.0)
            score = min_d - 0.3 * float(np.hypot(dx, dy)) - pen
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, np.array([tx, ty]), ha, va, box)
        _, text_pt, ha, va, box_pt = best_cand
        placed_boxes_pt.append(box_pt)
        final_placements[i] = (text_pt, ha, va, None)

    # 4. Render Text and Leader Line Artists (preserve existing axis limits)
    xlim_orig, ylim_orig = ax.get_xlim(), ax.get_ylim()
    texts = []
    leader_segs_data = []
    for i in range(n):
        text_pt, ha, va, slot_pt = final_placements[i]
        t_data = pt_to_data(text_pt)
        t_obj = ax.text(
            t_data[0],
            t_data[1],
            names[i],
            fontsize=fsizes[i],
            fontweight=fontweights[i],
            color=text_colors[i],
            ha=ha,
            va=va,
            zorder=5,
        )
        texts.append(t_obj)
        if slot_pt is not None:
            s_data = pt_to_data(slot_pt)
            p_data = pts[i]
            if draw_outline and style in {"ellipse", "circle"}:
                ax.scatter([s_data[0]], [s_data[1]], s=8, color=outline_color, alpha=0.80, zorder=2.5)
            ax.annotate(
                "",
                xy=(p_data[0], p_data[1]),
                xytext=(s_data[0], s_data[1]),
                arrowprops={
                    "arrowstyle": "-",
                    "color": line_colors[i],
                    "lw": 0.80,
                    "shrinkA": 0,
                    "shrinkB": 4,
                },
                zorder=2.4,
            )
            leader_segs_data.append((i, p_data.copy(), s_data.copy()))

    ax.set_xlim(xlim_orig)
    ax.set_ylim(ylim_orig)
    return texts, leader_segs_data


def callout_scatterplot(
    data: pd.DataFrame,
    x: str,
    y: str,
    label: str,
    *,
    ax: matplotlib.axes.Axes | None = None,
    style: str = "ellipse",
    cluster_radius_pt: float = 28.5,
    draw_outline: bool = True,
    fontsize: float = 8.5,
    **scatter_kwargs,
) -> matplotlib.axes.Axes:
    """
    Seaborn/Matplotlib wrapper: draws a scatter plot and places non-crossing callout labels.
    """
    created_ax = ax is None
    if created_ax:
        _, ax = plt.subplots(figsize=(8.0, 6.5), dpi=300)
    if sns is not None:
        sns.scatterplot(data=data, x=x, y=y, ax=ax, **scatter_kwargs)
    else:
        kw = {k: v for k, v in scatter_kwargs.items() if k != "hue"}
        ax.scatter(data[x], data[y], **kw)

    if created_ax and len(data) > 0:
        xv = data[x].to_numpy(dtype=float)
        yv = data[y].to_numpy(dtype=float)
        x_span = max(1e-6, float(np.ptp(xv)))
        y_span = max(1e-6, float(np.ptp(yv)))
        ax.set_xlim(xv.min() - 0.25 * x_span, xv.max() + 0.28 * x_span)
        ax.set_ylim(yv.min() - 0.22 * y_span, yv.max() + 0.25 * y_span)

    callout_labels(
        ax,
        data[x].to_numpy(dtype=float),
        data[y].to_numpy(dtype=float),
        data[label].astype(str).tolist(),
        style=style,
        cluster_radius_pt=cluster_radius_pt,
        draw_outline=draw_outline,
        fontsize=fontsize,
    )
    return ax


def audit_label_placement(
    ax: matplotlib.axes.Axes,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    texts: Sequence[matplotlib.text.Text],
    leader_segments_data: Sequence[tuple[int, np.ndarray, np.ndarray]],
    marker_radius_pt: float = 4.8,
) -> dict[str, int]:
    """
    Audit a labeled Matplotlib Axes in display (pixel) space for 5 geometric failure modes:
    - text_text: overlapping text bounding boxes
    - text_marker: text bounding box overlapping a scatter marker disc
    - line_text: leader line slicing through another label's bounding box
    - line_line: two leader lines crossing each other
    - line_marker: leader line passing through another point's scatter marker disc
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_pt = fig.dpi / 72.0
    marker_r_px = marker_radius_pt * px_per_pt

    pts_data = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    pts_px = ax.transData.transform(pts_data)

    bboxes = []
    for t in texts:
        b = t.get_window_extent(renderer)
        w, h = b.width, b.height
        bboxes.append(Bbox.from_bounds(b.x0 + 0.02 * w, b.y0 + 0.06 * h, 0.96 * w, 0.88 * h))

    text_text = sum(
        1 for i in range(len(bboxes)) for j in range(i + 1, len(bboxes)) if bboxes[i].overlaps(bboxes[j])
    )

    text_marker = 0
    for b in bboxes:
        exp = Bbox.from_bounds(b.x0 - 0.75 * marker_r_px, b.y0 - 0.75 * marker_r_px, b.width + 1.5 * marker_r_px, b.height + 1.5 * marker_r_px)
        if any(exp.contains(p_px[0], p_px[1]) for p_px in pts_px):
            text_marker += 1

    segs_px = []
    for owner_idx, p0, p1 in leader_segments_data:
        s0 = ax.transData.transform(p0)
        s1 = ax.transData.transform(p1)
        if float(np.hypot(*(s1 - s0))) > 3.0 * px_per_pt:
            segs_px.append((owner_idx, s0, s1))

    line_text = sum(
        1
        for owner_idx, s0, s1 in segs_px
        for t_idx, b in enumerate(bboxes)
        if t_idx != owner_idx and _segment_intersects_bbox(s0, s1, b)
    )
    line_line = sum(
        1
        for i in range(len(segs_px))
        for j in range(i + 1, len(segs_px))
        if _segments_properly_cross(segs_px[i][1], segs_px[i][2], segs_px[j][1], segs_px[j][2])
    )
    line_marker = sum(
        1
        for owner_idx, s0, s1 in segs_px
        for m_idx, p_px in enumerate(pts_px)
        if m_idx != owner_idx and _segment_circle_dist(s0, s1, p_px) < 0.85 * marker_r_px
    )

    total = text_text + text_marker + line_text + line_line + line_marker
    return {
        "text_text": text_text,
        "text_marker": text_marker,
        "line_text": line_text,
        "line_line": line_line,
        "line_marker": line_marker,
        "total_issues": total,
    }


def register_matplotlib_accessor() -> None:
    """Attach `.callout_labels(...)` directly to `matplotlib.axes.Axes`."""
    matplotlib.axes.Axes.callout_labels = callout_labels


# Automatically register `ax.callout_labels(...)` on import
register_matplotlib_accessor()


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Visualize scatter data with non-crossing callout labels.")
    parser.add_argument("input", type=Path, help="Input CSV/TSV file path")
    parser.add_argument("--x", required=True, help="Column name for X axis")
    parser.add_argument("--y", required=True, help="Column name for Y axis")
    parser.add_argument("--label", required=True, help="Column name for point labels")
    parser.add_argument("--hue", default=None, help="Optional column name for color grouping")
    parser.add_argument("--style", choices=["ellipse", "circle", "bank"], default="ellipse", help="Callout topology")
    parser.add_argument("--radius", type=float, default=28.5, help="Cluster threshold in typographic points")
    parser.add_argument("--no-outline", action="store_true", help="Hide dashed ellipse/circle outline")
    parser.add_argument("-o", "--output", type=Path, default=Path("callout_plot.png"), help="Output image path")
    args = parser.parse_args()

    sep = "\t" if args.input.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(args.input, sep=sep)

    fig, ax = plt.subplots(figsize=(8.5, 7.0), dpi=300)
    scatter_kw = {"s": 70}
    if args.hue and args.hue in df.columns:
        scatter_kw["hue"] = args.hue

    x_vals = df[args.x].to_numpy(dtype=float)
    y_vals = df[args.y].to_numpy(dtype=float)
    x_span = max(1e-6, float(np.ptp(x_vals)))
    y_span = max(1e-6, float(np.ptp(y_vals)))
    ax.set_xlim(x_vals.min() - 0.25 * x_span, x_vals.max() + 0.28 * x_span)
    ax.set_ylim(y_vals.min() - 0.22 * y_span, y_vals.max() + 0.25 * y_span)

    callout_scatterplot(
        data=df,
        x=args.x,
        y=args.y,
        label=args.label,
        ax=ax,
        style=args.style,
        cluster_radius_pt=args.radius,
        draw_outline=not args.no_outline,
        **scatter_kw,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    _cli()
