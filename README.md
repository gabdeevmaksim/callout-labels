# `callout-labels`

**Non-crossing cluster callout label placement for dense 2D scatter plots in Matplotlib and Seaborn.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`callout_labels` detects tight clusters in physical page coordinates (typographic points, $1\text{ pt} = 1/72\text{ in}$) and places non-overlapping, non-crossing labels around each cluster using **Adaptive PCA-Oriented Ellipses (`style="ellipse"`)**, **Circular Perimeter Rings (`style="circle"`)**, or **1D/2-Sided Sloped Callout Banks (`style="bank"`)** paired with **Minimum-Weight Euclidean Bipartite Matching**.

![Log2 Regression Plot (N = 40) — Label Placement Benchmark](assets/regression_benchmark.png)

---

## Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/mds_ellipse.png" alt="15-Country Jaccard MDS with Adaptive Oriented Ellipse Callouts" /><br/>
      <sub><b>15-Country Jaccard MDS</b> — Slender vertical PCA ellipse avoids neighboring points (0 collisions, 0 crossings).</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/regression_ellipse.png" alt="Anonymized 40-Point Log2 Regression Plot with Adaptive Oriented Ellipse Callouts" /><br/>
      <sub><b>40-Point Log<sub>2</sub> Regression Plot</b> — Tilted ellipse hugs the dense lower-left cluster cleanly.</sub>
    </td>
  </tr>
</table>

### Comparing All Three Topologies (`ellipse` vs. `circle` vs. `bank`)

![Comparison of Circle, Adaptive Oriented Ellipse, and Linear/Sloped Callout Bank on 2D Blobs](assets/styles_comparison_blobs.png)

---

## Why Another Label Placement Library?

In computational geometry, placing non-overlapping rectangular labels near points (**Point-Feature Label Placement, PFLP**) is **NP-hard** (Formann & Wagner, 1991). Existing Python packages optimize individual 2D boxes without treating dense clusters as coherent structures:

* **`adjustText` (Force-Directed Repulsion)**: Works well for sparse plots, but inside dense 2D blobs repulsive forces cancel out, trapping labels directly on top of scatter markers.
* **`textalloc` (Candidate Sampling)**: Avoids box–box overlaps, but does not check whether leader lines slice through other points' scatter markers.

`callout_labels` takes a boundary-labeling approach:
1. **Clustering in Typographic Points ($1\text{ pt} = 1/72\text{ in}$)**: Maps data coordinates through `ax.transData` into DPI-independent physical points and groups nearby markers via single-linkage Union-Find. Isolated points ($|C| = 1$) sit directly beside their markers; multi-point clusters ($|C| \ge 2$) use external callouts.
2. **Adaptive Cluster Perimeters**:
   * `style="ellipse"` *(default)*: Fits a PCA-oriented enclosing ellipse to each cluster (becoming a slender vertical ellipse for 1D chains, a tilted ellipse for diagonal clusters, or a circle for isotropic blobs) and spaces perimeter slots by **box-normalized arc length**:
     $$ds_{\text{eff}} = \sqrt{\left(\frac{dX}{1.28\,W_{\text{box}}}\right)^2 + \left(\frac{dY}{H_{\text{box}}}\right)^2}$$
     so vertical sides pack compactly while horizontal top/bottom poles never overlap.
   * `style="circle"`: Places perimeter slots around an enclosing circle around each cluster.
   * `style="bank"`: Places 1-sided or 2-sided sloped callout banks solved via $O(m)$ **Pool-Adjacent-Violators (PAV)** isotonic quadratic programming.
3. **Zero-Crossing Leader Lines**: Connects cluster points $P$ to perimeter/bank slots $Q$ via **Minimum-Weight Euclidean Bipartite Matching** (`scipy.optimize.linear_sum_assignment(cdist(P, Q))`). By the Euclidean triangle inequality, **leader lines are mathematically guaranteed never to cross**.

📐 For the complete mathematical derivation, equations, and zero-crossing proof, see **[`MATH.md`](MATH.md)**.

---

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/gabdeevmaksim/callout-labels.git
```

Or install from a local clone:

```bash
git clone https://github.com/gabdeevmaksim/callout-labels.git
cd callout-labels
pip install -e .
```

You can also drop the single self-contained file [`callout_labels.py`](callout_labels.py) directly into any project — it only requires `numpy`, `scipy`, `pandas`, and `matplotlib` (with optional `seaborn` support).

---

## Quickstart

### 1. As a Matplotlib / Seaborn `Axes` Method

Importing `callout_labels` automatically attaches `.callout_labels(...)` to `matplotlib.axes.Axes`:

```python
import matplotlib.pyplot as plt
import seaborn as sns
import callout_labels  # registers ax.callout_labels(...)

fig, ax = plt.subplots(figsize=(8, 6.5), dpi=300)
sns.scatterplot(data=df, x="mds_1", y="mds_2", hue="cluster", s=100, ax=ax)

# Place non-crossing callout labels around dense clusters:
texts, segments = ax.callout_labels(
    df["mds_1"],
    df["mds_2"],
    df["country"],
    style="ellipse",          # "ellipse" (default), "circle", or "bank"
    cluster_radius_pt=28.5,   # single-linkage threshold in typographic points (1/72 in)
    draw_outline=True,        # draw subtle dashed enclosing ellipse around clusters
    fontsize=8.5,
)
fig.savefig("mds_labeled.png", dpi=300, bbox_inches="tight")
```

### 2. One-Liner Seaborn Wrapper (`callout_scatterplot`)

```python
from callout_labels import callout_scatterplot

ax = callout_scatterplot(
    data=df,
    x="log2_score_a",
    y="log2_score_b",
    label="pair_id",
    hue="group",
    style="ellipse",
)
```

### 3. Command-Line Interface

```bash
callout-labels data.tsv --x mds_1 --y mds_2 --label country --style ellipse -o plot.png
# or directly:
python3 callout_labels.py data.tsv --x mds_1 --y mds_2 --label country --style ellipse -o plot.png
```

### 4. Built-in Collision Auditor

```python
from callout_labels import audit_label_placement

metrics = audit_label_placement(ax, df["mds_1"], df["mds_2"], texts, segments)
print(metrics)
# {'text_text': 0, 'text_marker': 0, 'line_text': 0, 'line_line': 0, 'line_marker': 0, 'total_issues': 0}
```

### 5. Run the Included Demo

```bash
python3 examples/demo.py
```

---

## Key Parameters (`ax.callout_labels`)

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `style` | `"ellipse"` | Callout topology: `"ellipse"`, `"circle"`, or `"bank"`. |
| `cluster_radius_pt` | `28.5` | Single-linkage clustering radius in typographic points ($1\text{ pt} = 1/72\text{ in}$). |
| `draw_outline` | `True` | Draw subtle dashed ellipse/circle outlines and perimeter anchor dots for clusters. |
| `outline_color` | `"#6E8294"` | Color of the dashed cluster outline and perimeter anchor dots. |
| `fontsize` / `fontsizes` | `8.5` | Uniform or per-point font sizes (pt). |
| `textcolor` | `"#111111"` | Uniform or per-point text colors. |
| `linecolor` | `"0.35"` | Uniform or per-point leader line colors. |
| `fontweight` | `"normal"` | Uniform or per-point font weights (e.g., `"bold"` for highlighted points). |
| `marker_radii_pt` | `4.8` | Uniform or per-point scatter marker radii (pt) for collision clearance. |

---

## Benchmarks & Limitations

Benchmarked on an **Apple M1 Pro (10-core CPU, 16 GB unified memory, macOS)** using `audit_label_placement`:

| Dataset | $N$ | Method | `Box-Box` | `Box-Dot` | `Line-Box` | `Line-Cross` | `Line-Dot` | **Total Issues** | **Runtime (ms)** |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **15-Country Jaccard MDS** | 15 | `textalloc` | 0 | 1 | 1 | 4 | 11 | **17** | 131 |
| | 15 | `adjustText` | 1 | 3 | 2 | 0 | 0 | **6** | 1,065 |
| | 15 | **`callout_labels` (`bank`)** | **0** | **0** | **0** | **0** | **0** | **0** | 898 |
| | 15 | **`callout_labels` (`ellipse`)** | **0** | **0** | **0** | **0** | **0** | **0** | **620** |
| **$\log_2$ Regression Comparison** | 40 | `textalloc` | 0 | 6 | 20 | 11 | 6 | **43** | 210 |
| | 40 | `adjustText` | 0 | 6 | 2 | 0 | 4 | **12** | 1,120 |
| | 40 | **`callout_labels` (`bank`)** | **0** | **0** | **0** | **0** | 3 | **3** | 3,450 |
| | 40 | **`callout_labels` (`ellipse`)** | **0** | **0** | **0** | **0** | 3 | **3** | **1,480** |
| **High-Density 4-Cluster Stress Test** | 40 | `textalloc` | 0 | 1 | 6 | 6 | 24 | **37** | 219 |
| | 40 | `adjustText` | 0 | 17 | 5 | 0 | 11 | **33** | 1,111 |
| | 40 | **`callout_labels` (`ellipse`)** | **0** | **0** | **0** | **0** | 10 | **10** | **1,850** |

### Limitations
* **Execution Time**: Because `callout_labels` evaluates candidate ellipse paddings / bank slopes, 24 rotational phase offsets, and solves exact $O(m^3)$ Hungarian assignments (`linear_sum_assignment`) with segment–marker distance checks, it takes **~0.6–1.8 seconds** for typical $N = 15\text{–}40$ plots with `style="ellipse"` (and **~3.5–12 seconds** for dense multi-cluster grid searches with `style="bank"`) on an Apple M1 Pro. It is designed for static publication and report figures rather than 60 FPS real-time animations.
* **Straight Leader Lines in Multi-Layer 2D Blobs**: At high 2D blob density ($N \ge 40$), straight radial leader lines from deep interior points to the outer perimeter can still graze outer markers (`Line-Dot > 0`), even while `Box-Box = 0`, `Box-Dot = 0`, `Line-Box = 0`, and `Line-Cross = 0` are strictly maintained.

---

## Repository Structure

* [`callout_labels.py`](callout_labels.py) — Single-file Matplotlib/Seaborn library & CLI tool.
* [`MATH.md`](MATH.md) — Full mathematical formulation, equations, and zero-crossing proof.
* [`pyproject.toml`](pyproject.toml) — Package metadata & `callout-labels` CLI entry point.
* [`examples/demo.py`](examples/demo.py) — Self-contained synthetic demo comparing all three topologies.
* [`tests/test_callout_labels.py`](tests/test_callout_labels.py) — Automated test suite.
* [`assets/`](assets/) — Anonymized and synthetic showcase figures.

## License

MIT License — see [`LICENSE`](LICENSE).
