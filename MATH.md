# Mathematical Formulation of `callout-labels`

This document provides the complete mathematical formulation, proofs, and algorithmic details behind [`callout_labels.py`](callout_labels.py).

---

## 1. Problem Formulation & Complexity

Given $N$ 2D point features $P = \{p_1, \dots, p_N\} \subset \mathbb{R}^2$ and axis-aligned rectangular text labels $B_1, \dots, B_N$ with physical dimensions $(W_i, H_i)$ (measured in typographic points, $1\text{ pt} = 1/72\text{ in}$), **Point-Feature Label Placement (PFLP)** seeks label anchor positions such that no two label rectangles overlap and no label occludes a scatter marker.

* Even the fixed-position axis-aligned version is **NP-hard** (Formann & Wagner, 1991; Marks & Shieber, 1991), reducing to Maximum Independent Set on a rectangle intersection graph.
* When dense clusters require external callouts connected by straight-line segments $s_i = \overline{p_i q_i}$ (**Boundary / External Callout Labeling**, Bekos et al., 2006), a clean layout must simultaneously avoid five geometric failure modes:
  1. **Box–Box overlap**: $B_i \cap B_j \neq \emptyset$ for $i \neq j$.
  2. **Box–Dot overlap**: $B_i$ intersects any scatter marker disc $D(p_j, r_j)$.
  3. **Line–Box intersection**: leader segment $\overline{p_i q_i}$ intersects another label box $B_j$ ($j \neq i$).
  4. **Line–Line crossing**: $\overline{p_i q_i}$ properly intersects $\overline{p_j q_j}$ ($i \neq j$).
  5. **Line–Dot collision**: $\overline{p_i q_i}$ passes within marker radius $r_j$ of a non-owner point $p_j$ ($j \neq i$).

---

## 2. Scale-Invariant Clustering in Physical Page Space

Data coordinates can span arbitrary numerical scales (e.g., MDS coordinates in $[-0.4, 0.8]$ vs. log-scale scores in $[0, 7]$), whereas text glyphs and scatter markers have fixed physical sizes on the rendered page.

We map each point $p_i^{\mathrm{data}} = (x_i, y_i)$ through Matplotlib's data-to-display affine transform $T_{\mathrm{data}}$ and normalize by display density $\mathrm{px\_per\_pt} = \mathrm{DPI} / 72$:

$$
p_i = \frac{T_{\mathrm{data}}(x_i, y_i)}{\mathrm{DPI} / 72} \in \mathbb{R}^2 \quad (\text{in typographic points}).
$$

We then build an undirected neighborhood graph $G = (V, E)$ with edge $(i, j) \in E$ whenever $\|p_i - p_j\|_2 \le r_{\mathrm{cluster}}$ (default $r_{\mathrm{cluster}} = 28.5\text{ pt}$) and compute its connected components via **Union-Find** (single-linkage clustering):

* **Isolated points ($|C| = 1$)**: Placed directly adjacent to their marker among 8 compass offsets maximizing clearance from all neighboring points, placed boxes, leader segments, and cluster ellipses.
* **Dense clusters ($|C| = m \ge 2$)**: Assigned an external callout topology (`ellipse`, `circle`, or `bank`).

---

## 3. Adaptive PCA-Oriented Enclosing Ellipses (`style="ellipse"`)

For a cluster $C$ of $m \ge 2$ points $\{p_1, \dots, p_m\} \subset \mathbb{R}^2$ in typographic point space, let $\bar{p} = \frac{1}{m}\sum_{i=1}^m p_i$ be its centroid and compute the sample covariance matrix:

$$
\Sigma = \frac{1}{m - 1} \sum_{i=1}^{m} (p_i - \bar{p})(p_i - \bar{p})^{\top}.
$$

Eigendecomposition $\Sigma = U \Lambda U^{\top}$ yields orthonormal principal axes $u_1$ (major axis, largest eigenvalue) and $u_2$ (minor axis, perpendicular to $u_1$). Projecting points into the local PCA frame:

$$
\xi_i = (p_i - \bar{p})^{\top} u_1, \qquad \eta_i = (p_i - \bar{p})^{\top} u_2,
$$

we center the bounding box at $(\xi_{\mathrm{mid}}, \eta_{\mathrm{mid}}) = \left(\tfrac{1}{2}(\min \xi + \max \xi),\; \tfrac{1}{2}(\min \eta + \max \eta)\right)$ with center $c = \bar{p} + \xi_{\mathrm{mid}} u_1 + \eta_{\mathrm{mid}} u_2$. Let $s_1 = \max(5, \max_i |\xi_i - \xi_{\mathrm{mid}}|)$ and $s_2 = \max(4, \max_i |\eta_i - \eta_{\mathrm{mid}}|)$, and scale uniformly by:

$$
\lambda = \max\left(1,\; \max_{1 \le i \le m} \sqrt{\left(\frac{\xi_i - \xi_{\mathrm{mid}}}{s_1}\right)^2 + \left(\frac{\eta_i - \eta_{\mathrm{mid}}}{s_2}\right)^2}\right)
$$

so that the tight enclosing ellipse with semi-axes $(a_{\mathrm{tight}}, b_{\mathrm{tight}}) = (\lambda s_1, \lambda s_2)$ strictly contains every cluster point.

* **Thin 1D chains**: $a_{\mathrm{tight}} \gg b_{\mathrm{tight}}$ oriented along the chain axis.
* **Diagonal regression clusters**: $(u_1, u_2)$ aligns naturally with the cluster's slope.
* **Isotropic 2D blobs**: $a_{\mathrm{tight}} \approx b_{\mathrm{tight}}$, recovering a circle (`style="circle"` forces $a = b = R$).

Padded candidate ellipses are parameterized for $t \in [0, 2\pi)$ as:

$$
E(t) = c + (a \cos t)\,u_1 + (b \sin t)\,u_2
$$

with outward unit normal:

$$
\hat{n}(t) = \frac{\frac{\cos t}{a}\,u_1 + \frac{\sin t}{b}\,u_2}{\left\|\frac{\cos t}{a}\,u_1 + \frac{\sin t}{b}\,u_2\right\|_2}.
$$

---

## 4. Box-Normalized Arc-Length Slot Spacing

Text labels are wide horizontal rectangles ($W_{\mathrm{box}} \gg H_{\mathrm{box}}$). Placing $m$ anchors at uniform parameter angles $\Delta t = 2\pi / m$ (or even uniform Euclidean arc length $ds = \sqrt{dX^2 + dY^2}$) crowds labels together at the top and bottom poles of an ellipse, where consecutive labels are displaced horizontally rather than vertically.

Instead, we measure differential arc length along the ellipse perimeter in **normalized label-box units**:

$$
ds_{\mathrm{eff}} = \sqrt{\left(\frac{dX}{1.28\,W_{\mathrm{box}}}\right)^2 + \left(\frac{dY}{H_{\mathrm{box}} + 1.8}\right)^2},
$$

where $(W_{\mathrm{box}}, H_{\mathrm{box}})$ are the mean label bounding-box dimensions in the cluster. Letting $L_{\mathrm{eff}} = \oint_{\mathrm{valid}} ds_{\mathrm{eff}}$ be the total effective perimeter over valid (in-bounds, marker-free) perimeter points, we place $m$ slots at equal box-metric intervals:

$$
s_k(\phi) = \left(\phi + k \cdot \frac{L_{\mathrm{eff}}}{m}\right) \bmod L_{\mathrm{eff}}, \qquad k = 0, 1, \dots, m - 1,
$$

searching over 24 phase offsets $\phi \in \left[0, \frac{L_{\mathrm{eff}}}{m}\right)$ and multiple padding scales to minimize total leader length and eliminate all box–box, box–marker, and line–marker collisions.

* Along the **left and right flanks** ($|dY| \gg |dX|$), $ds_{\mathrm{eff}} \approx |dY| / (H_{\mathrm{box}} + 1.8)$, packing labels tightly in compact vertical stacks.
* Across the **top and bottom poles** ($|dX| \gg |dY|$), $ds_{\mathrm{eff}} \approx |dX| / (1.28\,W_{\mathrm{box}})$, automatically allocating full horizontal label clearance.

---

## 5. Sloped Callout Banks via Pool-Adjacent-Violators (`style="bank"`)

For `style="bank"`, labels for a cluster (or a 2-sided left/right partition of a cluster) are aligned along a sloped bank $x_k = x_0 + \beta (t_k - \bar{t})$ outside the cluster envelope.

Given cluster points sorted vertically by $y_1 \le y_2 \le \dots \le y_m$ and minimum vertical separation $\Delta y_{\min} = \max_i H_i + 1.8\text{ pt}$, we compute optimal vertical anchor coordinates $t_1 < t_2 < \dots < t_m$ by solving the strictly convex **1D Quadratic Program**:

$$
\min_{t_1, \dots, t_m} \sum_{k=1}^{m} (t_k - y_k)^2 \qquad \text{subject to} \qquad t_{k+1} - t_k \ge \Delta y_{\min}.
$$

Substituting $u_k = t_k - k \cdot \Delta y_{\min}$ and $\tilde{y}_k = y_k - k \cdot \Delta y_{\min}$ transforms this directly into **isotonic regression**:

$$
\min_{u_1 \le u_2 \le \dots \le u_m} \sum_{k=1}^{m} (u_k - \tilde{y}_k)^2,
$$

which the **Pool-Adjacent-Violators (PAV)** algorithm solves **globally and exactly in $O(m)$ time**. Because $t_{k+1} - t_k \ge \Delta y_{\min}$, consecutive labels occupy mutually disjoint horizontal bands, guaranteeing **`Box-Box = 0`** regardless of bank slope $\beta$.

---

## 6. Guaranteed Non-Crossing Leader Lines via Bipartite Matching

Given $m$ interior scatter points $P = \{p_1, \dots, p_m\} \subset \mathbb{R}^2$ and $m$ candidate perimeter or bank slots $Q = \{q_1, \dots, q_m\} \subset \mathbb{R}^2$, we assign each point $p_i$ to a unique slot $q_{\pi(i)}$ by solving the **Minimum-Weight Euclidean Bipartite Matching** problem via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`):

$$
\pi^* = \arg\min_{\pi \in S_m} \sum_{i=1}^{m} \|p_i - q_{\pi(i)}\|_2.
$$

### Theorem (Zero Crossing Leader Lines)
*Any optimal matching $\pi^*$ minimizing total Euclidean segment length $\sum_{i=1}^{m} \|p_i - q_{\pi(i)}\|_2$ produces pairwise non-crossing leader segments (`Line-Cross = 0`).*

### Proof
Suppose for contradiction that two matched segments $\overline{p_1 q_1}$ and $\overline{p_2 q_2}$ properly intersect at an interior point $X$. Consider replacing them with the uncrossed pair $\overline{p_1 q_2}$ and $\overline{p_2 q_1}$. By the strict **Euclidean triangle inequality** on the non-degenerate triangles $\triangle p_1 X q_2$ and $\triangle p_2 X q_1$:

$$
\|p_1 - q_2\|_2 < \|p_1 - X\|_2 + \|X - q_2\|_2,
$$

$$
\|p_2 - q_1\|_2 < \|p_2 - X\|_2 + \|X - q_1\|_2.
$$

Adding both inequalities and using colinearity of $(p_1, X, q_1)$ and $(p_2, X, q_2)$:

$$
\begin{aligned}
\|p_1 - q_2\|_2 + \|p_2 - q_1\|_2
&< \left(\|p_1 - X\|_2 + \|X - q_1\|_2\right) + \left(\|p_2 - X\|_2 + \|X - q_2\|_2\right) \\
&= \|p_1 - q_1\|_2 + \|p_2 - q_2\|_2.
\end{aligned}
$$

Uncrossing strictly reduces the objective value, contradicting the optimality of $\pi^*$. Hence no two leader lines can cross. $\blacksquare$

---

## 7. Complexity & Trade-Offs

For a cluster of size $m$:
* **Union-Find clustering**: $O(N^2)$ pairwise distances in typographic point space.
* **PAV isotonic solver (`style="bank"`)**: $O(m)$.
* **Hungarian assignment per candidate phase**: $O(m^3)$ via Jonker–Volgenant (`scipy.optimize.linear_sum_assignment`).
* **Total search per cluster**: $P_{\mathrm{pad}} \times 24$ phase evaluations for `ellipse`/`circle` (typically ~0.6–1.8 seconds total for $N = 15\text{–}40$ on an Apple M1 Pro, 10-core CPU, 16 GB RAM).

While `Box-Box = 0`, `Box-Dot = 0`, `Line-Box = 0`, and `Line-Cross = 0` hold across dense chains, diagonal clusters, and multi-cluster blobs, straight radial segments originating from deep interior points of multi-layer 2D blobs ($N \ge 40$) can still pass within a marker radius of outer points (`Line-Dot > 0`). Extending straight segments to bent/polyline leader routing around intermediate markers is a natural direction for future work.
