"""
Visualization of f(r, θ, φ) = 1/r
====================================
The function 1/r is spherically symmetric — it depends only on r,
not on the angular coordinates θ or φ. This script demonstrates the
singularity at the origin and the function's behavior across several
scientifically meaningful plot types.

Plots produced:
  1. 1D radial profile (linear scale)
  2. 1D radial profile (log-log scale) — reveals power-law behavior
  3. 2D cross-section heatmap in the XY plane (log-scale color)
  4. 2D cross-section with equipotential contours
  5. 3D surface plot of the 2D cross-section (clipped for visibility)
  6. Gradient field (∇f = -r̂/r²) — vector field in 2D
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

# ── aesthetics ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#0d1117",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.6,
    "font.family":      "monospace",
    "axes.titleweight": "bold",
})

ACCENT   = "#58a6ff"   # blue
ACCENT2  = "#f78166"   # orange-red (singularity indicator)
CMAP     = "plasma"

# ── helpers ──────────────────────────────────────────────────────────────────
R_MIN = 0.05   # avoid the true singularity at r = 0
R_MAX = 5.0

def f(r):
    """f(r) = 1/r  (safe — caller must ensure r > 0)."""
    return 1.0 / r


# ════════════════════════════════════════════════════════════════════════════
# Figure layout
# ════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 14), facecolor="#0d1117")
fig.suptitle(
    r"$f(r,\theta,\phi) = \dfrac{1}{r}$ — Coulomb / Newtonian Potential",
    fontsize=20, color="#e6edf3", y=0.98, fontfamily="sans-serif"
)

gs = GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38,
              left=0.06, right=0.97, top=0.92, bottom=0.06)

ax1 = fig.add_subplot(gs[0, 0])          # 1-D linear
ax2 = fig.add_subplot(gs[0, 1])          # 1-D log-log
ax3 = fig.add_subplot(gs[0, 2])          # 2-D heatmap
ax4 = fig.add_subplot(gs[1, 0])          # contour / equipotentials
ax5 = fig.add_subplot(gs[1, 1],
                      projection="3d")   # 3-D surface
ax6 = fig.add_subplot(gs[1, 2])          # gradient / vector field


# ── 1. 1-D radial profile, linear axes ──────────────────────────────────────
r1 = np.linspace(R_MIN, R_MAX, 2000)

ax1.plot(r1, f(r1), color=ACCENT, lw=2)
ax1.axvline(0, color=ACCENT2, lw=1.2, ls="--", label="singularity r = 0")
ax1.set_xlim(0, R_MAX)
ax1.set_ylim(0, 12)
ax1.set_xlabel("r")
ax1.set_ylabel("f(r) = 1/r")
ax1.set_title("Radial Profile  (linear)")
ax1.grid(True)
ax1.legend(fontsize=8, framealpha=0.3)
# annotation: slope indicator
ax1.annotate("→ ∞  as  r → 0⁺", xy=(0.35, 8), fontsize=8,
             color=ACCENT2, style="italic")


# ── 2. log-log — reveals power law f ~ r⁻¹ ───────────────────────────────
r2 = np.logspace(np.log10(R_MIN), np.log10(R_MAX), 500)

ax2.loglog(r2, f(r2), color=ACCENT, lw=2, label=r"$1/r$")
# reference line: slope = -1
r_ref = np.array([0.1, 4.0])
ax2.loglog(r_ref, 1.0 / r_ref, color="#3fb950", lw=1.5,
           ls="--", label="slope = −1  (power law)")
ax2.set_xlabel("r  (log)")
ax2.set_ylabel("f(r)  (log)")
ax2.set_title("Log-Log  — Power Law")
ax2.grid(True, which="both")
ax2.legend(fontsize=8, framealpha=0.3)
ax2.annotate(r"$f \propto r^{-1}$", xy=(0.8, 2.2), fontsize=11,
             color="#3fb950")


# ── 3. 2-D cross-section heatmap in XY plane (z = 0) ────────────────────
N = 500
xy = np.linspace(-R_MAX, R_MAX, N)
X, Y = np.meshgrid(xy, xy)
R_2d = np.sqrt(X**2 + Y**2)
R_2d_safe = np.where(R_2d < R_MIN, R_MIN, R_2d)
F_2d = f(R_2d_safe)

im = ax3.imshow(
    np.log10(F_2d),
    extent=[-R_MAX, R_MAX, -R_MAX, R_MAX],
    origin="lower",
    cmap=CMAP,
    aspect="equal",
    interpolation="bilinear",
)
cbar = fig.colorbar(im, ax=ax3, pad=0.02, fraction=0.046)
cbar.set_label(r"$\log_{10}(1/r)$", color="#e6edf3")
cbar.ax.yaxis.set_tick_params(color="#8b949e")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")

ax3.set_xlabel("x")
ax3.set_ylabel("y")
ax3.set_title(r"2-D Heatmap  $\log_{10}(f)$  in XY-plane")
# mark singularity
ax3.plot(0, 0, "o", color=ACCENT2, ms=7, label="singularity")
ax3.legend(fontsize=8, framealpha=0.3)


# ── 4. Equipotential contours ─────────────────────────────────────────────
levels = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
cs = ax4.contour(X, Y, F_2d, levels=levels, cmap="cool", linewidths=1.4)
ax4.clabel(cs, fmt=r"$f=%.2f$", fontsize=7, colors="#e6edf3")
ax4.set_xlim(-R_MAX, R_MAX)
ax4.set_ylim(-R_MAX, R_MAX)
ax4.set_aspect("equal")
ax4.set_xlabel("x")
ax4.set_ylabel("y")
ax4.set_title("Equipotential Contours")
ax4.plot(0, 0, "x", color=ACCENT2, ms=10, mew=2)
ax4.grid(True)
ax4.annotate("(singularity)", xy=(0.05, 0.05), xycoords="data",
             fontsize=7, color=ACCENT2)


# ── 5. 3-D surface (clipped to avoid spike dominating the view) ───────────
N3 = 120
xy3 = np.linspace(-R_MAX, R_MAX, N3)
X3, Y3 = np.meshgrid(xy3, xy3)
R3 = np.sqrt(X3**2 + Y3**2)
R3_safe = np.where(R3 < R_MIN, R_MIN, R3)
Z3 = f(R3_safe)
Z3_clipped = np.clip(Z3, 0, 6)   # clip the spike for visual clarity

surf = ax5.plot_surface(
    X3, Y3, Z3_clipped,
    cmap=CMAP,
    linewidth=0,
    antialiased=True,
    alpha=0.92,
    norm=mcolors.PowerNorm(gamma=0.45, vmin=0, vmax=6)
)
ax5.set_facecolor("#0d1117")
ax5.xaxis.pane.fill = False
ax5.yaxis.pane.fill = False
ax5.zaxis.pane.fill = False
ax5.set_xlabel("x", labelpad=4)
ax5.set_ylabel("y", labelpad=4)
ax5.set_zlabel("f  (clipped ≤ 6)", labelpad=4)
ax5.set_title("3-D Surface  (clipped)")
ax5.view_init(elev=30, azim=-55)
fig.colorbar(surf, ax=ax5, pad=0.08, fraction=0.03, shrink=0.6)


# ── 6. Gradient vector field  ∇f = −r̂/r² ────────────────────────────────
Ng = 20
xg = np.linspace(-R_MAX, R_MAX, Ng)
Xg, Yg = np.meshgrid(xg, xg)
Rg = np.sqrt(Xg**2 + Yg**2)
# avoid origin exactly
mask = Rg > 0.3
Ug = np.where(mask, -Xg / Rg**3, 0.0)
Vg = np.where(mask, -Yg / Rg**3, 0.0)

# normalize for display (direction only), scale by 1/r for magnitude hint
mag = np.sqrt(Ug**2 + Vg**2)
mag_safe = np.where(mag > 0, mag, 1.0)
Ug_n = Ug / mag_safe * np.where(mask, 1.0 / Rg, 0)
Vg_n = Vg / mag_safe * np.where(mask, 1.0 / Rg, 0)

q = ax6.quiver(Xg, Yg, Ug_n, Vg_n,
               mag,
               cmap="plasma",
               scale=None,
               pivot="mid",
               width=0.004,
               headwidth=3,
               headlength=4)
fig.colorbar(q, ax=ax6, pad=0.02, fraction=0.046,
             label="|∇f|  (relative)")

ax6.set_xlim(-R_MAX, R_MAX)
ax6.set_ylim(-R_MAX, R_MAX)
ax6.set_aspect("equal")
ax6.set_xlabel("x")
ax6.set_ylabel("y")
ax6.set_title(r"Gradient Field  $\nabla f = -\hat{r}/r^2$")
ax6.plot(0, 0, "o", color=ACCENT2, ms=8, zorder=5, label="singularity")
ax6.legend(fontsize=8, framealpha=0.3)
ax6.grid(True)


# ── save ──────────────────────────────────────────────────────────────────
plt.savefig("/mnt/user-data/outputs/1_over_r_visualization.png",
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
plt.show()
print("Saved → /mnt/user-data/outputs/1_over_r_visualization.png")
