"""Static versions of paper Figures 1 and 2."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.simulation import Paths, normalized_pnl
from src.stationary import mahalanobis


def plot_sample_paths(paths: Paths, crowded_level: np.ndarray, spot_price: float, out: Path) -> None:
    """Figure 1: basis, position versus target, and normalized P&L of the first path."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    basis, position, pnl = axes

    basis.plot(paths.t, paths.d[0], color="tab:blue", label=r"controlled $D_t$")
    basis.plot(paths.t, paths.d0[0], "--", color="tab:red", label=r"uncontrolled $D_t^0$")
    basis.plot(paths.t, crowded_level, ":", color="black", label=r"$m-\beta N_t$")
    basis.set(title="Basis", xlabel="t", ylabel="basis")

    position.plot(paths.t, paths.n[0], color="tab:blue", label=r"position $N_t$")
    position.plot(paths.t, paths.z[0], "--", color="tab:red", label=r"target $Z_t$")
    position.set(title="Position and target", xlabel="t", ylabel="stETH units")

    pnl.plot(paths.t, normalized_pnl(paths, spot_price)[0], color="tab:blue",
             label=r"$X_t/(S N_t)$")
    pnl.set(title=f"Normalized P&L (S = {spot_price:g})", xlabel="t", ylabel=r"$X_t/(S N_t)$")

    for axis in axes:
        axis.legend()
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_stationary_marginals(marginals: dict[str, np.ndarray], out: Path) -> None:
    """Figure 2: 1-, 2- and 3-sigma ellipses of the (N, D), (D, Z) and (E, D) marginals."""
    panels = [
        ("ND", r"$N-N^*$", r"$D-D^*$"),
        ("DZ", r"$D-D^*$", r"$Z-Z^*$"),
        ("ED", r"$E-E^*$", r"$D-D^*$"),
    ]
    radii = sorted(config.ELLIPSE_SIGMA_LEVELS)
    colors = plt.get_cmap("Blues")(np.linspace(0.9, 0.35, len(radii)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for axis, (name, x_label, y_label) in zip(axes, panels):
        covariance = marginals[name]
        limit = 1.1 * radii[-1] * np.sqrt(np.diag(covariance))
        x = np.linspace(-limit[0], limit[0], config.ELLIPSE_GRID_POINTS)
        y = np.linspace(-limit[1], limit[1], config.ELLIPSE_GRID_POINTS)
        points = np.stack(np.meshgrid(x, y), axis=-1)
        distance = mahalanobis(points, covariance)
        axis.contourf(x, y, distance, levels=[0.0, *radii], colors=colors)
        axis.plot(0.0, 0.0, "x", color="black")
        axis.set(title=f"({x_label}, {y_label})", xlabel=x_label, ylabel=y_label)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in colors]
    handles.append(plt.Line2D([], [], color="black", marker="x", linestyle=""))
    labels = [rf"{radius:g}$\sigma$" for radius in radii] + ["mean"]
    fig.legend(handles, labels, loc="upper center", ncol=len(labels))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)
