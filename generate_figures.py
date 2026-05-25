import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.style.use("seaborn-v0_8-whitegrid")

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


BASE_PARAMS = {
    "B": 1.0,
    "omega": 0.7,
    "eta_H": 1.8,
    "eta_L": 0.8,
    "ce": 0.6,
    "cp": 0.45,
}


def effective_return(alpha, mu, pi, rho=0.0, omega=0.7, eta_H=1.8, eta_L=0.8):
    eta = pi * eta_H + (1 - pi) * eta_L
    return mu * (omega * (1 - alpha) + (1 - omega) * (1 - rho) * eta)


def solve(alpha, mu, pi=0.4, rho=0.0, B=1.0, omega=0.7, eta_H=1.8, eta_L=0.8, ce=0.6, cp=0.45, grid_size=4000):
    A = effective_return(alpha, mu, pi, rho=rho, omega=omega, eta_H=eta_H, eta_L=eta_L)
    best_v = -1e18
    best_e = 0.0
    for i in range(grid_size + 1):
        e = B * i / grid_size
        p = B - e
        value = omega * alpha * math.log(1 + e) + A * math.log(1 + p) - ce * e * e / 2 - cp * p * p / 2
        if value > best_v:
            best_v = value
            best_e = e
    return best_e, B - best_e, best_v


def platform_dominant_threshold(mu, pi, rho=0.0, alpha_grid=None):
    if alpha_grid is None:
        alpha_grid = np.linspace(0.2, 0.95, 151)
    feasible = []
    for alpha in alpha_grid:
        e, p, _ = solve(float(alpha), float(mu), pi=float(pi), rho=float(rho), **BASE_PARAMS)
        if p >= e:
            feasible.append(alpha)
    if not feasible:
        return np.nan
    return float(feasible[-1])


def make_alpha_curves(mu):
    alphas = np.linspace(0.2, 0.95, 80)
    e_vals = []
    p_vals = []
    for alpha in alphas:
        e, p, _ = solve(float(alpha), mu, pi=0.4, **BASE_PARAMS)
        e_vals.append(e)
        p_vals.append(p)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(alphas, e_vals, label=r"$e^*$ exam-oriented input", color="#c44e52", linewidth=2.2)
    ax.plot(alphas, p_vals, label=r"$p^*$ platform-oriented input", color="#55a868", linewidth=2.2)
    ax.set_xlabel(r"Screening weight $\alpha$")
    ax.set_ylabel("Optimal allocation")
    ax.set_title(fr"Comparative statics under credibility $\mu={mu}$")
    ax.set_ylim(0, 1)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"comparative_alpha_mu_{str(mu).replace('.', '_')}.png", dpi=220)
    plt.close(fig)


def make_heatmap():
    alphas = np.linspace(0.2, 0.95, 100)
    mus = np.linspace(0.1, 0.9, 100)
    z = np.zeros((len(mus), len(alphas)))
    for i, mu in enumerate(mus):
        for j, alpha in enumerate(alphas):
            _, p, _ = solve(float(alpha), float(mu), pi=0.4, **BASE_PARAMS)
            z[i, j] = p

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    im = ax.imshow(z, origin="lower", aspect="auto", extent=[alphas.min(), alphas.max(), mus.min(), mus.max()], cmap="viridis")
    ax.set_xlabel(r"Screening weight $\alpha$")
    ax.set_ylabel(r"Institutional credibility $\mu$")
    ax.set_title(r"Heatmap of optimal platform investment $p^*$")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$p^*$")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "heatmap_pstar_alpha_mu.png", dpi=220)
    plt.close(fig)


def make_frontier_by_pi():
    mus = np.linspace(0.1, 0.9, 70)
    pis = [0.2, 0.4, 0.7]
    colors = ["#c44e52", "#4c72b0", "#55a868"]
    labels = [r"$\pi=0.2$", r"$\pi=0.4$", r"$\pi=0.7$"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for pi, color, label in zip(pis, colors, labels):
        frontier = [platform_dominant_threshold(mu=float(mu), pi=float(pi)) for mu in mus]
        ax.plot(mus, frontier, color=color, linewidth=2.2, label=label)
    ax.set_xlabel(r"Institutional credibility $\mu$")
    ax.set_ylabel(r"Threshold screening weight $\alpha^{\dagger}$")
    ax.set_title("Platform-dominant frontier under different beliefs")
    ax.set_ylim(0.2, 0.95)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "frontier_platform_dominance_by_pi.png", dpi=220)
    plt.close(fig)


def make_frontier_with_fraud():
    mus = np.linspace(0.1, 0.9, 70)
    fraud_levels = [0.0, 0.2, 0.4]
    colors = ["#4c72b0", "#dd8452", "#c44e52"]
    labels = [r"$\rho=0.0$", r"$\rho=0.2$", r"$\rho=0.4$"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for rho, color, label in zip(fraud_levels, colors, labels):
        frontier = [platform_dominant_threshold(mu=float(mu), pi=0.4, rho=float(rho)) for mu in mus]
        ax.plot(mus, frontier, color=color, linewidth=2.2, label=label)
    ax.set_xlabel(r"Institutional credibility $\mu$")
    ax.set_ylabel(r"Threshold screening weight $\alpha^{\dagger}$")
    ax.set_title("Frontier shift under certification fraud")
    ax.set_ylim(0.2, 0.95)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "frontier_fraud_comparison.png", dpi=220)
    plt.close(fig)


def main():
    make_alpha_curves(0.25)
    make_alpha_curves(0.55)
    make_heatmap()
    make_frontier_by_pi()
    make_frontier_with_fraud()


if __name__ == "__main__":
    main()