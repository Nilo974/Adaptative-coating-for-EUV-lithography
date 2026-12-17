from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar

from stack_model import MultilayerConfig, bragg_guess_nm, compute_reflectance
from optimizer import compute_afe_rms


def apodization_uniformity(R: np.ndarray) -> float:
    """Calcule l'uniformité d'apodisation (R_max - R_min) / (R_max + R_min)."""
    return float((R.max() - R.min()) / (R.max() + R.min()))


def find_best_uniform_period(
    config: MultilayerConfig,
    aoi_all_deg: np.ndarray,
    margin: float = 0.03,
    polarization: str = "u",
) -> float:
    """Trouve la meilleure période constante d_unif* maximisant R moyen sur tous les rayons."""
    q_angles = np.quantile(aoi_all_deg, np.linspace(0.0, 1.0, 51))
    d0 = float(bragg_guess_nm(config, np.median(aoi_all_deg)))

    def loss(d_nm: float) -> float:
        R = compute_reflectance(config, d_nm, q_angles, polarization=polarization)
        return 1.0 - float(np.mean(R))

    d_scan = np.linspace((1.0 - margin) * d0, (1.0 + margin) * d0, 25)
    losses = [loss(float(d)) for d in d_scan]
    i_best = int(np.argmin(losses))
    lo = float(d_scan[max(0, i_best - 1)])
    hi = float(d_scan[min(len(d_scan) - 1, i_best + 1)])

    sol = minimize_scalar(loss, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    return float(sol.x)


def evaluate_uniform_vs_graded(
    rays_df: pd.DataFrame,
    res_df: pd.DataFrame,
    coeffs: np.ndarray,
    config: MultilayerConfig,
    polarization: str = "u",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Évalue R_unif et R_grad sur chaque rayon individuel et retourne les métriques clés."""
    r_rays = rays_df["r_mm"].to_numpy(dtype=float)
    aoi_rays = rays_df["aoi_deg"].to_numpy(dtype=float)

    d_unif = find_best_uniform_period(config, aoi_rays, polarization=polarization)
    R_unif = compute_reflectance(config, d_unif, aoi_rays, polarization=polarization)

    d_fit_rays = np.polyval(coeffs, r_rays)
    d_min, d_max = float(d_fit_rays.min()), float(d_fit_rays.max())
    t_min, t_max = float(aoi_rays.min()), float(aoi_rays.max())

    d_grid = np.linspace(d_min - 1e-4, d_max + 1e-4, 35)
    t_grid = np.linspace(max(0.0, t_min - 1e-3), t_max + 1e-3, 50)
    R_grid = np.vstack([
        compute_reflectance(config, float(d), t_grid, polarization=polarization)
        for d in d_grid
    ])
    interp = RegularGridInterpolator((d_grid, t_grid), R_grid, bounds_error=False, fill_value=None)
    R_grad = np.asarray(interp(np.column_stack([d_fit_rays, aoi_rays])), dtype=float)

    afe_rms, _, _ = compute_afe_rms(res_df["r_mm"], res_df["d_fit_nm"], config.n_bilayers)
    metrics = {
        "d_unif_nm": d_unif,
        "d_min_nm": d_min,
        "d_max_nm": d_max,
        "grad_pct": (d_max / d_min - 1.0) * 100.0,
        "R_unif_mean": float(R_unif.mean()),
        "R_unif_min": float(R_unif.min()),
        "R_unif_max": float(R_unif.max()),
        "apod_unif": apodization_uniformity(R_unif),
        "R_grad_mean": float(R_grad.mean()),
        "R_grad_min": float(R_grad.min()),
        "R_grad_max": float(R_grad.max()),
        "apod_grad": apodization_uniformity(R_grad),
        "afe_rms_nm": afe_rms,
    }
    return R_unif, R_grad, metrics


def plot_comparison(
    rays_df: pd.DataFrame,
    R_unif: np.ndarray,
    R_grad: np.ndarray,
    metrics: dict,
    mirror_name: str,
    config: MultilayerConfig,
    save_path: str | Path | None = None,
) -> None:
    """Figure 3 panneaux : R(r) uniforme vs gradué + cartes 2D pupille à échelle commune."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

    r = rays_df["r_mm"].to_numpy()
    order = np.argsort(r)
    ax1.plot(
        r[order],
        R_unif[order] * 100,
        "--",
        color="gray",
        lw=1.8,
        label=f"Uniforme (moy. {metrics['R_unif_mean']*100:.1f} %, apod. {metrics['apod_unif']*100:.1f} %)",
    )
    ax1.plot(
        r[order],
        R_grad[order] * 100,
        "-",
        color="tab:red",
        lw=2.0,
        label=f"Gradué (moy. {metrics['R_grad_mean']*100:.1f} %, apod. {metrics['apod_grad']*100:.2f} %)",
    )
    ax1.set_xlabel(f"Rayon r sur {mirror_name} (mm)")
    ax1.set_ylabel("Réflectivité R (%)")
    ax1.set_title(f"{mirror_name} — Profil radial R(r)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    vmin = min(R_unif.min(), R_grad.min()) * 100
    vmax = max(R_unif.max(), R_grad.max()) * 100

    for ax, vals, title in [
        (ax2, R_unif * 100, f"Uniforme (d = {metrics['d_unif_nm']:.4f} nm)"),
        (ax3, R_grad * 100, f"Gradué (+{metrics['grad_pct']:.2f} %)"),
    ]:
        sc = ax.scatter(
            rays_df["x_mm"],
            rays_df["y_mm"],
            c=vals,
            s=12,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        fig.colorbar(sc, ax=ax, label="R (%)")

    fig.suptitle(
        f"{mirror_name} — {config.name} | AFE non comp. = {metrics['afe_rms_nm']:.3f} nm RMS",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure enregistrée : {save_path}")
    plt.close(fig)
