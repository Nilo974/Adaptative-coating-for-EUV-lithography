import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from stack_model import MultilayerConfig, bragg_guess_nm, compute_reflectance

def optimize_period_for_angles(
        config:MultilayerConfig,
        aoi_samples_deg: np.ndarray,
        margin: float = 0.03,
        polarization: str = "u",
    ) -> tuple[float, float]:
    """Trouve la période d* optimale (nm) maximisant R moyen sur aoi_samples_deg"""
    angles = np.asarray(aoi_samples_deg, dtype=float)
    # 3 angles représentatifs : min, max et moyenne suffisent et accélèrent le calcul

    eval_angles = np.unique([angles.min(), angles.mean(), angles.max()])
    d0 = float(bragg_guess_nm(config, angles.mean()))

    def loss(d_nm: float) -> float:
        R = compute_reflectance(config, d_nm, eval_angles, polarization=polarization)
        return 1.0 - float(np.mean(R))

    sol = minimize_scalar(loss,
                          bounds=((1.0-margin) * d0, (1.0 + margin) * d0),
                          method="bounded",
                          options = {"xatol": 1e-4}, #précision de 0.1pm sur la période d
                          )
    return float(sol.x), float(1.0 - sol.fun)

def optimize_radial_profile(
        df: pd.DataFrame,
        n_bins: int,
        config: MultilayerConfig,
        poly_deg: int = 4,
        polarization: str = "u",
)->tuple[pd.DataFrame, np.ndarray]:
    """Optimise d*(r) sur chaque anneau radial de df et ajuste un polynôme lisse"""
    bins = np.linspace(df["r_mm"].min(), df["r_mm"].max(), n_bins + 1)
    tmp = df.copy()
    tmp["r_bin"] = pd.cut(tmp["r_mm"], bins=bins, include_lowest = True)

    rows =[]
    for _, grp in tmp.groupby("r_bin", observed = True):
        aois = grp["aoi_deg"].to_numpy()
        d_opt, r_opt = optimize_period_for_angles(config, aois, polarization=polarization)
        rows.append({
            "r_mm": grp["r_mm"].mean(),
            "aoi_mean": aois.mean(),
            "d_bragg_nm": float(bragg_guess_nm(config, aois.mean())),
            "d_opt_nm": d_opt,
            "R_opt": r_opt,
        })

    res = pd.DataFrame(rows)
    coeffs = np.polyfit(res["r_mm"], res["d_opt_nm"], deg=poly_deg)
    res["d_fit_nm"] = np.polyval(coeffs, res["r_mm"])
    res["d_norm"] = res["d_fit_nm"] / res["d_fit_nm"].iloc[0] #normalisation à la valeur centrale
    return res, coeffs

def compute_afe_rms(r_mm: np.ndarray, d_nm: np.ndarray, n_bilayers: int) -> tuple[float, np.ndarray, np.ndarray]:
    """Calcule l'épaisseur totale H(r) et l'erreur de forme ajoutée non compensable (AFE, nm RMS)."""
    r = np.asarray(r_mm, dtype=float)
    h_total = n_bilayers * np.asarray(d_nm, dtype=float)

    # Ajustement de la partie compensable : c0 (piston) + c2 * r^2 (sphère/défocus)
    c2, c0 = np.polyfit(r**2, h_total, deg=1)
    h_comp = c0 + c2 * r**2

    residual_nm = h_total - h_comp
    afe_rms_nm = float(np.sqrt(np.mean(residual_nm**2)))
    return afe_rms_nm, h_total, residual_nm


if __name__ == "__main__":
    from pathlib import Path
    import matplotlib.pyplot as plt
    from io_zemax import load_aoi_csv
    from stack_model import MO_SI_13_4, B4C_LA_6_6

    csv_path = Path(__file__).resolve().parents[1] / "data" / "aoi_surface_M1.csv"
    rays_df = load_aoi_csv(csv_path, r_min_obs=8.4)  # obscuration centrale M1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for cfg, color in [(MO_SI_13_4, "tab:blue"), (B4C_LA_6_6, "tab:red")]:
        res, coeffs = optimize_radial_profile(rays_df, n_bins=20, config=cfg, poly_deg=4)
        afe_rms, _, _ = compute_afe_rms(res["r_mm"], res["d_fit_nm"], cfg.n_bilayers)
        grad_pct = (res["d_norm"].iloc[-1] - 1.0) * 100.0

        print(
            f"{cfg.name} | d: {res['d_fit_nm'].iloc[0]:.4f} -> {res['d_fit_nm'].iloc[-1]:.4f} nm "
            f"(+{grad_pct:.2f} %) | R_opt: [{res['R_opt'].min()*100:.1f}, {res['R_opt'].max()*100:.1f}] % "
            f"| AFE non comp. = {afe_rms:.3f} nm RMS"
        )

        # Graphe 1 : profil d'épaisseur normalisé d(r) / d(r_min)
        ax1.plot(res["r_mm"], res["d_opt_nm"] / res["d_fit_nm"].iloc[0], "o", color=color, ms=4, alpha=0.6)
        ax1.plot(res["r_mm"], res["d_norm"], "-", color=color, lw=2, label=f"{cfg.name} (+{grad_pct:.2f} %)")

        # Graphe 2 : réflectivité obtenue après optimisation sur chaque anneau
        ax2.plot(res["r_mm"], res["R_opt"] * 100, "o-", color=color, lw=2, ms=4, label=cfg.name)

    ax1.set_xlabel("Rayon r sur M1 (mm)")
    ax1.set_ylabel(r"Épaisseur normalisée $d(r) / d(r_{\min})$")
    ax1.set_title("Profil radial de gradient optimal (M1)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.set_xlabel("Rayon r sur M1 (mm)")
    ax2.set_ylabel("Réflectivité optimale R (%)")
    ax2.set_title("Réflectivité après optimisation (M1)")
    ax2.set_ylim(0, 85)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.show()