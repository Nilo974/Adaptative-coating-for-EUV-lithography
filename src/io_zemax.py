from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REQUIRED_COLUMNS = {"field", "px", "py", "x_mm", "y_mm", "r_mm", "aoi_deg"}


def load_aoi_csv(csv_path: str | Path, r_min_obs: float = 0.0) -> pd.DataFrame:
    """Charge un export CSV d'angles d'incidence et filtre optionnellement l'obscuration centrale."""
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

    if r_min_obs > 0:
        df = df[df["r_mm"] >= r_min_obs].reset_index(drop=True)

    return df


def aggregate_radial(df: pd.DataFrame, n_bins: int = 20) -> pd.DataFrame:
    """Regroupe les rayons par anneaux radiaux et calcule theta(r) moyen, min et max."""
    r_min, r_max = df["r_mm"].min(), df["r_mm"].max()
    bins = np.linspace(r_min, r_max, n_bins + 1)

    tmp = df.copy()
    tmp["r_bin"] = pd.cut(tmp["r_mm"], bins=bins, include_lowest=True)

    profil = (
        tmp.groupby("r_bin", observed=True)
        .agg(
            r_mm=("r_mm", "mean"),
            aoi_mean=("aoi_deg", "mean"),
            aoi_min=("aoi_deg", "min"),
            aoi_max=("aoi_deg", "max"),
            aoi_std=("aoi_deg", "std"),
            n_rays=("aoi_deg", "count"),
        )
        .reset_index(drop=True)
    )
    profil["aoi_span"] = profil["aoi_max"] - profil["aoi_min"]
    return profil


def plot_theta_r(df: pd.DataFrame, profil: pd.DataFrame) -> None:
    """Trace theta(r) (tous les rayons + moyenne + enveloppe min/max) et la carte 2D pupille."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # --- Graphe 1 : profil radial theta(r) ---
    ax1.scatter(
        df["r_mm"], df["aoi_deg"],
        s=8, alpha=0.25, color="steelblue", label="Rayons individuels (5 champs)"
    )
    ax1.fill_between(
        profil["r_mm"], profil["aoi_min"], profil["aoi_max"],
        color="tab:orange", alpha=0.25, label="Enveloppe [min, max]"
    )
    ax1.plot(
        profil["r_mm"], profil["aoi_mean"],
        "o-", color="tab:red", linewidth=2, markersize=4, label=r"Moyenne $\bar{\theta}(r)$"
    )
    ax1.set_xlabel("Rayon sur le miroir r (mm)")
    ax1.set_ylabel("Angle d'incidence AOI (°)")
    ax1.set_title(r"Distribution radiale $\theta(r)$ sur M1")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # --- Graphe 2 : carte 2D (x, y) sur la pupille du miroir ---
    sc = ax2.scatter(df["x_mm"], df["y_mm"], c=df["aoi_deg"], s=14, cmap="viridis")
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (mm)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Carte 2D d'angle d'incidence sur M1")
    ax2.grid(True, alpha=0.3)
    fig.colorbar(sc, ax=ax2, label="AOI (°)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "aoi_surface_M1.csv"

    df = load_aoi_csv(CSV_PATH)
    profil = aggregate_radial(df, n_bins=20)

    print(f"Rayons chargés : {len(df)} | Champs : {sorted(df['field'].unique())}")
    print(f"Rayon r : [{df['r_mm'].min():.2f}, {df['r_mm'].max():.2f}] mm")
    print(f"AOI     : [{df['aoi_deg'].min():.2f}, {df['aoi_deg'].max():.2f}] deg")
    print(f"Dispersion max Δθ(r) dans un anneau : {profil['aoi_span'].max():.2f} deg\n")
    print(profil[["r_mm", "aoi_mean", "aoi_span", "n_rays"]].head(8).to_string(index=False))

    plot_theta_r(df, profil)