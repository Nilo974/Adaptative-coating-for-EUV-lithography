from dataclasses import dataclass
import numpy as np
from optiland.materials import IdealMaterial
from optiland.thin_film import ThinFilmStack
from dataclasses import dataclass, field

@dataclass
class MultilayerConfig:
    name: str
    wavelength_nm: float
    n_bilayers: int
    gamma: float           #d_abs/d
    mat_esp: IdealMaterial #espaceur (premier dioptre)
    mat_abs: IdealMaterial #absorbeur 
    substrate: IdealMaterial #substrat
    incident: IdealMaterial = field(default_factory=lambda: IdealMaterial(n=1.0, k=0.0)) #milieu incident

    @property
    def n_bar(self) -> float:
        """indice réel moyen pondéré par un bicouche"""
        n_esp = float(self.mat_esp.index[0])
        n_abs = float(self.mat_abs.index[0])
        return self.gamma * n_abs + (1.0 - self.gamma) * n_esp


def build_stack(config: MultilayerConfig, period_nm: float) -> ThinFilmStack:
    """Construit l'empilement de N bicouches avec optiland"""
    d_abs = config.gamma * period_nm
    d_esp = (1.0 - config.gamma) * period_nm

    stack = ThinFilmStack(
        incident_material = config.incident,
        substrate_material = config.substrate,
    )
    for _ in range(config.n_bilayers):
        stack.add_layer_nm(config.mat_esp, d_esp)
        stack.add_layer_nm(config.mat_abs, d_abs)
    return stack

def bragg_guess_nm(config: MultilayerConfig, aoi_deg: float | np.ndarray) -> float | np.ndarray:
    """Estimation analytique de la période optimale par loi de Bragg modifiée"""
    theta = np.radians(aoi_deg)
    return config.wavelength_nm / (2.0 * np.sqrt(config.n_bar**2 - np.sin(theta)**2))

def compute_reflectance(
        config: MultilayerConfig,
        period_nm: float,
        aoi_deg: float | np.ndarray,
        polarization: str = "unpolarized",
    ) -> float | np.ndarray:
    """Renvoie un tableau 1D de réfléctivité R(aoi_deg) à config.wavelength_nm"""
    stack = build_stack(config, period_nm)
    angles = np.atleast_1d(np.asarray(aoi_deg, dtype=float))
    #optiland renvoie une matrice de forme (N_lambda, N_aoi) -> ici (1, len(angles))
    R = stack.reflectance_nm_deg([config.wavelength_nm], angles, polarization=polarization)
    return np.asarray(R, dtype=float)[0]

# Presets matériaux (constantes optiques extraites des fichiers .imd + réf. Mo/Si)
MO_SI_13_4 = MultilayerConfig(
    name="Mo/Si @ 13.4 nm (N=40)",
    wavelength_nm=13.4,
    n_bilayers=40,
    gamma=0.40,
    mat_esp=IdealMaterial(n=0.9993, k=0.00183),      # Si
    mat_abs=IdealMaterial(n=0.9238, k=0.00643),      # Mo
    substrate=IdealMaterial(n=0.978654, k=0.010522), # a-SiO2 (IMD)
)

B4C_LA_6_6 = MultilayerConfig(
    name="B4C/La @ 6.60 nm (N=200)",
    wavelength_nm=6.60,
    n_bilayers=200,
    gamma=12.578 / 33.10,                            # 0.380 (depuis B4C_La_angle_optimized.imd)
    mat_esp=IdealMaterial(n=1.00800713, k=0.00050017), # B4C
    mat_abs=IdealMaterial(n=0.98613756, k=0.00122881), # La
    substrate=IdealMaterial(n=0.99088283, k=0.00503953), # a-SiO2
)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    angles = np.linspace(0.0, 12.0, 250)
    aoi_m1_min, aoi_m1_max = 2.59, 8.52   # plage réelle de l'export M1 (r >= 8.4 mm)
    aoi_ref = 0.5 * (aoi_m1_min + aoi_m1_max)  # 5.55° (milieu de M1)

    plt.figure(figsize=(8, 5))
    for cfg, color in [(MO_SI_13_4, "tab:blue"), (B4C_LA_6_6, "tab:red")]:
        d0 = float(bragg_guess_nm(cfg, aoi_ref))
        R = compute_reflectance(cfg, period_nm=d0, aoi_deg=angles, polarization="u")

        mask_m1 = (angles >= aoi_m1_min) & (angles <= aoi_m1_max)
        print(
            f"{cfg.name} | d0({aoi_ref:.2f}°) = {d0:.4f} nm | "
            f"R sur M1 : min={R[mask_m1].min()*100:.1f} %, max={R[mask_m1].max()*100:.1f} %"
        )
        plt.plot(angles, R * 100, label=f"{cfg.name} (d={d0:.3f} nm)", color=color, lw=2)

    plt.axvspan(aoi_m1_min, aoi_m1_max, color="gray", alpha=0.2, label="Plage AOI réelle sur M1")
    plt.xlabel("Angle d'incidence AOI (°)")
    plt.ylabel("Réflectivité R (%)")
    plt.title("Multicouche uniforme calé au milieu de M1 : EUV vs BEUV")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()