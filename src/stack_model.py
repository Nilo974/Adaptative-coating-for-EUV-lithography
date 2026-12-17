from dataclasses import dataclass
import numpy as np
from optiland.materials import IdealMaterial
from optiland.thin_film import ThinFilmStack

@dataclass
class Multilayerconfig:
    name: str
    wavelength_nm: float
    n_bilayers: int
    gamma: float           #d_abs/d
    mat_esp: IdealMaterial #espaceur (premier dioptre)
    mat_abs: IdealMaterial #absorbeur 
    substrate: IdealMaterial #substrat
    incident: IdealMaterial = IdealMaterial(n=1.0, k=0.0) #milieu incident (vide)

    @property
    def n_bar(self) -> float:
        """indice réel moyen pondéré par un bicouche"""
        n_esp = float(self.mat_esp.index[0])
        n_abs = float(self.mat_abs.index[0])
        return self.gamma * n_abs + (1.0 - self.gamma) * n_esp


def build_stack(config: Multilayerconfig, period_nm: float) -> ThinFilmStack:
    """Construit l'empilement de N bicouches avec optiland"""
    d_abs = config.gamma * period_nm
    d_esp = (1.0 - config.gamma) * period_nm

    stack = ThinFilmStack(
        incident_material = config.incident,
        substrate_material = config.substrate,
    )
    for _ in range(config.n_bilayers):
        stack.add_layer(config.mat_esp, d_esp)
        stack.add_layer(config.mat_abs, d_abs)
    return stack

def bragg_guess_nm(config: Multilayerconfig, aoi_deg: float | np.ndarray) -> float | np.ndarray:
    """Estimation analytique de la période optimale par loi de Bragg modifiée"""
    theta = np.radians(aoi_deg)
    return config.wavelength_nm / (2.0 * np.sqrt(config.n_bar**2 - np.sin(theta)**2))

def compute_reflectance(
        config: Multilayerconfig,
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

