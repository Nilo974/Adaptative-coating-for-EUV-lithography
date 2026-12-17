from pathlib import Path
import sys
import matplotlib
import pandas as pd

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from io_zemax import load_aoi_csv
from stack_model import MO_SI_13_4, B4C_LA_6_6
from optimizer import optimize_radial_profile
from analysis import evaluate_uniform_vs_graded, plot_comparison


def main() -> None:
    data_dir = ROOT / "data"
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    presets = [
        (MO_SI_13_4, "Mo_Si_13.4nm"),
        (B4C_LA_6_6, "B4C_La_6.6nm"),
    ]
    mirrors = [
        ("M1", "aoi_surface_M1.csv", 8.4),
        ("M2", "aoi_surface_M2.csv", 11.4),
    ]

    summary_rows = []
    for cfg, tag in presets:
        t_unif_sys = 1.0
        t_grad_sys = 1.0
        for mirror_name, csv_name, r_obs in mirrors:
            rays_df = load_aoi_csv(data_dir / csv_name, r_min_obs=r_obs)
            res_df, coeffs = optimize_radial_profile(
                rays_df, n_bins=20, config=cfg, poly_deg=4, polarization="u"
            )
            R_unif, R_grad, metrics = evaluate_uniform_vs_graded(
                rays_df, res_df, coeffs, cfg, polarization="u"
            )

            res_df.to_csv(out_dir / f"profil_{mirror_name}_{tag}.csv", index=False)
            plot_comparison(
                rays_df,
                R_unif,
                R_grad,
                metrics,
                mirror_name,
                cfg,
                save_path=out_dir / f"comparaison_{mirror_name}_{tag}.png",
            )

            t_unif_sys *= metrics["R_unif_mean"]
            t_grad_sys *= metrics["R_grad_mean"]

            summary_rows.append(
                {
                    "preset": tag,
                    "mirror": mirror_name,
                    "R_unif_mean_pct": metrics["R_unif_mean"] * 100,
                    "R_unif_min_pct": metrics["R_unif_min"] * 100,
                    "R_unif_max_pct": metrics["R_unif_max"] * 100,
                    "apod_unif_pct": metrics["apod_unif"] * 100,
                    "R_grad_mean_pct": metrics["R_grad_mean"] * 100,
                    "R_grad_min_pct": metrics["R_grad_min"] * 100,
                    "R_grad_max_pct": metrics["R_grad_max"] * 100,
                    "apod_grad_pct": metrics["apod_grad"] * 100,
                    "grad_pct": metrics["grad_pct"],
                    "afe_rms_nm": metrics["afe_rms_nm"],
                }
            )

        print(
            f"[{tag}] Transmission 2 miroirs (M1*M2) : "
            f"Uniforme = {t_unif_sys*100:.2f} % -> Gradué = {t_grad_sys*100:.2f} %"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "resume_global.csv", index=False)
    print("\n=== Résumé global ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
