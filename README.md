# Adaptative-coating-for-EUV-lithography

**Design and optimization of radially graded Bragg multilayer coatings for EUV (13.4 nm) and Beyond-EUV (6.6 nm) lithography projection optics from Zemax ray-tracing exports.**

Developed as part of the **IOGS 2A MOSAIC** project, this repository maps the incidence-angle footprint on curved projection mirrors (such as the 2-mirror Micro-Exposure Tool, MET) to an optimal radial thickness profile $d(r)$, reducing pupil apodization and quantifying coating-induced phase/figure errors.

---

## 1. Overview

In extreme ultraviolet (EUV, $\lambda = 13.4\text{ nm}$) and Beyond-EUV (BEUV, $\lambda = 6.6\text{ nm}$) reflective projection optics, rays strike curved mirrors at varying angles of incidence (AOI) across the clear aperture. While classical $\text{Mo/Si}$ multilayers ($N \approx 40$ bilayers) have a relatively broad angular Bragg bandwidth, BEUV $\text{B}_4\text{C/La}$ stacks require $N \approx 200$ bilayers because of lower per-interface optical contrast, shrinking the angular acceptance window by roughly a factor of four.

Under a uniform-thickness coating, large AOI variations across a fast mirror such as **MET M1** cause severe reflectivity drop-off at the pupil edges (apodization). Grading the multilayer period $d(r)$ radially keeps every annulus locked onto the local Bragg resonance.

---

## 2. Physics & Methodology

The solver combines exact **Abelès transfer-matrix method (TMM)** reflectivity calculations (`optiland.thin_film`) with radial optimization:

1. **Modified Bragg Initial Guess (`src/stack_model.py`)**  
   Computes a refraction-corrected initial period $d_0(\theta)$ from the bilayer optical constants ($n, k$) and thickness ratio $\Gamma = d_{\text{abs}} / d$ to bracket the bounded optimizer.
2. **Local Period Optimization & Smooth Profile Fit (`src/optimizer.py`)**  
   - Bins Zemax rays into radial annuli (`n_bins = 20`) after applying the central obscuration filter (`r_min_obs`).
   - Optimizes the local period $d^*(r_k)$ in each annulus for unpolarized reflectivity via `scipy.optimize.minimize_scalar(..., method="bounded", options={"xatol": 1e-4})` (in nm).
   - Fits a smooth degree-4 radial polynomial $d_{\text{fit}}(r)$ for manufacturability.
3. **Global Uniform vs. Graded Evaluation (`src/analysis.py`)**  
   - Finds the **globally optimal uniform period** $d_{\text{unif}}$ over the full 2D `(field, px, py)` ray grid using 51 AOI quantiles, a 25-point pre-scan, and bounded scalar refinement.
   - Evaluates both $R_{\text{unif}}(r, \theta)$ and $R_{\text{grad}}(r, \theta)$ via a fast 35 × 50 `RegularGridInterpolator` lookup table across all rays.
4. **Metrics: Apodization & Non-Compensable AFE**  
   - **Pupil Apodization**:  
     $$\text{Apodization} = \frac{R_{\max} - R_{\min}}{R_{\max} + R_{\min}}$$
   - **Non-Compensable Added Figure Error (AFE)**: Fits and removes piston + focus ($c_0 + c_2 r^2$) from the graded thickness profile $d_{\text{fit}}(r)$ (which can be compensated by mirror rigid-body alignment) and reports the remaining RMS thickness residual in nanometers.

---

## 3. Repository Structure

```text
Adaptative-coating-for-EUV-lithography/
├── main.py                         # Full pipeline runner (M1 & M2, Mo/Si & B4C/La)
├── data/
│   ├── aoi_surface_M1.csv          # Zemax ray-tracing AOI export for MET M1
│   ├── aoi_surface_M2.csv          # Zemax ray-tracing AOI export for MET M2
│   └── benchmark_aoi_MET_M1.csv    # Synthetic MET M1 benchmark dataset
├── src/
│   ├── io_zemax.py                 # CSV loading, central obscuration filtering, radial binning
│   ├── stack_model.py              # MultilayerConfig, TMM stack builder, EUV/BEUV presets
│   ├── optimizer.py                # Radial d(r) optimizer, polynomial fit, AFE RMS
│   └── analysis.py                 # Global uniform baseline, 2D interpolator, plots
└── outputs/
    ├── resume_global.csv           # Summary table across mirrors and presets
    ├── profil_<mirror>_<tag>.csv   # Radial d(r) profiles and per-annulus metrics
    └── comparaison_<mirror>_<tag>.png
```

---

## 4. Installation & Usage

### Prerequisites
- Python **3.12+**
- Dependencies:
  ```bash
  pip install numpy scipy pandas matplotlib optiland
  ```

### Running the Pipeline
```bash
python main.py
```
This runs both presets (`MO_SI_13_4` at $13.4\text{ nm}$ with $N=40, \Gamma=0.40$, and `B4C_LA_6_6` at $6.60\text{ nm}$ with $N=200, \Gamma=12.578/33.10 \approx 0.380$) on **M1** (`r_min_obs = 8.4 mm`) and **M2** (`r_min_obs = 11.4 mm`), writing figures and CSV reports to `outputs/`.

### Zemax Input Format
Input files in `data/` are UTF-8 comma-separated CSVs with the following header:
```csv
field,px,py,x_mm,y_mm,r_mm,aoi_deg
```
> **Zemax ZPL Export Tip:** When extracting incidence angles in OpticStudio via `OPEV(OCOD("RAID"), ...)` on systems using a **French Windows locale**, emit `;` as the field delimiter (or convert `,` decimals and `;` separators to standard UTF-8 CSV) before running `load_aoi_csv`.

---

## 5. Verified Results (MET M1 & M2, Ideal Smooth TMM $\sigma = 0$)

Results below are reproduced directly from [`outputs/resume_global.csv`](outputs/resume_global.csv) generated by `python main.py`:

| Preset | Mirror | $R_{\text{unif}}$ mean [min, max] | Apod. (unif.) | $R_{\text{grad}}$ mean [min, max] | Apod. (grad.) | Radial Gradient $\Delta d/d_0$ | Non-comp. AFE (RMS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mo/Si @ 13.4 nm** ($N=40$) | **M1** | 72.47% [71.56%, 72.74%] | 0.82% | 72.73% [72.42%, 73.02%] | 0.41% | **+1.09%** | 0.010 nm |
| **Mo/Si @ 13.4 nm** ($N=40$) | **M2** | 73.06% [73.04%, 73.07%] | 0.023% | 73.06% [73.04%, 73.07%] | 0.023% | +0.06% | 0.001 nm |
| **B4C/La @ 6.60 nm** ($N=200$) | **M1** | 76.21% [67.82%, 79.06%] | **7.66%** | 79.10% [78.88%, 79.30%] | **0.26%** | **+1.00%** | 0.021 nm |
| **B4C/La @ 6.60 nm** ($N=200$) | **M2** | 79.33% [79.30%, 79.33%] | 0.022% | 79.33% [79.32%, 79.34%] | 0.015% | +0.06% | 0.002 nm |

### Combined Two-Mirror Transmission ($T = R_{\text{M1,mean}} \times R_{\text{M2,mean}}$)
- **Mo/Si @ 13.4 nm**: `52.94%` (uniform) $\rightarrow$ **`53.14%`** (graded)
- **B4C/La @ 6.60 nm**: `60.45%` (uniform) $\rightarrow$ **`62.75%`** (graded)

On **MET M1** at $\lambda = 6.60\text{ nm}$, radial grading cuts pupil apodization from **7.66%** (exceeding the typical 6% projection-optics specification, with edge reflectivity dropping to 67.82%) down to **0.26%** (~29× reduction) while lifting minimum edge reflectivity to **78.88%**. Meanwhile, the **Mo/Si** M1 gradient (+1.09%, 0.010 nm RMS AFE) matches the expected MET M1 magnitude reported by Soufli et al. (2007).

![M1 B4C/La comparison](outputs/comparaison_M1_B4C_La_6.6nm.png)
*Comparison generated by `python main.py` for MET M1 (`B4C/La @ 6.60 nm`): uniform vs. radially graded coating profile and resulting pupil reflectivity uniformity.*

---

## 6. Current Assumptions & Roadmap

### Current Modeling Assumptions
- **Ideal smooth interfaces ($\sigma = 0$)**: `optiland.thin_film` TMM currently models abrupt interfaces without Debye-Waller / Névot-Croce roughness or interdiffusion. Consequently, absolute peak reflectivities (~73% for Mo/Si, ~79% for B4C/La) are higher than experimental/IMD rough-interface values (~67.5% for Mo/Si, ~55% for B/La), whereas the normalized thickness gradient $d(r)/d_0$ remains physically representative.
- **No capping layer**: Protective capping layers (e.g., $\text{Ru}$) are not yet included in `MultilayerConfig`.
- **Radially symmetric profiles**: Optimization is performed over radial annuli $r = \sqrt{x^2 + y^2}$, suited to rotationally symmetric or axisymmetric mirrors.

### Planned Extensions
- Interface roughness / interdiffusion attenuation (Parratt / Debye-Waller factor).
- Reflection phase $\phi(r)$ extraction and Zernike wavefront error decomposition.
- 2D freeform thickness mapping $d(x, y)$ for off-axis 4-mirror and High-NA anamorphic architectures.
- Additional BEUV / water-window presets (`B/La @ 6.65 nm`, `Cr/Sc @ 3.11 nm`) and direct Zemax `COATING.DAT` export.

---

## 7. References

1. R. Soufli *et al.*, "Multilayer coatings for the 0.3-NA EUV micro-exposure tool," *Appl. Opt.* **46**, 3736–3746 (2007).
2. H. Glatzel *et al.*, "Projection optics for EUV lithography," *Proc. SPIE* **8679** (2013).
3. R. M. Hudyma, "High numerical aperture ring field projection system for extreme ultraviolet lithography," LLNL Report (1999).
4. K. Finger *et al.*, *Proc. SPIE* **14106** (2026).
5. [Optiland](https://github.com/HarrisonKramer/optiland) — Python optical simulation library (`optiland.thin_film`).
