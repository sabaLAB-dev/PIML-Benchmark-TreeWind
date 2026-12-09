# PIML-Benchmark-TreeWind
 An educational benchmark comparing traditional ML with Physics-Informed Machine Learning (PIML) for predicting tree wind-stability failure. Includes a synthetic digital-twin dataset (2,000 trees, 55 features), governing mechanical equations, dimensionless feature engineering, and reproducible ML vs. PIML baseline models for hands-on learning.
-----
content = """# Tree–Wind Eco-Mechanical Digital-Twin Benchmark (PIML)

A physics-anchored digital-twin benchmark dataset and methodology for comparing conventional Machine Learning (ML) with Physics-Informed Machine Learning (PIML) on single-tree wind-stability prediction.

> **Note on provenance:** This repository accompanies an in-progress manuscript. Formal title, authors, affiliations, and a public DOI/citation are not yet finalized and will be added once available.

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Digital-Twin Architecture](#digital-twin-architecture)
- [Dataset Description](#dataset-description)
- [Governing Formulation (Summary)](#governing-formulation-summary)
- [Feature Engineering & Dimensionless Analysis](#feature-engineering--dimensionless-analysis)
- [Reproducibility](#reproducibility)
- [Known Limitations](#known-limitations)
- [How to Use This Repository](#how-to-use-this-repository)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

---

## Overview

Static winching tests and long-term field monitoring of tree wind stability are costly, slow, and physically limited in coverage. Many mechanically relevant quantities (root-plate resistance, internal stem stress, critical overturning wind speed) are **latent** — they cannot be measured directly at scale.

This project builds a **controlled computational digital twin** of a single, isolated tree (stem–crown–root system, no inter-tree sheltering or interaction) to generate a benchmark dataset that:

1. Couples allometric growth, aerodynamic loading, and root–soil anchorage mechanics into one consistent simulation pipeline.
2. Produces both the **observable** predictors (height, diameter, wind speed, soil properties, etc.) and the **latent** mechanical targets (wind moment, resisting moment, safety factor, critical wind speed, damage mode).
3. Enables benchmarking **Pure ML** models (purely data-driven) against **PIML** models (physics-informed, dimensionless / governing-equation constrained) on the same ground truth.

The dataset spans **2,000 individual trees**, **8 species**, **3 root-system architectures** (`deep`, `plate`, `intermediate`), and **5 soil types**, giving broad coverage of the morpho-pedological (tree-form x soil) design space while each sample remains a physically isolated single-tree system.

---

## Repository Structure

```
.
├── README.md                     # This file
├── data/
│   └── tree_wind_dataset.csv     # Raw generated dataset (2,000 rows x 55 cols)
├── docs/
│   └── Article_1_1.docx          # Manuscript excerpt (Sections 2-3: methodology)
├── src/
│   └── make_dataset_v1_backup.py # Dataset generation script (ground-truth equations)
├── outputs/                      # (to be populated)
│   ├── ml_ready_features.csv     # Leakage-purged, standardized ML features
│   └── piml_ready_dataset.csv    # Physical SI channel + normalized PIML inputs
└── notebooks/                    # (to be populated) EDA / modeling notebooks
```

> Paths above reflect the intended organization. Adjust to match the actual file layout when files are added to the repository.

---

## Digital-Twin Architecture

Four coupled components define the simulation (Section 2.1 of the manuscript):

1. **Tree/root allometries** — map age, material properties, and biomass allocation parameters to stem, crown, and root-plate geometry.
2. **Crown geometry + wind conditions** — determine the aerodynamic overturning moment acting on the tree.
3. **Root–soil resistance** — combines tree/root-plate weight, soil shear strength, and root reinforcement, scaled by a biological health factor.
4. **Failure comparison** — wind demand vs. anchorage resistance vs. stem bending capacity, producing safety indicators, critical wind speeds, and a discrete damage-mode label.

---

## Dataset Description

### Files

| File | Rows | Columns | Description |
|---|---|---|---|
| `tree_wind_dataset.csv` | 2,000 | 55 | Raw simulated digital-twin dataset, one row per independent tree |

### Schema (55 columns)

```text
tree_id, species, species_group, soil_type, data_source, age_yr,
H_m, D_m, crown_area_m2, crown_centre_h_m, slenderness_HD,
wood_density, E_wood_GPa, sigma_bend_MPa, root_depth_z_m,
root_radius_R_m, alpha_z_over_R, root_plate_diam_m, root_volume_m3,
root_area_ratio, cohesion_kPa, friction_deg, soil_density,
soil_stiffness_MPa, U_mean_ms, turbulence_Iu, gust_factor, U_gust_ms,
Cd, stem_mass_kg, tree_mass_kg, plate_soil_mass_kg, total_mass_kg,
M_wind_kNm, M_weight_kNm, M_shear_kNm, M_root_reinf_kNm,
M_res_rigid_kNm, health_factor, M_res_kNm, safety_factor,
U_crit_ms, stem_stress_MPa, utilization, damage_mode,
dH_dt_m_per_yr, dD_dt_m_per_yr, dAc_dt_m2_per_yr, dR_dt_m_per_yr,
dz_dt_m_per_yr, dphi_dt_per_yr, noise_level, Hmax_m, tau_H_yr, k_alloc
```

**Column groups:**

| Group | Examples | Role |
|---|---|---|
| Identifiers / metadata | `tree_id`, `species`, `species_group`, `soil_type`, `data_source`, `noise_level` | Audit / stratification |
| Observable predictors | `age_yr`, `H_m`, `D_m`, `crown_area_m2`, `U_mean_ms`, `cohesion_kPa`, ... | Inputs available to ML/PIML models |
| Mechanical/physics targets | `M_wind_kNm`, `M_res_kNm`, `safety_factor`, `U_crit_ms`, `stem_stress_MPa` | Latent quantities, primary targets |
| Growth-rate diagnostics | `dH_dt_m_per_yr`, `dD_dt_m_per_yr`, `dphi_dt_per_yr`, ... | Physics-residual / dynamic-growth checks |
| Outcome label | `damage_mode` | Classification target: `safe` / `stem break` / `overturn` |

### Damage Classes

| Class | Count | Share |
|---|---|---|
| `safe` | 1,353 | 67.7% |
| `stem break` | 428 | 21.4% |
| `overturn` | 219 | 11.0% |

### Data Provenance

| `data_source` | Count | Meaning |
|---|---|---|
| `synthetic` | 1,500 | Fully simulated, no field-noise profile applied |
| `field-like` | 500 | Simulated with a field-measurement-like noise profile |

> **Important:** `field-like` denotes a *simulated provenance style*, **not** real-world field measurements. No empirical/field data is included in this benchmark.

---

## Governing Formulation (Summary)

Full derivations are in `src/make_dataset_v1_backup.py` (ground truth) and `docs/Article_1_1.docx`, Section 2.2. Summary of the computational pipeline:

1. **Allometric growth** — height, diameter, crown area/height, root radius and depth generated as functions of tree age via saturating/power-law relations.
2. **Wind demand** — gust factor applied to mean wind speed; aerodynamic overturning moment computed from crown area, gust speed, and crown-centre height.
3. **Soil shear strength** — Mohr–Coulomb relation using cohesion, friction angle, and overburden (soil weight) stress.
4. **Resisting moment** — sum of tree/root-plate weight moment, soil shear moment, and root-reinforcement moment; scaled by an age-dependent biological health factor.
5. **Critical wind speeds** — closed-form critical gust-equivalent speeds for overturning and for stem bending failure.
6. **Safety factor & damage mode** — governing failure mode determined by whichever critical threshold is exceeded first; `safety_factor` and `utilization` quantify margin/exceedance.
7. **Observational noise** — multiplicative Gaussian noise applied to selected output columns **after** all mechanical targets and labels are computed, so that noisy columns do not leak into label generation.

---

## Feature Engineering & Dimensionless Analysis

Described in Section 3 of the manuscript:

- **Data integrity auditing**: checks for missing/infinite values, duplicate IDs, type consistency, admissible physical ranges, and positivity constraints.
- **Leakage-free partitioning**: target-derived diagnostic columns are excluded from Pure-ML input features.
- **Buckingham-Pi dimensionless groups** (Table 2), including:
  - stem slenderness
  - lateral root spread / root depth ratio
  - anchorage depth / tree height ratio
  - normalized crown sail area
  - wind pressure / soil resistance ratio
  - dimensionless stem strength
  - normalized soil anchorage
  - solid/fluid density ratio
- **Dual-track dataset preparation**:
  - `ml_ready_features.csv` — leakage-purged, standardized features for Pure ML models.
  - `piml_ready_dataset.csv` — physical SI-unit channel plus normalized dimensionless inputs for PIML models.
- **Train/test split**: 80/20, stratified jointly on `damage_mode` and `data_source`.
- **Feature selection**: Variance Inflation Factor (VIF), pairwise correlation screening, and mutual-information ranking.
- Scalers (e.g., `StandardScaler`) are fit **only** on the training split to avoid leakage.

---

## Reproducibility

- All target quantities are generated **before** observational noise is applied; noisy columns are separate observation variables and must **not** be substituted back into the governing equations when reproducing labels.
- The authoritative source of truth for every formula is `src/make_dataset_v1_backup.py` (dataset generation script).
- Random seeds / generation parameters used by the script should be recorded here once finalized.

---

## Known Limitations

- This is a **synthetic digital-twin benchmark**, not a replacement for field data; it is explicitly scoped as a controlled computational testbed (Section 2.4 of the manuscript).
- The manuscript excerpt currently available does not include the complete symbol-by-symbol variable table (Table 1) in extractable text form; refer to the CSV header and the generation script for the authoritative variable list.
- No inter-tree interaction (sheltering, group effects) is modeled — each sample is an isolated single-tree system.
- Title, authors, abstract, and formal citation metadata are pending and will be added once the manuscript is finalized.

---

## How to Use This Repository

```bash
# Clone
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# (Python environment, example)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # add once dependencies are finalized

# Inspect the raw dataset
python -c "import pandas as pd; df = pd.read_csv('data/tree_wind_dataset.csv'); print(df.shape); print(df.head())"
```

Suggested next steps for the repository:

1. Add `requirements.txt` / `environment.yml`.
2. Add `src/make_dataset_v1_backup.py` with a header comment documenting random seed and version.
3. Generate and commit `outputs/ml_ready_features.csv` and `outputs/piml_ready_dataset.csv`.
4. Add example notebooks for EDA, Pure-ML baseline, and PIML baseline.
5. Replace the placeholder repository URL referenced in the manuscript (Section 3) with this repository's real URL once published.

---

## Citation

```
@unpublished{tree_wind_piml_benchmark,
  title   = {Tree-Wind Eco-Mechanical Digital-Twin Benchmark: Comparing Pure ML and Physics-Informed ML for Single-Tree Wind Stability},
  author  = {TBD},
  year    = {2025},
  note    = {Manuscript in preparation},
}
```

> Update this block once the manuscript title, authors, and publication venue are finalized.

---

## License

License not yet specified. Add a `LICENSE` file (e.g., MIT, Apache-2.0, or CC-BY-4.0 for the dataset) before making the repository public, to clarify reuse terms for both code and data.

---

## Contact

Maintainer: *TBD*

Issues and questions: please open a GitHub Issue in this repository.
"""

file_path = "/mnt/data/README.md"
with open(file_path, "w", encoding="utf-8") as f:
    f.write(content.strip() + "
")

import os
size = os.path.getsize(file_path)
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()
line_count = len(lines)

print(f"Path: {file_path}")
print(f"Size: {size} bytes")
print(f"Line count: {line_count}")
print(f"First line: {lines[0]!r}")
print(f"Last line: {lines[-1]!r}")
