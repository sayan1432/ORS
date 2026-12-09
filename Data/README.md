# Water Quality Dataset (`water_potability.csv`)

- **Source**: Kaggle — *Water Potability* dataset (`water_potability.csv`, ~3,276 rows)
- **Task**: Binary classification of water potability (`0` = Not potable, `1` = Potable)
- **Known Characteristics**:
  - Class imbalance: ~61% non-potable (`0`) and ~39% potable (`1`)
  - Missing values present in `ph`, `Sulfate`, and `Trihalomethanes`
  - Weak univariate correlations between individual chemical measurements and `Potability`

## Columns

| Column | Type | Units / Scale | Valid Range | Description |
|--------|------|---------------|-------------|-------------|
| `ph` | Numeric (`float64`) | pH scale (0–14) | `0.0 – 14.0` | Acidity/alkalinity of water (WHO recommends ~6.5–8.5) |
| `Hardness` | Numeric (`float64`) | mg/L (as CaCO3) | `>= 0.0` | Capacity of water to precipitate soap due to calcium/magnesium salts |
| `Solids` | Numeric (`float64`) | ppm (mg/L TDS) | `>= 0.0` | Total dissolved solids (minerals and salts) |
| `Chloramines` | Numeric (`float64`) | ppm (mg/L) | `>= 0.0` | Concentration of chloramines disinfectant |
| `Sulfate` | Numeric (`float64`) | mg/L | `>= 0.0` | Dissolved sulfate concentration |
| `Conductivity` | Numeric (`float64`) | uS/cm | `>= 0.0` | Electrical conductivity of water |
| `Organic_carbon` | Numeric (`float64`) | ppm (mg/L) | `>= 0.0` | Total organic carbon (TOC) concentration |
| `Trihalomethanes` | Numeric (`float64`) | ug/L | `>= 0.0` | Disinfection byproduct concentration |
| `Turbidity` | Numeric (`float64`) | NTU | `>= 0.0` | Light-scattering measure of suspended solids |
| `Potability` | Binary (`int`) | `0` or `1` | `{0, 1}` | Target label: `1` = potable, `0` = not potable |

> **Disclaimer**: This dataset and any models built from it are strictly for educational screening and exploratory analysis—NOT a substitute for official laboratory water testing or regulatory standards (WHO, EPA, BIS).
