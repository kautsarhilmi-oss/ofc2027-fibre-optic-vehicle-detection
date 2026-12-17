# OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection

End-to-end **causal multi-sensor machine learning pipeline** for detecting individual road-vehicle passage events using co-located optical fibre measurements (DAS, PM1000 polarimeter, and Coherent receiver).

- **Competition:** [OFC 2027 ML Challenge – Fibre-Optic Vehicle Detection](https://www.kaggle.com/competitions/ofc-2027-ml-challenge-fibre-optic-vehicle-detection)
- **Public Leaderboard Score (`v4_best`):** **`0.14792`** (Task-Weighted Average Precision)
- **Author:** Kautsar Hilmi (`kautsarhilmi-oss`)

---

## 1. Problem Overview & Causal Constraints

The task predicts a binary event probability at each one-second query grid across 1,110 test queries (673 public, 437 private) using **three separate sensing modalities**:

| Task | Output Column | Permitted Sensor Input |
| :--- | :--- | :--- |
| 1. DAS Recognition | `p_das` | Day 1 DAS only (16-bit grayscale PNG, pixel `0` = invalid) |
| 2. Single-Instrument SOP | `p_pm1000` | PM1000 polarimeter only (Stokes `S1–S3`, `DOP`, optical power) |
| 2. Single-Instrument SOP | `p_coherent` | Coherent receiver only (relative Stokes probes `p0`, `p1`) |
| 3. Polarisation Fusion | `p_fusion` | PM1000 + Coherent receiver combined |

**Strict Causal Constraint:** For every prediction at `query_time_us`, features are strictly extracted from historical observations within **`[query_time_us - 120s, query_time_us]`** from the same split and recording day (no look-ahead leakage). For the coherent receiver, `capture_end_upper_unix_us <= query_time_us` is enforced.

---

## 2. Evaluation Metric

The leaderboard uses **Task-Weighted Average Precision (AP)**:

$$\text{Score} = \frac{AP_{\text{DAS}} + \frac{AP_{\text{PM1000}} + AP_{\text{coherent}}}{2} + AP_{\text{fusion}}}{3}$$

---

## 3. Methodology & Validation Strategy

1. **Multi-Window Causal Feature Engineering (`10s`, `30s`, `60s`, `120s`):**
   - **DAS:** Masked 16-bit PNG column statistics (`mean`, `std`, `max`, `p95`, valid fraction) plus short-to-long energy contrast ratios (`10s/120s`, `30s/120s`).
   - **PM1000:** Filtered `valid_sample == 1`, computed Stokes velocity norm ($\Vert{}\Delta S\Vert{}$), `DOP` & optical power volatility across multi-scale windows.
   - **Coherent Receiver:** Aggregated probe dispersion/spread and Stokes vector variability strictly using completed captures.
2. **Leakage-Free Validation (Block-CV):**
   - Upgraded from random `StratifiedKFold` to **`StratifiedGroupKFold` grouped by 60-second time blocks** to mirror the chronological separation between train and test splits.
3. **Model Selection & Blending:**
   - Evaluated heavily regularized `LogisticRegression` (`C=0.1`) vs shallow `LightGBM` (`max_depth=3`, `min_child_samples=15`) under the exact same Block-CV folds.

---

## 4. Experiment Results (OOF Average Precision)

| Model / Experiment | Validation | `p_das` | `p_pm1000` | `p_coherent` | `p_fusion` | Est. Local Score | Public LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline v2 (`LogReg`, 120s) | Random StratifiedKFold | `0.0784` | `0.0445` | `0.1048` | `0.1139` | `0.0890` | — |
| v3 (`LightGBM`, Multi-Window) | **Block-CV (60s)** | `0.0869` | **`0.0564`** | **`0.0517`** | **`0.0479`** | `0.0630` | — |
| v4 (`LogReg C=0.1`, Multi-Window) | **Block-CV (60s)** | **`0.1089`** | `0.0376` | `0.0446` | `0.0428` | — | — |
| **`v4_best` (LR DAS + Blend SOP)** | **Block-CV (60s)** | **`0.1089`** | blend | blend | blend | — | **`0.14792`** |

### Key Takeaways
- Switching from random CV to **Block-CV** eliminated temporal leakage and exposed overfitting in tree models when trained on only 42 positive events (5% class imbalance).
- On multi-window DAS contrast features, strongly regularized **Logistic Regression (`0.1089`)** outperformed LightGBM (`0.0869`), while shallow **LightGBM** slightly outperformed linear models on noisy polarisation sensors.

---

## 5. Repository Structure

```text
ofc2027-fibre-optic-vehicle-detection/
├── notebooks/
│   └── 01_ofc2027_causal_pipeline.ipynb
├── submissions/
│   └── submission_v4_best.csv
└── README.md
