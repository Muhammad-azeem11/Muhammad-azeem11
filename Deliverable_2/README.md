# CS446 Machine Learning — Deliverable 2 Final Submission

**Project Title:** Robust Network Intrusion Detection Under Extreme Class Imbalance and Evolving Cyberattack Patterns  
**Course:** CS446 — Machine Learning  
**Group Members:**
- **Muhammad Azeem Zahid** (`F2023266465`) — Preprocessing, feature pruning, baseline tuning, duplicate-flow ablation
- **Muhammad Rafey** (`F20232661008`) — Pillar 1 imbalance mitigation (cost-sensitive & hybrid resampling), LinearSVM/Calibrated SVM, Pillar 3 two-stage cascade
- **Muhammad Zain** (`F2023266476`) — Pillar 2 chronological concept drift & sliding-window retraining, Pillar 4 threshold calibration, statistical significance, error analysis & documentation

**Base Research Paper (Peer-Reviewed, 2023):**  
M. Bacevičius and A. Paulauskaitė-Tarasevičienė, *"Machine Learning Algorithms for Raw and Unbalanced Intrusion Detection Data in a Multi-Class Classification Problem,"* Applied Sciences, vol. 13, no. 12, art. 7328, Jun. 2023. DOI: `https://doi.org/10.3390/app13127328`

**Dataset:** CIC-IDS2017 (Official 8-file `MachineLearningCVE` release: `2,830,743` raw -> `2,827,876` cleaned flows, `78 -> 69` clean features, `15` traffic classes, Monday–Friday)  
**GitHub Repository:** `https://github.com/Muhammad-azeem11/Muhammad-azeem11`  
**Submission Date:** 20 December 2026

---

## 1. Recommended Reading Order for the Teacher

1. **Start here (`README.md`)** for a complete map of the 4 official Deliverable 2 submission categories and headline findings.
2. **Design Rationale (`4_Design_Decision_Log/Design_Decision_Log.docx`)** — Reviews all 14 team decisions (`DD-01` through `DD-14`), covering baseline selection, extension selection, preprocessing, equal-effort tuning, CV/significance design, and trade-offs.
3. **Experimental Results & Statistical Significance (`2_Results_Tables_and_Figures/Results_Tables_and_Statistical_Significance.docx`)** — Inspects all 10 verified result tables (Deliverable 1 continuity, Equal-Effort Tuning, 2×5 Repeated CV Mean ± Std, Paired t-test / Wilcoxon / McNemar / Bootstrap 95% CIs, Full `2.83M`-flow 60/20/20 Holdout, Two-Stage Calibration, Per-Class F1, and Mon–Fri Concept Drift) plus high-resolution figures.
4. **Ablation Study & Error Analysis (`3_Ablation_Study_and_Error_Analysis/Ablation_Study_and_Error_Analysis.docx`)** — Examines stepwise component ablations (`A1 -> A7`), Scaling / Top-35 Feature-Selection / `2.52M` Deduplicated ablations, **Baseline vs. Extension failure comparison**, Two-Stage error propagation audit, the Bayes Base-Rate Precision Paradox, feature-space error diagnostics, and honest limitations.
5. **Executable Code & Notebooks (`1_Extension_Code_and_Notebooks/`)** — Inspects `extension_pipeline.py`, the 3 fully executed Jupyter notebooks (`.ipynb` with all outputs & inline figures preserved, 0 errors), and the 4 reproducible experiment scripts in `experiment_scripts/`.

---

## 2. Folder Structure and File Inventory

```text
DELIVERABLE_2_FINAL_VERIFIED_SUBMISSION/
├── README.md
├── 1_Extension_Code_and_Notebooks/
│   ├── extension_pipeline.py                          # Reusable leakage-free 4-pillar ML & stats library
│   ├── 01_Extension_Preprocessing_Tuning_and_CV.ipynb # Executed notebook: Stage A, Tuning, 2x5 CV & Stats
│   ├── 02_Two_Stage_Threshold_and_Ablation.ipynb      # Executed notebook: 60/20/20, Two-Stage, Threshold & Ablations
│   ├── 03_Concept_Drift_and_Error_Analysis.ipynb      # Executed notebook: Mon-Fri Drift & Error Diagnostics
│   └── experiment_scripts/
│       ├── run_exp1_tuning.py                         # Equal-effort tuning (B=6 x 3 folds x 4 models x 3 regimes)
│       ├── run_exp1b_repeated_cv_stats.py             # 2x5 Repeated Stratified CV (10 folds) + paired tests
│       ├── run_exp2_full_holdout_twostage_ablation.py # Full 2.83M 60/20/20, Two-Stage, Ablations, McNemar, Errors
│       └── run_exp3_drift.py                          # Protocol A cross-day & Protocol B 14-window drift stream
├── 2_Results_Tables_and_Figures/
│   ├── Results_Tables_and_Statistical_Significance.docx  # Standalone Word report of all result tables & figures
│   ├── figures/                                          # 10 publication-grade 200-DPI PNG figures (fig1..fig10)
│   └── tables/                                           # 13 verified CSV & JSON experimental result files
├── 3_Ablation_Study_and_Error_Analysis/
│   └── Ablation_Study_and_Error_Analysis.docx         # Standalone Word report: all 4 ablations, error audit & limits
└── 4_Design_Decision_Log/
    └── Design_Decision_Log.docx                       # Complete 14-decision Team Design Decision Log (DD-01..DD-14)
```

---

## 3. Quick Requirement-to-File Map

| What to Check | Primary Report / Document | Supporting Data / Code |
|---|---|---|
| **Baseline vs. Extension Results (Full `2.83M` Flows)** | `2_Results_Tables_and_Figures/Results_Tables_and_Statistical_Significance.docx` (Tables 1, 7, 8; Fig. 3–5) | `tables/exp2a_full_holdout_single_stage.csv`, `tables/exp2b_twostage_threshold_calibration.csv`, Notebook 2 |
| **Equal-Effort Hyperparameter Tuning** | `Results_Tables_and_Statistical_Significance.docx` (Table 2, Fig. 1) | `tables/exp1_equal_effort_tuning.csv`, `experiment_scripts/run_exp1_tuning.py`, Notebook 1 |
| **2×5 Repeated CV (Mean ± Std)** | `Results_Tables_and_Statistical_Significance.docx` (Table 3, Fig. 2) | `tables/exp1b_repeated_cv_summary.csv`, `experiment_scripts/run_exp1b_repeated_cv_stats.py`, Notebook 1 |
| **Statistical Significance Tests** | `Results_Tables_and_Statistical_Significance.docx` (Tables 4–6) | `tables/exp1c_paired_significance_tests.csv`, `tables/exp2_full_holdout_twostage_ablation.json`, Notebooks 1 & 2 |
| **Concept Drift & Sliding-Window Retraining** | `Results_Tables_and_Statistical_Significance.docx` (Tables 9–10; Fig. 6–7) | `tables/exp4a_cross_day_drift.csv`, `tables/exp4b_sliding_window_stream.csv`, Notebook 3 |
| **Ablation Studies (Stepwise, Scaling, Top-35, Dedup)** | `3_Ablation_Study_and_Error_Analysis/Ablation_Study_and_Error_Analysis.docx` (Tables 1–3; Fig. 1–2) | `tables/exp3a_stepwise_ablation.csv`, `figures/fig6_*.png`, `figures/fig7_*.png`, Notebook 2 |
| **Baseline vs. Extension Error Analysis & Limitations** | `3_Ablation_Study_and_Error_Analysis/Ablation_Study_and_Error_Analysis.docx` (Tables 4–6; Fig. 3) | `tables/exp3b_twostage_error_propagation.csv`, `figures/fig10_*.png`, Notebook 3 |
| **Team Design Decision Log (`DD-01`–`DD-14`)** | `4_Design_Decision_Log/Design_Decision_Log.docx` | Covers baseline selection, extension selection, preprocessing, tuning, CV, and trade-offs |

---

## 4. Summary of Implemented Experiments & Verified Findings

Our extension implements the approved **4-pillar traditional ML pipeline** across **Decision Trees (DT)**, **Random Forest (RF)**, **Linear/Calibrated SVM**, and **Logistic Regression (LR)**:

1. **Stage A & Pillar 1 (Preprocessing & Imbalance Mitigation):** Dropped 8 zero-variance columns + `Fwd Header Length.1` (`78 -> 69` features), introduced leakage-free `SignedLogStandardScaler`, and benchmarked pure Cost-Sensitive weighting vs. training-only `AdaptiveHybridResampler` (BENIGN RUS + scaled-space Adaptive SMOTE with $k = \min(3, n_c - 1)$).
   - *Full-Dataset (`565,576` locked test flows):* **`RF Hybrid Resampled`** achieved the highest overall Macro F1 (**`0.87022`** vs. Tuned RF Baseline `0.84824`; Bootstrap 95% CI `[+0.00306, +0.04814]`) and highest Rare-5 Macro F1 (**`0.68138`** vs. `0.59064`; **+9.07%**, McNemar Rare-5 wins **`175 vs. 0`, $p = 1.63 	imes 10^{-39}$**) while training nearly 2× faster (`128.8s` vs. `240.1s`) with `0.138%` Benign FPR.
   - *2×5 Repeated CV (`10` paired folds):* **`LinearSVM Hybrid`** doubled Rare-5 F1 (`0.15120 -> 0.36030`, Holm $p = 3.72 	imes 10^{-5}$, Wilcoxon $p = 0.00195$), **`DT Cost-Sensitive`** reached `0.90429 ± 0.01602` Macro F1 (`Heartbleed = 1.00000` across all 10 folds, Holm Rare-5 $p = 0.0144$), and **`TwoStage_RF_RF (0.5%)`** raised Rare-5 Recall from `0.66379` to `0.80978`.
2. **Pillar 3 & Pillar 4 (Two-Stage Cascade & Validation Threshold Calibration):** Stage-1 RF achieved **`0.99993` ROC-AUC** (`0.99972` PR-AUC); at $t = 0.50$, `TwoStage_RF_DT` reached Macro F1 = **`0.86793`** (Benign FPR `0.125%`). Validation-set calibration slashed high-FPR linear models (`CalibSVM 3.10% -> 0.45%`, `LR 3.17% -> 0.50%`), while lowering Stage-1 RF to $t = 0.10$ reached **`0.99989` Binary Attack Recall** (100% Stage-1 recall on Heartbleed, SQLi, and XSS) and uncovered a **Bayes Base-Rate Precision Paradox** when Benign false alarms enter a Benign-free Stage 2.
3. **Pillar 2 (Chronological Concept Drift & Sliding-Window Retraining):** Static Mon–Tue models collapsed to `0.0000` Binary F1 on Wednesday DoS and Friday PortScan/DDoS, whereas bounded Sliding-Window periodic retraining ($W = 3$, ~15s/update on CPU) recovered to **`0.9768–0.9850`** on Wednesday (Protocol A) and **`0.9402–0.9988`** on Friday W3–W4 (Protocol B).
4. **Ablations:** `SignedLogStandardScaler` boosted LinearSVM Macro F1 by **+14.05%** (5.7× lower FPR) and LR by **+12.37%**; fold-safe Top-35 RF pruning cut RF CS training time by 35% while raising Macro F1 (`0.80283 -> 0.83738`); and removing all `307,078` exact duplicates confirmed rare-attack gains persist on `2,520,798` unique flows.

---

## 5. Dependencies & Instructions to Run Code / Notebooks

### Required Python Libraries (Tested on Python 3.14.2, Standard 4-Core CPU, 16 GB RAM)
```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn python-docx jupyter nbconvert
```
*(No GPU and no external `imbalanced-learn` dependency required — `AdaptiveHybridResampler` is implemented cleanly in NumPy/scikit-learn inside `extension_pipeline.py` with `RANDOM_STATE = 42`.)*

### Viewing or Re-Running the Notebooks
1. All 3 Jupyter notebooks in `1_Extension_Code_and_Notebooks/` are **already executed end-to-end with all tables and figures embedded inline** (`0` errors) and can be viewed immediately without re-training.
2. To re-execute the notebooks locally from `1_Extension_Code_and_Notebooks/`:
   ```bash
   cd 1_Extension_Code_and_Notebooks
   jupyter nbconvert --to notebook --execute --inplace 01_Extension_Preprocessing_Tuning_and_CV.ipynb
   jupyter nbconvert --to notebook --execute --inplace 02_Two_Stage_Threshold_and_Ablation.ipynb
   jupyter nbconvert --to notebook --execute --inplace 03_Concept_Drift_and_Error_Analysis.ipynb
   ```
3. To re-run the full training experiments from raw CIC-IDS2017 CSVs, place the 8 official CSV files in `data/CIC-IDS2017/` (downloadable from UNB CIC: `https://www.unb.ca/cic/datasets/ids-2017.html`) and execute the scripts in `1_Extension_Code_and_Notebooks/experiment_scripts/` in order (`run_exp1_tuning.py` -> `run_exp1b_repeated_cv_stats.py` -> `run_exp2_full_holdout_twostage_ablation.py` -> `run_exp3_drift.py`).
