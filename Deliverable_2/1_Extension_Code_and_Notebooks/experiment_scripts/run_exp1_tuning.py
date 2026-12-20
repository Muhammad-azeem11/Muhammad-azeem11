"""
Deliverable 2 — Experiment 1A: Equal-Effort Hyperparameter Tuning
Strictly tunes both Single-Stage Baselines and Pillar-1 Extension models
with identical search budget (B = 6 configurations x 3-fold inner Stratified CV)
on the 80% Development split ONLY (zero test leakage).
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from extension_pipeline import (
    load_clean_cicids2017,
    SignedLogStandardScaler,
    adaptive_hybrid_resample,
    evaluate_multiclass,
    RANDOM_STATE,
)

CACHE_DIR = r"C:\Users\ibrahim laptops\Documents\antigravity\optimistic-carson\scratch_d2\cache"
RES_DIR = r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2\results"
os.makedirs(RES_DIR, exist_ok=True)

data = load_clean_cicids2017(cache_dir=CACHE_DIR)
X = data["X_clean69"]
y = data["y"]
class_names = data["class_names"]
benign_idx = class_names.index("BENIGN")

# Lock 20% holdout so tuning NEVER touches test flows
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
dev_idx, _ = next(sss.split(X, y))
X_dev, y_dev = X[dev_idx], y[dev_idx]

# Construct stratified tuning subset inside Dev: keep 100% of rare/small classes (<=2,000),
# stratified-sample larger classes to 2.2% (min 1,200) to keep all 216 inner CV fits fast (~5 min)
# while preserving every single rare attack instance and realistic extreme imbalance.
rng = np.random.default_rng(RANDOM_STATE)
tune_indices = []
for c in range(len(class_names)):
    c_idx = np.where(y_dev == c)[0]
    if len(c_idx) <= 2_000:
        tune_indices.append(c_idx)
    else:
        n_keep = max(1_200, int(round(len(c_idx) * 0.022)))
        tune_indices.append(rng.choice(c_idx, size=n_keep, replace=False))
tune_indices = np.concatenate(tune_indices)
rng.shuffle(tune_indices)

X_tune = X_dev[tune_indices]
y_tune = y_dev[tune_indices]
print(f"Tuning pool (strictly inside 80% Dev): {len(y_tune):,} rows across {len(class_names)} classes")

GRIDS = {
    "DT": [
        {"criterion": "gini", "max_depth": 16},
        {"criterion": "gini", "max_depth": 22},
        {"criterion": "gini", "max_depth": 28},
        {"criterion": "entropy", "max_depth": 16},
        {"criterion": "entropy", "max_depth": 22},
        {"criterion": "entropy", "max_depth": 28},
    ],
    "RF": [
        {"criterion": "gini", "max_depth": 18},
        {"criterion": "gini", "max_depth": 24},
        {"criterion": "gini", "max_depth": 30},
        {"criterion": "entropy", "max_depth": 18},
        {"criterion": "entropy", "max_depth": 24},
        {"criterion": "entropy", "max_depth": 30},
    ],
    "LinearSVM": [
        {"C": 0.05}, {"C": 0.1}, {"C": 0.5}, {"C": 1.0}, {"C": 2.0}, {"C": 5.0}
    ],
    "LR": [
        {"C": 0.05}, {"C": 0.1}, {"C": 0.5}, {"C": 1.0}, {"C": 2.0}, {"C": 5.0}
    ],
}


def build_estimator(model_family, params, weighted=False):
    if model_family == "DT":
        return DecisionTreeClassifier(
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            min_samples_split=2,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    elif model_family == "RF":
        return RandomForestClassifier(
            n_estimators=40,
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            max_features="sqrt",
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif model_family == "LinearSVM":
        return LinearSVC(
            C=params["C"],
            dual=False,
            max_iter=80,
            tol=1e-2,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    elif model_family == "LR":
        return LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=80,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    raise ValueError(model_family)


skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
folds = list(skf.split(X_tune, y_tune))

# Precompute fold-specific scaled arrays & hybrid-resampled arrays (strictly inside each fold)
fold_cache = []
for f_i, (tr, va) in enumerate(folds):
    Xtr, ytr = X_tune[tr], y_tune[tr]
    Xva, yva = X_tune[va], y_tune[va]
    sc_base = SignedLogStandardScaler().fit(Xtr)
    Xtr_sc = sc_base.transform(Xtr)
    Xva_sc = sc_base.transform(Xva)

    Xtr_hyb, ytr_hyb = adaptive_hybrid_resample(
        Xtr, ytr,
        benign_idx=benign_idx,
        benign_cap=18_000,
        minority_target=400,
        k_max=3,
        random_state=RANDOM_STATE + f_i,
    )
    sc_hyb = SignedLogStandardScaler().fit(Xtr_hyb)
    Xtr_hyb_sc = sc_hyb.transform(Xtr_hyb)
    Xva_hyb_sc = sc_hyb.transform(Xva)

    fold_cache.append({
        "Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva,
        "Xtr_sc": Xtr_sc, "Xva_sc": Xva_sc,
        "Xtr_hyb": Xtr_hyb, "ytr_hyb": ytr_hyb,
        "Xtr_hyb_sc": Xtr_hyb_sc, "Xva_hyb_sc": Xva_hyb_sc,
    })
print("Precomputed 3 inner CV folds cleanly (zero leakage).")

records = []
best_configs = {}

for regime in ["Baseline_Unweighted", "Extension_CostSensitive", "Extension_HybridResampled"]:
    best_configs[regime] = {}
    for family, param_list in GRIDS.items():
        use_scaler = family in ("LinearSVM", "LR")
        weighted = (regime == "Extension_CostSensitive")
        use_hyb = (regime == "Extension_HybridResampled")
        best_score = -1.0
        best_rec = None

        print(f"\n--- Tuning {family} | {regime} (Budget B={len(param_list)} x 3 folds) ---")
        for cfg_id, params in enumerate(param_list, start=1):
            mf1s, r5s, wf1s, fprs, times = [], [], [], [], []
            for f_i, fc in enumerate(fold_cache):
                if use_hyb:
                    X_fit = fc["Xtr_hyb_sc"] if use_scaler else fc["Xtr_hyb"]
                    y_fit = fc["ytr_hyb"]
                    X_eval = fc["Xva_hyb_sc"] if use_scaler else fc["Xva"]
                else:
                    X_fit = fc["Xtr_sc"] if use_scaler else fc["Xtr"]
                    y_fit = fc["ytr"]
                    X_eval = fc["Xva_sc"] if use_scaler else fc["Xva"]

                clf = build_estimator(family, params, weighted=weighted)
                t0 = time.time()
                clf.fit(X_fit, y_fit)
                dt = time.time() - t0
                pred = clf.predict(X_eval)
                ev = evaluate_multiclass(fc["yva"], pred, class_names, benign_idx=benign_idx)
                mf1s.append(ev["macro_f1"])
                r5s.append(ev["rare5_macro_f1"])
                wf1s.append(ev["weighted_f1"])
                fprs.append(ev["benign_fpr"])
                times.append(dt)

            rec = {
                "regime": regime,
                "model_family": family,
                "config_id": cfg_id,
                "params": params,
                "params_str": ", ".join(f"{k}={v}" for k, v in params.items()),
                "cv_macro_f1_mean": round(float(np.mean(mf1s)), 5),
                "cv_macro_f1_std": round(float(np.std(mf1s, ddof=1)), 5),
                "cv_rare5_f1_mean": round(float(np.mean(r5s)), 5),
                "cv_weighted_f1_mean": round(float(np.mean(wf1s)), 5),
                "cv_benign_fpr_mean": round(float(np.mean(fprs)), 5),
                "mean_fit_sec": round(float(np.mean(times)), 2),
            }
            records.append(rec)
            print(
                f"  [{cfg_id}/6] {rec['params_str']:<28s} | "
                f"Macro-F1={rec['cv_macro_f1_mean']:.5f}±{rec['cv_macro_f1_std']:.4f} | "
                f"Rare5-F1={rec['cv_rare5_f1_mean']:.5f} | FPR={rec['cv_benign_fpr_mean']:.5f} | "
                f"{rec['mean_fit_sec']:.2f}s"
            )
            if rec["cv_macro_f1_mean"] > best_score:
                best_score = rec["cv_macro_f1_mean"]
                best_rec = rec

        best_configs[regime][family] = best_rec
        print(f"  => SELECTED: {best_rec['params_str']} (CV Macro-F1 = {best_rec['cv_macro_f1_mean']:.5f})")

out_json = os.path.join(RES_DIR, "exp1_equal_effort_tuning.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({"tuning_pool_rows": int(len(y_tune)), "budget_per_family": 6, "inner_folds": 3, "best_configs": best_configs, "all_candidates": records}, f, indent=2)

pd.DataFrame(records).to_csv(os.path.join(RES_DIR, "exp1_equal_effort_tuning.csv"), index=False)
print(f"\nSaved equal-effort tuning results to {out_json}")
