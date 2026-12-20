"""
Deliverable 2 — Experiment 1B: 2x5 Repeated Stratified Cross-Validation (10 Paired Folds)
and Paired Statistical Significance Testing (Paired t-test, Wilcoxon Signed-Rank Test,
Cohen's d, and Holm-Bonferroni Multiple-Comparison Correction).

Preserves 100% of all rare/small attack classes (<= 5,000 flows: Heartbleed=11,
Web Attack SQLi=21, Infiltration=36, Web Attack XSS=652, Web Attack Brute Force=1,507,
Bot=1,956) alongside a stratified 5% sample of larger classes (total ~145,367 flows,
BENIGN = 78.12% vs 80.32% full dataset, extreme imbalance ratio 10,324:1) so that
10 paired stratified folds (2 independent 5-fold repeats) execute cleanly on standard
CPU hardware with full Wilcoxon statistical power (min two-sided p = 0.00195 < 0.01).
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2")
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from extension_pipeline import (
    load_clean_cicids2017,
    SignedLogStandardScaler,
    adaptive_hybrid_resample,
    TwoStageNIDS,
    evaluate_multiclass,
    paired_significance_summary,
    holm_bonferroni,
    RARE_5_CLASSES,
    RANDOM_STATE,
)

CACHE_DIR = r"C:\Users\ibrahim laptops\Documents\antigravity\optimistic-carson\scratch_d2\cache"
RES_DIR = r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2\results"
os.makedirs(RES_DIR, exist_ok=True)

data = load_clean_cicids2017(cache_dir=CACHE_DIR)
X_full = data["X_clean69"]
y_full = data["y"]
class_names = data["class_names"]
benign_idx = class_names.index("BENIGN")

with open(os.path.join(RES_DIR, "exp1_equal_effort_tuning.json"), "r", encoding="utf-8") as f:
    best_cfg = json.load(f)["best_configs"]

# Construct Repeated-CV Cohort: 100% of all classes <= 5,000 + exact 5% stratified of > 5,000
rng = np.random.default_rng(RANDOM_STATE)
cohort_idx = []
for c in range(len(class_names)):
    c_i = np.where(y_full == c)[0]
    if len(c_i) <= 5_000:
        cohort_idx.append(c_i)
    else:
        n_take = int(round(len(c_i) * 0.05))
        cohort_idx.append(rng.choice(c_i, size=n_take, replace=False))
cohort_idx = np.concatenate(cohort_idx)
rng.shuffle(cohort_idx)

X_cv = X_full[cohort_idx]
y_cv = y_full[cohort_idx]
benign_share = float((y_cv == benign_idx).mean() * 100)
imb_ratio = float((y_cv == benign_idx).sum() / max((y_cv == class_names.index("Heartbleed")).sum(), 1))
print(f"2x5 Repeated CV Cohort: {len(y_cv):,} flows | BENIGN={benign_share:.2f}% | Imbalance={imb_ratio:,.1f}:1 (100% of all rare classes preserved)")

rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)
splits = list(rskf.split(X_cv, y_cv))


def make_clf(family, params, weighted=False):
    if family == "DT":
        return DecisionTreeClassifier(
            criterion=params["criterion"], max_depth=params["max_depth"],
            min_samples_split=2, class_weight="balanced" if weighted else None, random_state=RANDOM_STATE
        )
    elif family == "RF":
        return RandomForestClassifier(
            n_estimators=60, criterion=params["criterion"], max_depth=params["max_depth"],
            max_features="sqrt", class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1, random_state=RANDOM_STATE
        )
    elif family == "LinearSVM":
        return OneVsRestClassifier(
            LinearSVC(
                C=params["C"], dual=False, max_iter=60, tol=2e-2,
                class_weight="balanced" if weighted else None, random_state=RANDOM_STATE
            ),
            n_jobs=-1,
        )
    elif family == "LR":
        return LogisticRegression(
            C=params["C"], solver="lbfgs", max_iter=100,
            class_weight="balanced" if weighted else None, random_state=RANDOM_STATE
        )
    raise ValueError(family)


model_keys = [
    f"{fam}__{reg}"
    for reg in ["Baseline_Unweighted", "Extension_CostSensitive", "Extension_HybridResampled"]
    for fam in ["DT", "RF", "LinearSVM", "LR"]
] + ["TwoStage_RF_RF__Calibrated_0.5%"]

fold_metrics = {k: [] for k in model_keys}

for fold_i, (tr_idx, te_idx) in enumerate(splits):
    rep_id = fold_i // 5 + 1
    f_in_rep = fold_i % 5 + 1
    print(f"\n=== Repeat {rep_id}/2 | Fold {f_in_rep}/5 (Global Fold {fold_i+1}/10) ===")
    Xtr, ytr = X_cv[tr_idx], y_cv[tr_idx]
    Xte, yte = X_cv[te_idx], y_cv[te_idx]

    # Fold-only SignedLogStandardScaler
    sc = SignedLogStandardScaler().fit(Xtr)
    Xtr_sc = sc.transform(Xtr)
    Xte_sc = sc.transform(Xte)

    # Fold-only Hybrid Resampling
    Xtr_hyb, ytr_hyb = adaptive_hybrid_resample(
        Xtr, ytr, benign_idx=benign_idx, benign_cap=35_000, minority_target=600, k_max=3, random_state=RANDOM_STATE + fold_i
    )
    sc_hyb = SignedLogStandardScaler().fit(Xtr_hyb)
    Xtr_hyb_sc = sc_hyb.transform(Xtr_hyb)
    Xte_hyb_sc = sc_hyb.transform(Xte)

    for reg in ["Baseline_Unweighted", "Extension_CostSensitive", "Extension_HybridResampled"]:
        for fam in ["DT", "RF", "LinearSVM", "LR"]:
            key = f"{fam}__{reg}"
            params = best_cfg[reg][fam]["params"]
            use_sc = fam in ("LinearSVM", "LR")
            weighted = (reg == "Extension_CostSensitive")
            use_hyb = (reg == "Extension_HybridResampled")

            clf = make_clf(fam, params, weighted=weighted)
            if use_hyb:
                X_fit, y_fit, X_eval = (Xtr_hyb_sc if use_sc else Xtr_hyb), ytr_hyb, (Xte_hyb_sc if use_sc else Xte)
            else:
                X_fit, y_fit, X_eval = (Xtr_sc if use_sc else Xtr), ytr, (Xte_sc if use_sc else Xte)

            t0 = time.time()
            clf.fit(X_fit, y_fit)
            fit_s = round(time.time() - t0, 2)
            pred = clf.predict(X_eval)
            ev = evaluate_multiclass(yte, pred, class_names, benign_idx=benign_idx)
            fold_metrics[key].append({
                "fold": fold_i + 1, "repeat": rep_id,
                "macro_f1": ev["macro_f1"], "macro_recall": ev["macro_recall"], "macro_precision": ev["macro_precision"],
                "rare5_macro_f1": ev["rare5_macro_f1"], "rare5_macro_recall": ev["rare5_macro_recall"],
                "weighted_f1": ev["weighted_f1"], "accuracy": ev["accuracy"],
                "benign_fpr": ev["benign_fpr"], "binary_attack_recall": ev["binary_attack_recall"],
                "train_sec": fit_s,
                "per_class_f1": {c: ev["per_class"][c]["f1"] for c in RARE_5_CLASSES + ["Web Attack - Brute Force"]},
            })
            print(f"  {key:<38s} | MF1={ev['macro_f1']:.5f} | R5={ev['rare5_macro_f1']:.5f} | FPR={ev['benign_fpr']:.5f} | {fit_s:.1f}s")

    # Two-Stage RF (inner 15% validation split strictly inside Xtr for Pillar-4 threshold calibration!)
    from sklearn.model_selection import StratifiedShuffleSplit
    inner_sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE + fold_i)
    in_tr, in_val = next(inner_sss.split(Xtr, ytr))
    rf_p = best_cfg["Extension_HybridResampled"]["RF"]["params"]
    ts = TwoStageNIDS(
        stage1_estimator=RandomForestClassifier(
            n_estimators=60, criterion=rf_p["criterion"], max_depth=rf_p["max_depth"],
            max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE + fold_i
        ),
        stage2_estimator=RandomForestClassifier(
            n_estimators=80, criterion=rf_p["criterion"], max_depth=rf_p["max_depth"],
            max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE + fold_i
        ),
        benign_idx=benign_idx,
        stage2_minority_target=600,
        random_state=RANDOM_STATE + fold_i,
    )
    ts.fit(Xtr[in_tr], ytr[in_tr])
    cal = ts.calibrate(Xtr[in_val], ytr[in_val], max_fpr=0.005)
    pred_ts, p_ts, _ = ts.predict(Xte, threshold=cal["calibrated"]["threshold"])
    ev_ts = evaluate_multiclass(yte, pred_ts, class_names, benign_idx=benign_idx, p_attack=p_ts)
    fold_metrics["TwoStage_RF_RF__Calibrated_0.5%"].append({
        "fold": fold_i + 1, "repeat": rep_id,
        "macro_f1": ev_ts["macro_f1"], "macro_recall": ev_ts["macro_recall"], "macro_precision": ev_ts["macro_precision"],
        "rare5_macro_f1": ev_ts["rare5_macro_f1"], "rare5_macro_recall": ev_ts["rare5_macro_recall"],
        "weighted_f1": ev_ts["weighted_f1"], "accuracy": ev_ts["accuracy"],
        "benign_fpr": ev_ts["benign_fpr"], "binary_attack_recall": ev_ts["binary_attack_recall"],
        "roc_auc": ev_ts["roc_auc"], "pr_auc": ev_ts["pr_auc"],
        "threshold": cal["calibrated"]["threshold"],
        "train_sec": round(ts.train_time_stage1_ + ts.train_time_stage2_, 2),
        "per_class_f1": {c: ev_ts["per_class"][c]["f1"] for c in RARE_5_CLASSES + ["Web Attack - Brute Force"]},
    })
    print(
        f"  {'TwoStage_RF_RF__Calibrated_0.5%':<38s} | MF1={ev_ts['macro_f1']:.5f} | "
        f"R5={ev_ts['rare5_macro_f1']:.5f} | FPR={ev_ts['benign_fpr']:.5f} | t={cal['calibrated']['threshold']:.3f}"
    )

# Aggregate Mean ± Std across all 10 folds
summary_rows = []
for k in model_keys:
    rows = fold_metrics[k]
    rec = {"model_key": k, "n_folds": len(rows)}
    for metric in ["macro_f1", "macro_recall", "macro_precision", "rare5_macro_f1", "rare5_macro_recall", "weighted_f1", "accuracy", "benign_fpr", "binary_attack_recall", "train_sec"]:
        vals = [r[metric] for r in rows]
        rec[f"{metric}_mean"] = round(float(np.mean(vals)), 5)
        rec[f"{metric}_std"] = round(float(np.std(vals, ddof=1)), 5)
    for rc in RARE_5_CLASSES + ["Web Attack - Brute Force"]:
        vals = [r["per_class_f1"][rc] for r in rows]
        rec[f"f1_{rc}_mean"] = round(float(np.mean(vals)), 5)
        rec[f"f1_{rc}_std"] = round(float(np.std(vals, ddof=1)), 5)
    summary_rows.append(rec)

# Paired Significance Tests across all 10 paired folds (Paired t-test + Wilcoxon Signed-Rank + Cohen's d)
sig_pairs = [
    ("DT: CostSensitive vs Baseline", "DT__Baseline_Unweighted", "DT__Extension_CostSensitive"),
    ("DT: HybridResampled vs Baseline", "DT__Baseline_Unweighted", "DT__Extension_HybridResampled"),
    ("RF: CostSensitive vs Baseline", "RF__Baseline_Unweighted", "RF__Extension_CostSensitive"),
    ("RF: HybridResampled vs Baseline", "RF__Baseline_Unweighted", "RF__Extension_HybridResampled"),
    ("LinearSVM: CostSensitive vs Baseline", "LinearSVM__Baseline_Unweighted", "LinearSVM__Extension_CostSensitive"),
    ("LinearSVM: HybridResampled vs Baseline", "LinearSVM__Baseline_Unweighted", "LinearSVM__Extension_HybridResampled"),
    ("LR: CostSensitive vs Baseline", "LR__Baseline_Unweighted", "LR__Extension_CostSensitive"),
    ("LR: HybridResampled vs Baseline", "LR__Baseline_Unweighted", "LR__Extension_HybridResampled"),
    ("TwoStage_RF(0.5%) vs RF_Baseline", "RF__Baseline_Unweighted", "TwoStage_RF_RF__Calibrated_0.5%"),
    ("TwoStage_RF(0.5%) vs DT_Baseline", "DT__Baseline_Unweighted", "TwoStage_RF_RF__Calibrated_0.5%"),
]

sig_results = []
for label, k_a, k_b in sig_pairs:
    mf1_a = [r["macro_f1"] for r in fold_metrics[k_a]]
    mf1_b = [r["macro_f1"] for r in fold_metrics[k_b]]
    r5_a = [r["rare5_macro_f1"] for r in fold_metrics[k_a]]
    r5_b = [r["rare5_macro_f1"] for r in fold_metrics[k_b]]
    fpr_a = [r["benign_fpr"] for r in fold_metrics[k_a]]
    fpr_b = [r["benign_fpr"] for r in fold_metrics[k_b]]
    sig_results.append({
        "comparison": label,
        "macro_f1": paired_significance_summary(mf1_a, mf1_b),
        "rare5_f1": paired_significance_summary(r5_a, r5_b),
        "benign_fpr": paired_significance_summary(fpr_a, fpr_b),
    })

# Holm-Bonferroni correction across the 10 planned comparisons
t_pvals = [s["macro_f1"]["t_pvalue"] for s in sig_results]
w_pvals = [s["macro_f1"]["wilcoxon_pvalue"] if s["macro_f1"]["wilcoxon_pvalue"] is not None else 1.0 for s in sig_results]
r5_t_pvals = [s["rare5_f1"]["t_pvalue"] for s in sig_results]
adj_t = holm_bonferroni(t_pvals)
adj_w = holm_bonferroni(w_pvals)
adj_r5 = holm_bonferroni(r5_t_pvals)
for i, s in enumerate(sig_results):
    s["macro_f1"]["holm_t_pvalue"] = adj_t[i]
    s["macro_f1"]["holm_wilcoxon_pvalue"] = adj_w[i]
    s["rare5_f1"]["holm_t_pvalue"] = adj_r5[i]

out_json = os.path.join(RES_DIR, "exp1b_repeated_cv_and_stats.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "cohort_info": {"n_rows": int(len(y_cv)), "benign_pct": round(benign_share, 2), "imbalance_ratio": round(imb_ratio, 1), "cv_scheme": "2x5 Repeated Stratified CV (10 paired folds)"},
        "summary_table": summary_rows,
        "paired_significance": sig_results,
        "per_fold_metrics": fold_metrics,
    }, f, indent=2)
pd.DataFrame(summary_rows).to_csv(os.path.join(RES_DIR, "exp1b_repeated_cv_summary.csv"), index=False)
print(f"\nSaved 2x5 Repeated CV and Statistical Significance results to {out_json}")
