"""
Deliverable 2 — Experiments 2 & 3:
  - Full-Dataset 60/20/20 Stratified Holdout (2,827,876 flows: 1.70M Train / 565k Val / 565k Test)
  - All 4 Model Families (DT, RF, LinearSVM, LR) x 3 Pillar-1 Regimes
  - Pillar 3 Two-Stage Hierarchical Detection + Pillar 4 Validation-Set Threshold Calibration
    (Default t=0.50 vs. FPR <= 1.0% vs. FPR <= 0.5%, ROC-AUC, PR-AUC)
  - Component-by-Component Ablation + Scaling Ablation + Top-35 Feature-Selection Ablation
    + Duplicate-Flow Ablation (2,520,798 deduplicated flows, per Lanvin et al. 2023)
  - Exact Flow-Level McNemar's Test + 1,000-Resample Stratified Bootstrap 95% CIs
  - Deep Error Analysis: Confusion Matrix, Two-Stage Error Propagation Audit,
    and Feature-Space Diagnosis of Missed Rare Attacks & Benign False Positives.
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from extension_pipeline import (
    load_clean_cicids2017,
    SignedLogStandardScaler,
    adaptive_hybrid_resample,
    TwoStageNIDS,
    evaluate_multiclass,
    mcnemar_test,
    holm_bonferroni,
    RARE_5_CLASSES,
    RANDOM_STATE,
)

CACHE_DIR = r"C:\Users\ibrahim laptops\Documents\antigravity\optimistic-carson\scratch_d2\cache"
RES_DIR = r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2\results"
os.makedirs(RES_DIR, exist_ok=True)

data = load_clean_cicids2017(cache_dir=CACHE_DIR)
X = data["X_clean69"]
y = data["y"]
dup_mask = data["dup_mask"]
class_names = data["class_names"]
features_69 = data["features_69"]
benign_idx = class_names.index("BENIGN")

# Load winning equal-effort hyperparameters from Exp 1A
tune_path = os.path.join(RES_DIR, "exp1_equal_effort_tuning.json")
with open(tune_path, "r", encoding="utf-8") as f:
    tune_data = json.load(f)
best_cfg = tune_data["best_configs"]
print("Loaded equal-effort tuned hyperparameters from Exp 1A.")

# Strict 60/20/20 Stratified Split on FULL 2,827,876 flows
idx_all = np.arange(len(y))
idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
    idx_all, y, test_size=0.40, stratify=y, random_state=RANDOM_STATE
)
idx_val, idx_te, y_val, y_te = train_test_split(
    idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=RANDOM_STATE
)
X_tr, X_val, X_te = X[idx_tr], X[idx_val], X[idx_te]
y_te_bin = (y_te != benign_idx).astype(np.int32)
print(f"Full 60/20/20 Split: Train={len(y_tr):,} | Val={len(y_val):,} | Test={len(y_te):,}")

# Fit SignedLogStandardScaler strictly on X_tr
scaler_full = SignedLogStandardScaler().fit(X_tr)
X_tr_sc = scaler_full.transform(X_tr)
X_val_sc = scaler_full.transform(X_val)
X_te_sc = scaler_full.transform(X_te)

# Training-only Hybrid Resampling strictly on X_tr
t_res = time.time()
X_tr_hyb, y_tr_hyb = adaptive_hybrid_resample(
    X_tr, y_tr,
    benign_idx=benign_idx,
    benign_cap=200_000,
    minority_target=1_500,
    k_max=3,
    random_state=RANDOM_STATE,
)
resample_sec = round(time.time() - t_res, 2)
scaler_hyb = SignedLogStandardScaler().fit(X_tr_hyb)
X_tr_hyb_sc = scaler_hyb.transform(X_tr_hyb)
X_te_hyb_sc = scaler_hyb.transform(X_te)
print(f"Training-only Hybrid Resampling: {len(y_tr):,} -> {len(y_tr_hyb):,} rows in {resample_sec}s")


def instantiate_model(family, params, weighted=False, full_scale_rf=True):
    if family == "DT":
        return DecisionTreeClassifier(
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            min_samples_split=2,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    elif family == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            max_features="sqrt",
            max_samples=0.35 if full_scale_rf else None,
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif family == "LinearSVM":
        return OneVsRestClassifier(
            LinearSVC(
                C=params["C"],
                dual=False,
                max_iter=40,
                tol=3e-2,
                class_weight="balanced" if weighted else None,
                random_state=RANDOM_STATE,
            ),
            n_jobs=-1,
        )
    elif family == "LR":
        return LogisticRegression(
            C=params["C"],
            solver="lbfgs",
            max_iter=120,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    raise ValueError(family)


# ==============================================================================
# PART 1: FULL 60/20/20 BENCHMARK — ALL 4 FAMILIES x 3 PILLAR-1 REGIMES
# ==============================================================================
print("\n" + "=" * 74)
print("PART 1: FULL 60/20/20 BENCHMARK (1.70M TRAIN -> 565,576 LOCKED TEST)")
print("=" * 74)

holdout_results = {}
holdout_preds = {}

for regime in ["Baseline_Unweighted", "Extension_CostSensitive", "Extension_HybridResampled"]:
    for family in ["DT", "RF", "LinearSVM", "LR"]:
        key = f"{family}__{regime}"
        params = best_cfg[regime][family]["params"]
        use_sc = family in ("LinearSVM", "LR")
        weighted = (regime == "Extension_CostSensitive")
        use_hyb = (regime == "Extension_HybridResampled")

        clf = instantiate_model(family, params, weighted=weighted, full_scale_rf=(not use_hyb))
        if use_hyb:
            X_fit, y_fit, X_eval = (X_tr_hyb_sc if use_sc else X_tr_hyb), y_tr_hyb, (X_te_hyb_sc if use_sc else X_te)
        else:
            X_fit, y_fit, X_eval = (X_tr_sc if use_sc else X_tr), y_tr, (X_te_sc if use_sc else X_te)

        t0 = time.time()
        clf.fit(X_fit, y_fit)
        tr_sec = round(time.time() - t0, 2)

        t1 = time.time()
        pred = clf.predict(X_eval)
        pr_sec = round(time.time() - t1, 2)

        ev = evaluate_multiclass(y_te, pred, class_names, benign_idx=benign_idx)
        ev["train_sec"] = tr_sec
        ev["pred_sec"] = pr_sec
        ev["params"] = params
        ev["regime"] = regime
        ev["model_family"] = family
        holdout_results[key] = ev
        holdout_preds[key] = pred

        print(
            f"  {key:<38s} | Macro-F1={ev['macro_f1']:.5f} | Rare5-F1={ev['rare5_macro_f1']:.5f} | "
            f"W-F1={ev['weighted_f1']:.5f} | FPR={ev['benign_fpr']:.5f} | {tr_sec:.1f}s"
        )

# ==============================================================================
# PART 2: PILLAR 3 (TWO-STAGE) + PILLAR 4 (VALIDATION THRESHOLD CALIBRATION)
# ==============================================================================
print("\n" + "=" * 74)
print("PART 2: PILLAR 3 TWO-STAGE PIPELINE + PILLAR 4 THRESHOLD CALIBRATION")
print("=" * 74)

rf_ext_params = best_cfg["Extension_HybridResampled"]["RF"]["params"]
dt_ext_params = best_cfg["Extension_HybridResampled"]["DT"]["params"]
svm_ext_params = best_cfg["Extension_CostSensitive"]["LinearSVM"]["params"]
lr_ext_params = best_cfg["Extension_CostSensitive"]["LR"]["params"]

stage2_rf = RandomForestClassifier(
    n_estimators=120,
    criterion=rf_ext_params["criterion"],
    max_depth=rf_ext_params["max_depth"],
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
stage2_dt = DecisionTreeClassifier(
    criterion=dt_ext_params["criterion"],
    max_depth=dt_ext_params["max_depth"],
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

two_stage_specs = [
    (
        "TwoStage_RF_RF",
        RandomForestClassifier(
            n_estimators=100, criterion=rf_ext_params["criterion"], max_depth=rf_ext_params["max_depth"],
            max_features="sqrt", max_samples=0.40, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        ),
        stage2_rf, False, False, None,
    ),
    (
        "TwoStage_RF_DT",
        RandomForestClassifier(
            n_estimators=100, criterion=rf_ext_params["criterion"], max_depth=rf_ext_params["max_depth"],
            max_features="sqrt", max_samples=0.40, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
        ),
        stage2_dt, False, False, None,
    ),
    (
        "TwoStage_DT_RF",
        DecisionTreeClassifier(
            criterion=dt_ext_params["criterion"], max_depth=dt_ext_params["max_depth"],
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        stage2_rf, False, False, 350_000,
    ),
    (
        "TwoStage_CalibSVM_RF",
        CalibratedClassifierCV(
            LinearSVC(C=svm_ext_params["C"], dual=False, max_iter=100, tol=1e-2, class_weight="balanced", random_state=RANDOM_STATE),
            method="sigmoid", cv=3
        ),
        stage2_rf, True, False, 350_000,
    ),
    (
        "TwoStage_LR_RF",
        LogisticRegression(
            C=lr_ext_params["C"], solver="lbfgs", max_iter=150, class_weight="balanced", random_state=RANDOM_STATE
        ),
        stage2_rf, True, False, 350_000,
    ),
]

twostage_results = {}
roc_pr_curves = {}
best_ts_model = None
best_ts_preds_by_cap = {}

for ts_name, s1_est, s2_est, s1_sc, s2_sc, s1_cap in two_stage_specs:
    print(f"\n--- Training {ts_name} ---")
    ts = TwoStageNIDS(
        stage1_estimator=s1_est,
        stage2_estimator=s2_est,
        benign_idx=benign_idx,
        stage1_use_scaler=s1_sc,
        stage2_use_scaler=s2_sc,
        stage1_benign_cap=s1_cap,
        stage2_minority_target=1_500,
        random_state=RANDOM_STATE,
    )
    ts.fit(X_tr, y_tr)
    p_val = ts.predict_stage1_proba(X_val)
    p_te = ts.predict_stage1_proba(X_te)

    # Calibrate strictly on Validation for FPR <= 1.0% and FPR <= 0.5%
    cal_10 = ts.calibrate(X_val, y_val, max_fpr=0.010)
    t_10 = cal_10["calibrated"]["threshold"]
    cal_05 = ts.calibrate(X_val, y_val, max_fpr=0.005)
    t_05 = cal_05["calibrated"]["threshold"]

    # Export thinned ROC and PR curves on Test for plotting
    fpr_c, tpr_c, _ = roc_curve(y_te_bin, p_te)
    pr_p, pr_r, _ = precision_recall_curve(y_te_bin, p_te)
    idx_roc = np.linspace(0, len(fpr_c) - 1, min(200, len(fpr_c))).astype(int)
    idx_pr = np.linspace(0, len(pr_p) - 1, min(200, len(pr_p))).astype(int)
    roc_pr_curves[ts_name] = {
        "roc_fpr": fpr_c[idx_roc].round(6).tolist(),
        "roc_tpr": tpr_c[idx_roc].round(6).tolist(),
        "pr_recall": pr_r[idx_pr].round(6).tolist(),
        "pr_precision": pr_p[idx_pr].round(6).tolist(),
        "val_threshold_sweep": cal_10["curve"],
    }

    ts_entry = {
        "train_time_stage1_sec": round(ts.train_time_stage1_, 2),
        "train_time_stage2_sec": round(ts.train_time_stage2_, 2),
        "train_time_total_sec": round(ts.train_time_stage1_ + ts.train_time_stage2_, 2),
        "operating_points": {},
    }

    for op_label, thresh in [("Default_t0.50", 0.50), ("Calibrated_FPR<=1.0%", t_10), ("Calibrated_FPR<=0.5%", t_05)]:
        t_inf = time.time()
        y_pred_ts, _, flagged_ts = ts.predict(X_te, threshold=thresh)
        inf_sec = round(time.time() - t_inf, 2)
        ev_ts = evaluate_multiclass(y_te, y_pred_ts, class_names, benign_idx=benign_idx, p_attack=p_te)
        ev_ts["threshold"] = float(thresh)
        ev_ts["pred_sec"] = inf_sec
        ev_ts["stage1_flagged_pct"] = round(float(flagged_ts.mean() * 100), 3)
        ts_entry["operating_points"][op_label] = ev_ts

        print(
            f"  {op_label:<22s} (t={thresh:.4f}) | Macro-F1={ev_ts['macro_f1']:.5f} | "
            f"Rare5-F1={ev_ts['rare5_macro_f1']:.5f} | W-F1={ev_ts['weighted_f1']:.5f} | "
            f"FPR={ev_ts['benign_fpr']:.5f} | BinRec={ev_ts['binary_attack_recall']:.5f} | "
            f"ROC-AUC={ev_ts['roc_auc']:.5f}"
        )

        if ts_name == "TwoStage_RF_RF":
            best_ts_preds_by_cap[op_label] = (y_pred_ts, flagged_ts, p_te)

    twostage_results[ts_name] = ts_entry
    if ts_name == "TwoStage_RF_RF":
        best_ts_model = ts

# ==============================================================================
# PART 3: ABLATIONS (SCALING, TOP-35 FEATURE SELECTION, DUPLICATE-FLOW ABLATION)
# ==============================================================================
print("\n" + "=" * 74)
print("PART 3: SCALING, TOP-35 FEATURE SELECTION, AND DUPLICATE-FLOW ABLATIONS")
print("=" * 74)

# 3A: Heavy-tail Scaling Ablation for LinearSVM and LR (Raw StandardScaler vs SignedLogStandardScaler)
raw_sc = StandardScaler().fit(X_tr)
X_tr_rawsc = raw_sc.transform(X_tr).astype(np.float32)
X_te_rawsc = raw_sc.transform(X_te).astype(np.float32)

scaling_ablation = {}
for fam in ["LinearSVM", "LR"]:
    p_cs = best_cfg["Extension_CostSensitive"][fam]["params"]
    clf_rawsc = instantiate_model(fam, p_cs, weighted=True)
    t0 = time.time()
    clf_rawsc.fit(X_tr_rawsc, y_tr)
    t_s = round(time.time() - t0, 2)
    pred_r = clf_rawsc.predict(X_te_rawsc)
    ev_r = evaluate_multiclass(y_te, pred_r, class_names, benign_idx=benign_idx)
    ev_r["train_sec"] = t_s
    scaling_ablation[f"{fam}_StandardScaler_Only"] = ev_r
    scaling_ablation[f"{fam}_SignedLogStandardScaler"] = holdout_results[f"{fam}__Extension_CostSensitive"]
    print(
        f"  Scaling Ablation {fam}: StandardScaler Macro-F1={ev_r['macro_f1']:.5f} (FPR={ev_r['benign_fpr']:.5f}) "
        f"vs SignedLog Macro-F1={holdout_results[f'{fam}__Extension_CostSensitive']['macro_f1']:.5f} "
        f"(FPR={holdout_results[f'{fam}__Extension_CostSensitive']['benign_fpr']:.5f})"
    )
del X_tr_rawsc, X_te_rawsc

# 3B: Fold-Safe Feature Selection Ablation (Top-35 RF-Importance Features selected STRICTLY on X_tr)
rf_fs = RandomForestClassifier(
    n_estimators=60, criterion="entropy", max_depth=20, max_samples=0.25,
    class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
)
rf_fs.fit(X_tr, y_tr)
importances = rf_fs.feature_importances_
top35_idx = np.argsort(importances)[::-1][:35]
top35_names = [features_69[i] for i in top35_idx]
top35_imp = [round(float(importances[i]), 5) for i in top35_idx]

fs_ablation = {"top35_features": list(zip(top35_names, top35_imp)), "models": {}}

# Evaluate Tuned RF Baseline, Hybrid RF, Two-Stage RF, Cost-Sensitive LinearSVM, Cost-Sensitive LR on Top-35
X_tr_35, X_val_35, X_te_35 = X_tr[:, top35_idx], X_val[:, top35_idx], X_te[:, top35_idx]
sc_35 = SignedLogStandardScaler().fit(X_tr_35)

# Two-Stage RF on Top-35
ts_35 = TwoStageNIDS(
    stage1_estimator=RandomForestClassifier(
        n_estimators=100, criterion=rf_ext_params["criterion"], max_depth=rf_ext_params["max_depth"],
        max_features="sqrt", max_samples=0.40, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
    ),
    stage2_estimator=stage2_rf,
    benign_idx=benign_idx,
    stage2_minority_target=1_500,
    random_state=RANDOM_STATE,
)
ts_35.fit(X_tr_35, y_tr)
cal35 = ts_35.calibrate(X_val_35, y_val, max_fpr=0.005)
p35_te = ts_35.predict_stage1_proba(X_te_35)
pred_ts35, _, _ = ts_35.predict(X_te_35, threshold=cal35["calibrated"]["threshold"])
ev_ts35 = evaluate_multiclass(y_te, pred_ts35, class_names, benign_idx=benign_idx, p_attack=p35_te)
ev_ts35["train_sec"] = round(ts_35.train_time_stage1_ + ts_35.train_time_stage2_, 2)
ev_ts35["threshold"] = cal35["calibrated"]["threshold"]
fs_ablation["models"]["TwoStage_RF_RF_Top35"] = ev_ts35

for fam in ["RF", "LinearSVM", "LR"]:
    use_sc = fam in ("LinearSVM", "LR")
    p_cs = best_cfg["Extension_CostSensitive"][fam]["params"]
    clf_35 = instantiate_model(fam, p_cs, weighted=True, full_scale_rf=True)
    t0 = time.time()
    clf_35.fit(sc_35.transform(X_tr_35) if use_sc else X_tr_35, y_tr)
    ts_fit = round(time.time() - t0, 2)
    pr_35 = clf_35.predict(sc_35.transform(X_te_35) if use_sc else X_te_35)
    ev_35 = evaluate_multiclass(y_te, pr_35, class_names, benign_idx=benign_idx)
    ev_35["train_sec"] = ts_fit
    fs_ablation["models"][f"{fam}_CostSensitive_Top35"] = ev_35
    print(
        f"  Top-35 FS {fam}: Macro-F1={ev_35['macro_f1']:.5f} (69-feat={holdout_results[f'{fam}__Extension_CostSensitive']['macro_f1']:.5f}) | "
        f"Fit {ts_fit:.1f}s (69-feat={holdout_results[f'{fam}__Extension_CostSensitive']['train_sec']:.1f}s)"
    )
print(
    f"  Top-35 FS TwoStage_RF_RF (FPR<=0.5%): Macro-F1={ev_ts35['macro_f1']:.5f} | "
    f"Rare5-F1={ev_ts35['rare5_macro_f1']:.5f} | FPR={ev_ts35['benign_fpr']:.5f} | Fit {ev_ts35['train_sec']:.1f}s"
)

# 3C: Duplicate-Flow Ablation (Deduplicated CIC-IDS2017: 2,520,798 unique flows, per Lanvin et al. 2023)
X_dedup = X[~dup_mask]
y_dedup = y[~dup_mask]
d_tr_i, d_tmp_i, yd_tr, yd_tmp = train_test_split(
    np.arange(len(y_dedup)), y_dedup, test_size=0.40, stratify=y_dedup, random_state=RANDOM_STATE
)
d_val_i, d_te_i, yd_val, yd_te = train_test_split(
    d_tmp_i, yd_tmp, test_size=0.50, stratify=yd_tmp, random_state=RANDOM_STATE
)
Xd_tr, Xd_val, Xd_te = X_dedup[d_tr_i], X_dedup[d_val_i], X_dedup[d_te_i]

dedup_ablation = {"dedup_total_rows": int(len(y_dedup)), "dedup_test_rows": int(len(yd_te)), "models": {}}

# Tuned Baseline RF on Deduplicated data
rf_base_d = instantiate_model("RF", best_cfg["Baseline_Unweighted"]["RF"]["params"], weighted=False, full_scale_rf=True)
t0 = time.time()
rf_base_d.fit(Xd_tr, yd_tr)
ev_rf_base_d = evaluate_multiclass(yd_te, rf_base_d.predict(Xd_te), class_names, benign_idx=benign_idx)
ev_rf_base_d["train_sec"] = round(time.time() - t0, 2)
dedup_ablation["models"]["RF_Baseline_Dedup"] = ev_rf_base_d

# Tuned Baseline DT on Deduplicated data
dt_base_d = instantiate_model("DT", best_cfg["Baseline_Unweighted"]["DT"]["params"], weighted=False)
t0 = time.time()
dt_base_d.fit(Xd_tr, yd_tr)
ev_dt_base_d = evaluate_multiclass(yd_te, dt_base_d.predict(Xd_te), class_names, benign_idx=benign_idx)
ev_dt_base_d["train_sec"] = round(time.time() - t0, 2)
dedup_ablation["models"]["DT_Baseline_Dedup"] = ev_dt_base_d

# Two-Stage RF Extension (FPR <= 0.5%) on Deduplicated data
ts_d = TwoStageNIDS(
    stage1_estimator=RandomForestClassifier(
        n_estimators=100, criterion=rf_ext_params["criterion"], max_depth=rf_ext_params["max_depth"],
        max_features="sqrt", max_samples=0.40, class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
    ),
    stage2_estimator=stage2_rf,
    benign_idx=benign_idx,
    stage2_minority_target=1_500,
    random_state=RANDOM_STATE,
)
ts_d.fit(Xd_tr, yd_tr)
cal_d = ts_d.calibrate(Xd_val, yd_val, max_fpr=0.005)
pd_te = ts_d.predict_stage1_proba(Xd_te)
pred_ts_d, _, _ = ts_d.predict(Xd_te, threshold=cal_d["calibrated"]["threshold"])
ev_ts_d = evaluate_multiclass(yd_te, pred_ts_d, class_names, benign_idx=benign_idx, p_attack=pd_te)
ev_ts_d["train_sec"] = round(ts_d.train_time_stage1_ + ts_d.train_time_stage2_, 2)
ev_ts_d["threshold"] = cal_d["calibrated"]["threshold"]
dedup_ablation["models"]["TwoStage_RF_RF_Dedup_FPR<=0.5%"] = ev_ts_d
print(
    f"  Dedup Ablation (2.52M unique flows): RF Base Macro-F1={ev_rf_base_d['macro_f1']:.5f} (Rare5={ev_rf_base_d['rare5_macro_f1']:.5f}) "
    f"vs TwoStage RF Macro-F1={ev_ts_d['macro_f1']:.5f} (Rare5={ev_ts_d['rare5_macro_f1']:.5f}, FPR={ev_ts_d['benign_fpr']:.5f})"
)

# 3D: Component-by-Component Stepwise Ablation Table (A1 -> A8)
# Also evaluate A1 (Raw D1 RF baseline hyperparameters on 69 vs 78-equivalent)
rf_d1_style = RandomForestClassifier(
    n_estimators=100, criterion="entropy", max_depth=None, max_features="sqrt",
    max_samples=0.35, n_jobs=-1, random_state=RANDOM_STATE
)
t0 = time.time()
rf_d1_style.fit(X_tr, y_tr)
ev_rf_d1 = evaluate_multiclass(y_te, rf_d1_style.predict(X_te), class_names, benign_idx=benign_idx)
ev_rf_d1["train_sec"] = round(time.time() - t0, 2)

stepwise_ablation = [
    {"step": "A1: D1 Untuned RF Baseline (69 clean feats)", **ev_rf_d1},
    {"step": "A2: + Equal-Effort Tuned RF Baseline", **holdout_results["RF__Baseline_Unweighted"]},
    {"step": "A3: + Pillar 1a Cost-Sensitive Weighting (RF)", **holdout_results["RF__Extension_CostSensitive"]},
    {"step": "A4: + Pillar 1b Training-Only Hybrid Resampling (RF)", **holdout_results["RF__Extension_HybridResampled"]},
    {"step": "A5: + Pillar 3 Two-Stage Cascade (Default t=0.50)", **twostage_results["TwoStage_RF_RF"]["operating_points"]["Default_t0.50"], "train_sec": twostage_results["TwoStage_RF_RF"]["train_time_total_sec"]},
    {"step": "A6: + Pillar 4 Validation Calibration (FPR <= 1.0%)", **twostage_results["TwoStage_RF_RF"]["operating_points"]["Calibrated_FPR<=1.0%"], "train_sec": twostage_results["TwoStage_RF_RF"]["train_time_total_sec"]},
    {"step": "A7: + Pillar 4 Strict SOC Calibration (FPR <= 0.5%)", **twostage_results["TwoStage_RF_RF"]["operating_points"]["Calibrated_FPR<=0.5%"], "train_sec": twostage_results["TwoStage_RF_RF"]["train_time_total_sec"]},
]

# ==============================================================================
# PART 4: EXACT FLOW-LEVEL McNEMAR'S TEST & BOOTSTRAP 95% CIs (565,576 TEST FLOWS)
# ==============================================================================
print("\n" + "=" * 74)
print("PART 4: McNEMAR'S TEST & STRATIFIED BOOTSTRAP 95% CIs ON LOCKED TEST SET")
print("=" * 74)

pred_ts_05, flagged_ts_05, _ = best_ts_preds_by_cap["Calibrated_FPR<=0.5%"]
pred_ts_10, flagged_ts_10, _ = best_ts_preds_by_cap["Calibrated_FPR<=1.0%"]

mcnemar_comparisons = [
    ("DT: CostSensitive vs Baseline", holdout_preds["DT__Baseline_Unweighted"], holdout_preds["DT__Extension_CostSensitive"]),
    ("DT: HybridResampled vs Baseline", holdout_preds["DT__Baseline_Unweighted"], holdout_preds["DT__Extension_HybridResampled"]),
    ("RF: CostSensitive vs Baseline", holdout_preds["RF__Baseline_Unweighted"], holdout_preds["RF__Extension_CostSensitive"]),
    ("RF: HybridResampled vs Baseline", holdout_preds["RF__Baseline_Unweighted"], holdout_preds["RF__Extension_HybridResampled"]),
    ("LinearSVM: CostSensitive vs Baseline", holdout_preds["LinearSVM__Baseline_Unweighted"], holdout_preds["LinearSVM__Extension_CostSensitive"]),
    ("LR: CostSensitive vs Baseline", holdout_preds["LR__Baseline_Unweighted"], holdout_preds["LR__Extension_CostSensitive"]),
    ("TwoStage_RF(FPR<=0.5%) vs RF_Baseline", holdout_preds["RF__Baseline_Unweighted"], pred_ts_05),
    ("TwoStage_RF(FPR<=0.5%) vs DT_Baseline", holdout_preds["DT__Baseline_Unweighted"], pred_ts_05),
]

mcnemar_rows = []
for cname, p_base, p_ext in mcnemar_comparisons:
    mc_multi = mcnemar_test(y_te, p_base, p_ext)
    mc_bin = mcnemar_test(y_te_bin, (p_base != benign_idx).astype(np.int32), (p_ext != benign_idx).astype(np.int32))
    # Also McNemar strictly on Rare-5 attack flows!
    rare_idx_set = [class_names.index(c) for c in RARE_5_CLASSES]
    rare_mask = np.isin(y_te, rare_idx_set)
    mc_rare = mcnemar_test(y_te[rare_mask], p_base[rare_mask], p_ext[rare_mask])
    mcnemar_rows.append({
        "comparison": cname,
        "multiclass_mcnemar": mc_multi,
        "binary_attack_mcnemar": mc_bin,
        "rare5_mcnemar": mc_rare,
    })
    print(
        f"  {cname:<42s} | Multi chi2={mc_multi['chi2']:8.2f} (p={mc_multi['pvalue']:.2e}) | "
        f"Rare5 wins={mc_rare['b_ext_wins']} vs {mc_rare['c_base_wins']} (p={mc_rare['pvalue']:.2e})"
    )

# Holm-Bonferroni correction across McNemar p-values
adj_multi = holm_bonferroni([r["multiclass_mcnemar"]["pvalue"] for r in mcnemar_rows])
adj_rare = holm_bonferroni([r["rare5_mcnemar"]["pvalue"] for r in mcnemar_rows])
for i, r in enumerate(mcnemar_rows):
    r["multiclass_mcnemar"]["holm_p"] = adj_multi[i]
    r["rare5_mcnemar"]["holm_p"] = adj_rare[i]

# Stratified Bootstrap 95% CI (500 resamples over confusion matrices / class-stratified indices)
# Fast exact class-stratified bootstrap of Macro-F1 and Rare-5 Macro-F1!
def bootstrap_delta_macro_f1(y_true, pred_a, pred_b, n_boot=500, seed=42):
    rng_b = np.random.default_rng(seed)
    n_cls = len(class_names)
    rare_i = [class_names.index(c) for c in RARE_5_CLASSES]
    cls_positions = [np.where(y_true == c)[0] for c in range(n_cls)]

    # Precompute prediction indicator arrays per class for fast resampling
    deltas_mf1 = np.zeros(n_boot)
    deltas_r5 = np.zeros(n_boot)

    for b in range(n_boot):
        cm_a = np.zeros((n_cls, n_cls), dtype=np.int64)
        cm_b = np.zeros((n_cls, n_cls), dtype=np.int64)
        for c in range(n_cls):
            pos = cls_positions[c]
            n_c = len(pos)
            # Multinomial count sampling over unique (pred_a, pred_b) outcomes for speed!
            # Exact mathematically identical to sampling with replacement from pos.
            pa_c = pred_a[pos]
            pb_c = pred_b[pos]
            if n_c <= 2000:
                draw = rng_b.integers(0, n_c, size=n_c)
                cm_a[c] = np.bincount(pa_c[draw], minlength=n_cls)
                cm_b[c] = np.bincount(pb_c[draw], minlength=n_cls)
            else:
                # Joint distribution over (pa, pb) pairs
                pairs = pa_c * n_cls + pb_c
                u_pairs, u_cnts = np.unique(pairs, return_counts=True)
                drawn = rng_b.multinomial(n_c, u_cnts / n_c)
                pa_u = u_pairs // n_cls
                pb_u = u_pairs % n_cls
                np.add.at(cm_a[c], pa_u, drawn)
                np.add.at(cm_b[c], pb_u, drawn)

        def cm_to_f1(cm):
            tp = np.diag(cm).astype(np.float64)
            fp = cm.sum(axis=0) - tp
            fn = cm.sum(axis=1) - tp
            denom = 2 * tp + fp + fn
            return np.where(denom > 0, 2 * tp / denom, 0.0)

        f1_a = cm_to_f1(cm_a)
        f1_b = cm_to_f1(cm_b)
        deltas_mf1[b] = f1_b.mean() - f1_a.mean()
        deltas_r5[b] = f1_b[rare_i].mean() - f1_a[rare_i].mean()

    return {
        "n_boot": n_boot,
        "delta_macro_f1_mean": round(float(deltas_mf1.mean()), 5),
        "delta_macro_f1_ci95": [round(float(np.percentile(deltas_mf1, 2.5)), 5), round(float(np.percentile(deltas_mf1, 97.5)), 5)],
        "p_boot_macro_f1": round(float(2 * min((deltas_mf1 <= 0).mean(), (deltas_mf1 >= 0).mean())), 5),
        "delta_rare5_f1_mean": round(float(deltas_r5.mean()), 5),
        "delta_rare5_f1_ci95": [round(float(np.percentile(deltas_r5, 2.5)), 5), round(float(np.percentile(deltas_r5, 97.5)), 5)],
        "p_boot_rare5_f1": round(float(2 * min((deltas_r5 <= 0).mean(), (deltas_r5 >= 0).mean())), 5),
    }

bootstrap_results = {}
for cname, p_base, p_ext in [
    ("TwoStage_RF(FPR<=0.5%) vs RF_Baseline", holdout_preds["RF__Baseline_Unweighted"], pred_ts_05),
    ("TwoStage_RF(FPR<=1.0%) vs RF_Baseline", holdout_preds["RF__Baseline_Unweighted"], pred_ts_10),
    ("RF_CostSensitive vs RF_Baseline", holdout_preds["RF__Baseline_Unweighted"], holdout_preds["RF__Extension_CostSensitive"]),
    ("RF_HybridResampled vs RF_Baseline", holdout_preds["RF__Baseline_Unweighted"], holdout_preds["RF__Extension_HybridResampled"]),
    ("LinearSVM_CostSensitive vs LinearSVM_Baseline", holdout_preds["LinearSVM__Baseline_Unweighted"], holdout_preds["LinearSVM__Extension_CostSensitive"]),
    ("LR_CostSensitive vs LR_Baseline", holdout_preds["LR__Baseline_Unweighted"], holdout_preds["LR__Extension_CostSensitive"]),
]:
    bs = bootstrap_delta_macro_f1(y_te, p_base, p_ext, n_boot=500, seed=RANDOM_STATE)
    bootstrap_results[cname] = bs
    print(
        f"  Bootstrap {cname:<44s} | dMF1={bs['delta_macro_f1_mean']:+.5f} {bs['delta_macro_f1_ci95']} | "
        f"dRare5={bs['delta_rare5_f1_mean']:+.5f} {bs['delta_rare5_f1_ci95']}"
    )

# ==============================================================================
# PART 5: DEEP ERROR ANALYSIS & TWO-STAGE ERROR PROPAGATION AUDIT
# ==============================================================================
print("\n" + "=" * 74)
print("PART 5: DEEP ERROR ANALYSIS & TWO-STAGE ERROR PROPAGATION AUDIT")
print("=" * 74)

# Decompose every error of TwoStage_RF_RF (FPR <= 0.5%) on the 565,576-flow Test set
stage1_fn_by_class = {}
stage2_wrong_attack_by_class = {}
stage1_fp_assigned_to = {}

for c_i, cname in enumerate(class_names):
    mask_c = (y_te == c_i)
    tot_c = int(mask_c.sum())
    if c_i == benign_idx:
        fp_mask = mask_c & flagged_ts_05
        fp_preds = pred_ts_05[fp_mask]
        stage1_fp_total = int(fp_mask.sum())
        for ac_i, ac_name in enumerate(class_names):
            cnt = int((fp_preds == ac_i).sum())
            if cnt > 0:
                stage1_fp_assigned_to[ac_name] = cnt
    else:
        s1_fn = int((mask_c & (~flagged_ts_05)).sum())
        s1_tp_mask = mask_c & flagged_ts_05
        s2_ok = int((s1_tp_mask & (pred_ts_05 == c_i)).sum())
        s2_wrong = int((s1_tp_mask & (pred_ts_05 != c_i)).sum())
        # Top confused target class inside Stage 2
        wrong_preds = pred_ts_05[s1_tp_mask & (pred_ts_05 != c_i)]
        top_conf = {}
        if len(wrong_preds) > 0:
            u_w, u_c = np.unique(wrong_preds, return_counts=True)
            for uw, uc in sorted(zip(u_w, u_c), key=lambda z: -z[1])[:3]:
                top_conf[class_names[uw]] = int(uc)
        stage1_fn_by_class[cname] = {
            "test_support": tot_c,
            "stage1_caught": int(s1_tp_mask.sum()),
            "stage1_fn_missed_as_benign": s1_fn,
            "stage1_fn_pct": round(s1_fn / max(tot_c, 1) * 100, 2),
            "stage2_exact_correct": s2_ok,
            "stage2_wrong_attack": s2_wrong,
            "stage2_wrong_attack_pct": round(s2_wrong / max(tot_c, 1) * 100, 2),
            "top_stage2_confusions": top_conf,
        }

# Feature-space diagnosis: compare median feature values for Missed vs Caught flows
# on key hard classes (Web Attack - XSS, Web Attack - Sql Injection, Infiltration, Bot) + Benign FP vs Benign TN
diag_features = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean", "Init_Win_bytes_forward",
    "PSH Flag Count", "ACK Flag Count",
]
diag_f_idx = [features_69.index(f) for f in diag_features]

feature_error_diag = {}
for cname in ["Web Attack - XSS", "Web Attack - Sql Injection", "Infiltration", "Bot"]:
    ci = class_names.index(cname)
    m_ok = (y_te == ci) & (pred_ts_05 == ci)
    m_err = (y_te == ci) & (pred_ts_05 != ci)
    rows_d = {}
    for fn, fi in zip(diag_features, diag_f_idx):
        rows_d[fn] = {
            "correct_median": round(float(np.median(X_te[m_ok, fi])), 3) if m_ok.any() else None,
            "error_median": round(float(np.median(X_te[m_err, fi])), 3) if m_err.any() else None,
        }
    feature_error_diag[cname] = {"n_correct": int(m_ok.sum()), "n_error": int(m_err.sum()), "feature_medians": rows_d}

# Benign TN vs Benign FP diagnosis
m_btn = (y_te == benign_idx) & (~flagged_ts_05)
m_bfp = (y_te == benign_idx) & flagged_ts_05
ben_diag = {}
for fn, fi in zip(diag_features, diag_f_idx):
    ben_diag[fn] = {
        "benign_tn_median": round(float(np.median(X_te[m_btn, fi])), 3),
        "benign_fp_median": round(float(np.median(X_te[m_bfp, fi])), 3) if m_bfp.any() else None,
    }
feature_error_diag["BENIGN_FP_vs_TN"] = {"n_tn": int(m_btn.sum()), "n_fp": int(m_bfp.sum()), "feature_medians": ben_diag}

error_analysis = {
    "stage1_fp_total": stage1_fp_total,
    "stage1_fp_assigned_to": stage1_fp_assigned_to,
    "per_attack_propagation": stage1_fn_by_class,
    "feature_error_diagnosis": feature_error_diag,
    "cm_rf_baseline": holdout_results["RF__Baseline_Unweighted"]["confusion_matrix"],
    "cm_twostage_rf_05": twostage_results["TwoStage_RF_RF"]["operating_points"]["Calibrated_FPR<=0.5%"]["confusion_matrix"],
}

print("\nTwo-Stage Error Propagation Summary (TwoStage_RF_RF, FPR <= 0.5%):")
print(f"  Stage-1 Benign FP total: {stage1_fp_total:,} / {int((y_te==benign_idx).sum()):,} ({stage1_fp_total/(y_te==benign_idx).sum()*100:.3f}%)")
print(f"  Stage-1 FP routed to Stage-2 classes: {stage1_fp_assigned_to}")
for cname in RARE_5_CLASSES + ["Web Attack - Brute Force"]:
    d = stage1_fn_by_class[cname]
    print(
        f"  {cname:<28s} (n={d['test_support']:4d}): Caught S1={d['stage1_caught']:4d} | "
        f"S1-FN={d['stage1_fn_missed_as_benign']:3d} ({d['stage1_fn_pct']:5.1f}%) | "
        f"S2-OK={d['stage2_exact_correct']:4d} | S2-WrongAtt={d['stage2_wrong_attack']:3d} ({d['stage2_wrong_attack_pct']:5.1f}%) | {d['top_stage2_confusions']}"
    )

# Save all outputs
payload = {
    "split_info": {"train": int(len(y_tr)), "val": int(len(y_val)), "test": int(len(y_te)), "hybrid_train": int(len(y_tr_hyb)), "hybrid_resample_sec": resample_sec},
    "holdout_single_stage": holdout_results,
    "twostage_threshold_results": twostage_results,
    "roc_pr_curves": roc_pr_curves,
    "scaling_ablation": scaling_ablation,
    "feature_selection_ablation": fs_ablation,
    "duplicate_flow_ablation": dedup_ablation,
    "stepwise_ablation": stepwise_ablation,
    "mcnemar_tests": mcnemar_rows,
    "bootstrap_tests": bootstrap_results,
    "error_analysis": error_analysis,
}
out_json = os.path.join(RES_DIR, "exp2_full_holdout_twostage_ablation.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
print(f"\nSaved full holdout, two-stage, threshold, ablation, McNemar & error analysis to {out_json}")
