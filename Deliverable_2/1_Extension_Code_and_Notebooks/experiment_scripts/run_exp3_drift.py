"""
Deliverable 2 — Experiment 4 (Pillar 2): Chronological Concept Drift
and Sliding-Window Periodic Retraining Evaluation.

Implements Dual Chronological Evaluation on CIC-IDS2017 (zero temporal leakage):
  - Protocol A: Cross-Day Forward Evaluation (Mon+Tue -> Wed -> Thu -> Fri)
                comparing Static Early Model, Daily Past-Window Retraining, and
                Early-Triage Adaptive Sliding Window (first 20% -> strictly future 80%).
  - Protocol B: 16-Window Sequential Chronological Stream (4 ordered time chunks per
                attack day Tue-Fri) comparing Static Model vs. Sliding-Window (W=3)
                Periodic Retraining vs. Cost-Sensitive Sliding-Window Retraining
                across DT, RF, LinearSVM, and LR.
"""
import os, sys, time, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2")
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsRestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    precision_recall_fscore_support,
)
from extension_pipeline import (
    load_clean_cicids2017,
    SignedLogStandardScaler,
    get_attack_probabilities,
    paired_significance_summary,
    DAY_ORDER,
    RANDOM_STATE,
)

CACHE_DIR = r"C:\Users\ibrahim laptops\Documents\antigravity\optimistic-carson\scratch_d2\cache"
RES_DIR = r"C:\Users\ibrahim laptops\Desktop\ml project\ML_Semester_Project_Deliverable_2\results"
os.makedirs(RES_DIR, exist_ok=True)

data = load_clean_cicids2017(cache_dir=CACHE_DIR)
X = data["X_clean69"]
y = data["y"]
days = data["days"]
class_names = data["class_names"]
benign_idx = class_names.index("BENIGN")
y_bin = (y != benign_idx).astype(np.int32)

print(f"Loaded Stage-A cache for Concept Drift experiments: {X.shape}")


def cap_training_window(X_tr, y_tr, max_rows=180_000, random_state=RANDOM_STATE):
    """Bound training window size via stratified sampling on majority classes only,
    always preserving 100% of minority classes (< 5,000 samples) for fast, constant-time
    periodic retraining."""
    if len(y_tr) <= max_rows:
        return X_tr, y_tr
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_tr, return_counts=True)
    keep = []
    # First keep all small classes intact
    small_total = sum(cnt for cnt in counts if cnt <= 5_000)
    rem_budget = max(50_000, max_rows - small_total)
    large_total = sum(cnt for cnt in counts if cnt > 5_000)
    for c, cnt in zip(classes, counts):
        idx = np.where(y_tr == c)[0]
        if cnt <= 5_000:
            keep.append(idx)
        else:
            n_take = max(5_000, int(round(rem_budget * (cnt / max(large_total, 1)))))
            n_take = min(cnt, n_take)
            keep.append(rng.choice(idx, size=n_take, replace=False))
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return X_tr[keep], y_tr[keep]


def make_model(family, weighted=True, binary=True):
    cw = "balanced" if weighted else None
    if family == "DT":
        return DecisionTreeClassifier(criterion="entropy", max_depth=22, class_weight=cw, random_state=RANDOM_STATE), False
    elif family == "RF":
        return RandomForestClassifier(
            n_estimators=80,
            criterion="entropy",
            max_depth=24,
            max_features="sqrt",
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ), False
    elif family == "LinearSVM":
        base = LinearSVC(C=1.0, dual=False, max_iter=60, tol=2e-2, class_weight=cw, random_state=RANDOM_STATE)
        if binary:
            return CalibratedClassifierCV(base, method="sigmoid", cv=2), True
        return OneVsRestClassifier(base, n_jobs=-1), True
    elif family == "LR":
        return LogisticRegression(C=1.0, solver="lbfgs", max_iter=100, class_weight=cw, random_state=RANDOM_STATE), True
    raise ValueError(family)


def eval_binary(y_true_b, y_pred_b, p_att=None):
    neg = (y_true_b == 0)
    pos = (y_true_b == 1)
    fpr = float((y_pred_b[neg] == 1).mean()) if neg.any() else 0.0
    rec = float((y_pred_b[pos] == 1).mean()) if pos.any() else 0.0
    prec = float(precision_score(y_true_b, y_pred_b, zero_division=0))
    f1 = float(f1_score(y_true_b, y_pred_b, zero_division=0))
    auc = float(roc_auc_score(y_true_b, p_att)) if (p_att is not None and neg.any() and pos.any()) else None
    return {
        "binary_f1": round(f1, 5),
        "attack_recall": round(rec, 5),
        "attack_precision": round(prec, 5),
        "benign_fpr": round(fpr, 5),
        "roc_auc": None if auc is None else round(auc, 5),
    }


# ==============================================================================
# PROTOCOL A: CHRONOLOGICAL CROSS-DAY FORWARD EVALUATION (MON+TUE -> WED/THU/FRI)
# ==============================================================================
print("\n" + "=" * 72)
print("PROTOCOL A: CHRONOLOGICAL CROSS-DAY FORWARD DRIFT EVALUATION")
print("=" * 72)

proto_a_rows = []
day_indices = {d: np.where(days == i)[0] for i, d in enumerate(DAY_ORDER)}

# Prepare Mon+Tue initial training set
mon_tue_idx = np.concatenate([day_indices["Monday"], day_indices["Tuesday"]])
X_mt_tr, y_mt_tr = cap_training_window(X[mon_tue_idx], y_bin[mon_tue_idx], max_rows=180_000, random_state=42)

for family in ["DT", "RF", "LinearSVM", "LR"]:
    print(f"\n--- Protocol A | Model: {family} ---")
    # 1) Static Early Model trained ONLY on Mon+Tue
    clf_static, use_sc = make_model(family, weighted=True, binary=True)
    sc_static = SignedLogStandardScaler().fit(X_mt_tr) if use_sc else None
    t0 = time.time()
    clf_static.fit(sc_static.transform(X_mt_tr) if use_sc else X_mt_tr, y_mt_tr)
    static_fit_s = round(time.time() - t0, 2)

    for test_day_i, test_day in [(2, "Wednesday"), (3, "Thursday"), (4, "Friday")]:
        d_idx = day_indices[test_day]
        # Strict chronological split of test day: first 20% early shift, last 80% future shift
        split_pt = int(len(d_idx) * 0.20)
        early_idx = d_idx[:split_pt]
        future_idx = d_idx[split_pt:]

        X_fut = X[future_idx]
        y_fut = y_bin[future_idx]

        # (i) Static Early (Mon+Tue only) evaluated on strictly future 80% of test_day
        Xf_s = sc_static.transform(X_fut) if use_sc else X_fut
        p_s = get_attack_probabilities(clf_static, Xf_s)
        pred_s = (p_s >= 0.5).astype(np.int32)
        m_s = eval_binary(y_fut, pred_s, p_s)
        proto_a_rows.append({
            "model": family, "test_day": test_day, "strategy": "Static (Mon-Tue Only)",
            "train_sec": static_fit_s, **m_s
        })

        # (ii) Past-Days Expanding (all days < test_day, 0% test-day labels)
        past_idx = np.concatenate([day_indices[DAY_ORDER[k]] for k in range(test_day_i)])
        Xp_tr, yp_tr = cap_training_window(X[past_idx], y_bin[past_idx], max_rows=180_000, random_state=42 + test_day_i)
        clf_past, _ = make_model(family, weighted=True, binary=True)
        sc_past = SignedLogStandardScaler().fit(Xp_tr) if use_sc else None
        t1 = time.time()
        clf_past.fit(sc_past.transform(Xp_tr) if use_sc else Xp_tr, yp_tr)
        past_fit_s = round(time.time() - t1, 2)
        Xf_p = sc_past.transform(X_fut) if use_sc else X_fut
        p_p = get_attack_probabilities(clf_past, Xf_p)
        pred_p = (p_p >= 0.5).astype(np.int32)
        m_p = eval_binary(y_fut, pred_p, p_p)
        proto_a_rows.append({
            "model": family, "test_day": test_day, "strategy": "Past-Days Only (Zero-Day)",
            "train_sec": past_fit_s, **m_p
        })

        # (iii) Sliding-Window Adaptive Retraining (Previous Day + First 20% Triaged Shift -> Future 80%)
        prev_day_idx = day_indices[DAY_ORDER[test_day_i - 1]]
        sw_idx = np.concatenate([prev_day_idx, early_idx])
        Xsw_tr, ysw_tr = cap_training_window(X[sw_idx], y_bin[sw_idx], max_rows=180_000, random_state=100 + test_day_i)
        clf_sw, _ = make_model(family, weighted=True, binary=True)
        sc_sw = SignedLogStandardScaler().fit(Xsw_tr) if use_sc else None
        t2 = time.time()
        clf_sw.fit(sc_sw.transform(Xsw_tr) if use_sc else Xsw_tr, ysw_tr)
        sw_fit_s = round(time.time() - t2, 2)
        Xf_sw = sc_sw.transform(X_fut) if use_sc else X_fut
        p_sw = get_attack_probabilities(clf_sw, Xf_sw)
        pred_sw = (p_sw >= 0.5).astype(np.int32)
        m_sw = eval_binary(y_fut, pred_sw, p_sw)
        proto_a_rows.append({
            "model": family, "test_day": test_day, "strategy": "Sliding-Window Retrained (Early-Shift Adapted)",
            "train_sec": sw_fit_s, **m_sw
        })

        print(
            f"  {test_day:<10s} | Static F1={m_s['binary_f1']:.4f} (Rec={m_s['attack_recall']:.4f}, FPR={m_s['benign_fpr']:.4f}) | "
            f"Past-Only F1={m_p['binary_f1']:.4f} | "
            f"SlidingWin F1={m_sw['binary_f1']:.4f} (Rec={m_sw['attack_recall']:.4f}, FPR={m_sw['benign_fpr']:.4f})"
        )


# ==============================================================================
# PROTOCOL B: 16-WINDOW SEQUENTIAL CHRONOLOGICAL STREAM (TUE-FRI)
# ==============================================================================
print("\n" + "=" * 72)
print("PROTOCOL B: 16-WINDOW SEQUENTIAL CHRONOLOGICAL STREAM (STATIC vs SLIDING W=3)")
print("=" * 72)

# Build 16 strictly chronological windows across Tue, Wed, Thu, Fri (4 ordered chunks per day)
# Preserve original sequential order within each day's CSVs.
windows = []
for d_name in ["Tuesday", "Wednesday", "Thursday", "Friday"]:
    idx_d = day_indices[d_name]
    chunks = np.array_split(idx_d, 4)
    for ch_i, ch_idx in enumerate(chunks, start=1):
        att_cnt = int((y[ch_idx] != benign_idx).sum())
        windows.append({
            "window_id": len(windows) + 1,
            "label": f"{d_name[:3]}-W{ch_i}",
            "day": d_name,
            "indices": ch_idx,
            "n_rows": int(len(ch_idx)),
            "n_attacks": att_cnt,
            "active_classes": [class_names[c] for c in np.unique(y[ch_idx])],
        })

for w in windows:
    print(f"  Win {w['window_id']:2d} ({w['label']}): {w['n_rows']:7,d} flows | {w['n_attacks']:7,d} attacks | classes={len(w['active_classes'])}")

# Initial static historical training pool: Monday (Benign) + Window 1 (Tue-W1) + Window 2 (Tue-W2)
# Evaluate on Windows 3..16 (14 sequential future chronological windows)
init_static_idx = np.concatenate([day_indices["Monday"], windows[0]["indices"], windows[1]["indices"]])
X_init_tr, y_init_tr = cap_training_window(X[init_static_idx], y[init_static_idx], max_rows=150_000, random_state=42)
y_init_bin = (y_init_tr != benign_idx).astype(np.int32)

proto_b_rows = []
proto_b_sig = {}

for family in ["DT", "RF", "LinearSVM", "LR"]:
    print(f"\n--- Protocol B | Model: {family} ---")
    # Fit Static Historical Multi-Class model once
    clf_st, use_sc = make_model(family, weighted=True, binary=False)
    sc_st = SignedLogStandardScaler().fit(X_init_tr) if use_sc else None
    t0 = time.time()
    clf_st.fit(sc_st.transform(X_init_tr) if use_sc else X_init_tr, y_init_tr)
    st_fit_s = round(time.time() - t0, 2)

    st_f1s, sw_unw_f1s, sw_wt_f1s = [], [], []
    st_mf1s, sw_wt_mf1s = [], []

    for t_pos in range(2, len(windows)):  # Windows 3..16 (14 chronological windows)
        w_cur = windows[t_pos]
        X_te = X[w_cur["indices"]]
        y_te = y[w_cur["indices"]]
        y_te_bin = (y_te != benign_idx).astype(np.int32)
        present_cls = np.unique(y_te)

        # Sliding window W=3 strictly before t_pos (plus small Monday benign anchor if needed)
        prev_start = max(0, t_pos - 3)
        sw_indices = np.concatenate([windows[k]["indices"] for k in range(prev_start, t_pos)])
        X_sw_tr, y_sw_tr = cap_training_window(X[sw_indices], y[sw_indices], max_rows=150_000, random_state=42 + t_pos)

        # 1) Static Historical
        t_inf0 = time.time()
        pred_st = clf_st.predict(sc_st.transform(X_te) if use_sc else X_te)
        inf_st = round(time.time() - t_inf0, 3)
        m_st_bin = eval_binary(y_te_bin, (pred_st != benign_idx).astype(np.int32))
        _, _, c_f1_st, _ = precision_recall_fscore_support(y_te, pred_st, labels=present_cls, average=None, zero_division=0)
        act_mf1_st = round(float(np.mean(c_f1_st)), 5)

        # 2) Sliding-Window Unweighted (W=3)
        clf_sw_u, _ = make_model(family, weighted=False, binary=False)
        sc_sw_u = SignedLogStandardScaler().fit(X_sw_tr) if use_sc else None
        t_tr_u = time.time()
        clf_sw_u.fit(sc_sw_u.transform(X_sw_tr) if use_sc else X_sw_tr, y_sw_tr)
        fit_u = round(time.time() - t_tr_u, 2)
        pred_sw_u = clf_sw_u.predict(sc_sw_u.transform(X_te) if use_sc else X_te)
        m_sw_u_bin = eval_binary(y_te_bin, (pred_sw_u != benign_idx).astype(np.int32))
        _, _, c_f1_u, _ = precision_recall_fscore_support(y_te, pred_sw_u, labels=present_cls, average=None, zero_division=0)
        act_mf1_u = round(float(np.mean(c_f1_u)), 5)

        # 3) Cost-Sensitive Sliding-Window (W=3, Pillar 1 + Pillar 2)
        clf_sw_w, _ = make_model(family, weighted=True, binary=False)
        sc_sw_w = sc_sw_u  # identical X_sw_tr
        t_tr_w = time.time()
        clf_sw_w.fit(sc_sw_w.transform(X_sw_tr) if use_sc else X_sw_tr, y_sw_tr)
        fit_w = round(time.time() - t_tr_w, 2)
        t_inf_w = time.time()
        pred_sw_w = clf_sw_w.predict(sc_sw_w.transform(X_te) if use_sc else X_te)
        inf_w = round(time.time() - t_inf_w, 3)
        m_sw_w_bin = eval_binary(y_te_bin, (pred_sw_w != benign_idx).astype(np.int32))
        _, _, c_f1_w, _ = precision_recall_fscore_support(y_te, pred_sw_w, labels=present_cls, average=None, zero_division=0)
        act_mf1_w = round(float(np.mean(c_f1_w)), 5)

        for strat_name, m_b, amf1, tr_s, inf_s in [
            ("Static Historical", m_st_bin, act_mf1_st, st_fit_s, inf_st),
            ("Sliding-Window (W=3, Unweighted)", m_sw_u_bin, act_mf1_u, fit_u, inf_w),
            ("Sliding-Window (W=3, Cost-Sensitive)", m_sw_w_bin, act_mf1_w, fit_w, inf_w),
        ]:
            proto_b_rows.append({
                "model": family,
                "window_id": w_cur["window_id"],
                "window_label": w_cur["label"],
                "day": w_cur["day"],
                "n_rows": w_cur["n_rows"],
                "n_attacks": w_cur["n_attacks"],
                "strategy": strat_name,
                "binary_f1": m_b["binary_f1"],
                "attack_recall": m_b["attack_recall"],
                "benign_fpr": m_b["benign_fpr"],
                "active_macro_f1": amf1,
                "retrain_sec": tr_s,
                "infer_sec": inf_s,
            })

        # Track windows that contain actual attacks for paired drift significance test
        if w_cur["n_attacks"] > 0:
            st_f1s.append(m_st_bin["binary_f1"])
            sw_unw_f1s.append(m_sw_u_bin["binary_f1"])
            sw_wt_f1s.append(m_sw_w_bin["binary_f1"])
            st_mf1s.append(act_mf1_st)
            sw_wt_mf1s.append(act_mf1_w)

        print(
            f"  {w_cur['label']:<7s} (att={w_cur['n_attacks']:6,d}) | "
            f"Static BinF1={m_st_bin['binary_f1']:.4f} / ActMF1={act_mf1_st:.4f} | "
            f"SW-Unw BinF1={m_sw_u_bin['binary_f1']:.4f} / ActMF1={act_mf1_u:.4f} | "
            f"SW-CS BinF1={m_sw_w_bin['binary_f1']:.4f} / ActMF1={act_mf1_w:.4f} ({fit_w:.1f}s)"
        )

    proto_b_sig[family] = {
        "binary_f1_static_vs_sw_cs": paired_significance_summary(st_f1s, sw_wt_f1s),
        "binary_f1_static_vs_sw_unw": paired_significance_summary(st_f1s, sw_unw_f1s),
        "active_macro_f1_static_vs_sw_cs": paired_significance_summary(st_mf1s, sw_wt_mf1s),
    }

out_payload = {
    "protocol_a_cross_day": proto_a_rows,
    "protocol_b_sequential_windows": proto_b_rows,
    "protocol_b_significance": proto_b_sig,
    "window_metadata": [{k: v for k, v in w.items() if k != "indices"} for w in windows],
}
out_json = os.path.join(RES_DIR, "exp4_concept_drift.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(out_payload, f, indent=2)
pd.DataFrame(proto_a_rows).to_csv(os.path.join(RES_DIR, "exp4a_cross_day_drift.csv"), index=False)
pd.DataFrame(proto_b_rows).to_csv(os.path.join(RES_DIR, "exp4b_sliding_window_stream.csv"), index=False)
print(f"\nSaved Concept Drift results to {out_json}")
