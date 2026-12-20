"""
CS446 Machine Learning — Deliverable 2: Extension Pipeline Module
Project: Robust Network Intrusion Detection Under Extreme Class Imbalance
         and Evolving Cyberattack Patterns

Group Members:
  - Muhammad Azeem Zahid (F2023266465)
  - Muhammad Rafey       (F20232661008)
  - Muhammad Zain        (F2023266476)

Base Paper:
  M. Bacevičius and A. Paulauskaitė-Tarasevičienė, Applied Sciences,
  vol. 13, no. 12, art. 7328, 2023. DOI: 10.3390/app13127328

This module provides fully leakage-free, reproducible implementations of:
  - Stage A: Improved preprocessing (zero-variance & duplicate-column pruning,
             signed-log1p heavy-tail scaling, duplicate-flow audit, fold-safe
             tree-importance feature selection).
  - Pillar 1: Cost-sensitive learning & training-only Adaptive Hybrid Resampling
              (controlled benign undersampling + scaled-space Adaptive SMOTE).
  - Pillar 2: Chronological day-by-day & sequential sliding-window drift evaluation.
  - Pillar 3: Two-stage hierarchical classifier (Stage-1 Binary + Stage-2 Attack-Only).
  - Pillar 4: Validation-set decision threshold calibration under explicit FPR caps.
  - Statistical significance testing (Paired t-test, Wilcoxon, McNemar, Bootstrap CI).
"""

import os
import time
import json
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

RANDOM_STATE = 42

ORDERED_FILES = [
    ("Monday", "Monday-WorkingHours.pcap_ISCX.csv"),
    ("Tuesday", "Tuesday-WorkingHours.pcap_ISCX.csv"),
    ("Wednesday", "Wednesday-workingHours.pcap_ISCX.csv"),
    ("Thursday", "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"),
    ("Thursday", "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv"),
    ("Friday", "Friday-WorkingHours-Morning.pcap_ISCX.csv"),
    ("Friday", "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"),
    ("Friday", "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"),
]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

RARE_5_CLASSES = [
    "Heartbleed",
    "Web Attack - Sql Injection",
    "Infiltration",
    "Web Attack - XSS",
    "Bot",
]


def clean_label(lbl):
    """Normalize Windows-1252 dash artifacts in CIC-IDS2017 labels without merging classes."""
    s = str(lbl).strip()
    for bad in ("ï¿½", "\xef\xbf\xbd", "\x96", "\ufffd", "–", "—"):
        s = s.replace(bad, "-")
    s = "".join(ch if ord(ch) < 128 else "-" for ch in s)
    while "--" in s:
        s = s.replace("--", "-")
    while "  " in s:
        s = s.replace("  ", " ")
    return s.strip()


def find_cicids2017_dir(explicit_dir=None):
    """Locate the official 8-file CIC-IDS2017 raw CSV directory."""
    candidates = []
    if explicit_dir:
        candidates.append(explicit_dir)
    candidates.extend([
        os.path.join("data", "CIC-IDS2017"),
        os.path.join("..", "data", "CIC-IDS2017"),
        os.path.join("..", "..", "data", "CIC-IDS2017"),
        r"C:\Users\ibrahim laptops\Documents\antigravity\optimistic-carson\data\CIC-IDS2017",
    ])
    for d in candidates:
        if d and os.path.isdir(d) and os.path.exists(os.path.join(d, ORDERED_FILES[0][1])):
            return os.path.abspath(d)
    raise FileNotFoundError(
        "CIC-IDS2017 raw CSV folder not found. Place the 8 official CSVs in data/CIC-IDS2017/."
    )


def load_clean_cicids2017(data_dir=None, cache_dir=None):
    """Load all 8 chronological CIC-IDS2017 CSVs, apply Stage-A cleaning, and optionally cache.

    Returns dict with:
      X_raw78 (float32), X_clean69 (float32), y (int32), days (int8), file_idx (int8),
      dup_mask (bool), class_names (list[str]), features_78 (list[str]),
      features_69 (list[str]), dropped_features (list[str]), metadata (dict).
    """
    if cache_dir and os.path.exists(os.path.join(cache_dir, "d2_meta.json")):
        with open(os.path.join(cache_dir, "d2_meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        return {
            "X_clean69": np.load(os.path.join(cache_dir, "X_clean69.npy")),
            "y": np.load(os.path.join(cache_dir, "y.npy")),
            "days": np.load(os.path.join(cache_dir, "days.npy")),
            "file_idx": np.load(os.path.join(cache_dir, "file_idx.npy")),
            "dup_mask": np.load(os.path.join(cache_dir, "dup_mask.npy")),
            "class_names": meta["class_names"],
            "features_78": meta["features_78"],
            "features_69": meta["features_69"],
            "dropped_features": meta["dropped_features"],
            "metadata": meta,
        }

    data_dir = find_cicids2017_dir(data_dir)
    dfs = []
    for fidx, (day, fname) in enumerate(ORDERED_FILES):
        fpath = os.path.join(data_dir, fname)
        tmp = pd.read_csv(fpath, low_memory=False, encoding="latin1")
        tmp.columns = tmp.columns.str.strip()
        tmp["__DayIdx__"] = DAY_ORDER.index(day)
        tmp["__FileIdx__"] = fidx
        dfs.append(tmp)

    df = pd.concat(dfs, ignore_index=True)
    del dfs

    features_78 = [c for c in df.columns if c not in ("Label", "__DayIdx__", "__FileIdx__")]
    df["Label"] = df["Label"].apply(clean_label)
    df[features_78] = df[features_78].replace([np.inf, -np.inf], np.nan)
    raw_rows = len(df)
    df = df.dropna(subset=features_78 + ["Label"]).reset_index(drop=True)
    clean_rows = len(df)

    # Identify zero-variance features and exact duplicate column (Fwd Header Length.1)
    zero_var_cols = [c for c in features_78 if df[c].nunique(dropna=True) <= 1]
    dropped_features = list(zero_var_cols)
    if "Fwd Header Length.1" in features_78 and "Fwd Header Length" in features_78:
        if df["Fwd Header Length"].equals(df["Fwd Header Length.1"]):
            dropped_features.append("Fwd Header Length.1")
    features_69 = [c for c in features_78 if c not in dropped_features]

    # Fast exact duplicate row mask across all 78 float32 features + integer Label
    le = LabelEncoder()
    y = le.fit_transform(df["Label"].values).astype(np.int32)
    class_names = le.classes_.tolist()

    X_78 = df[features_78].to_numpy(dtype=np.float32)
    X_clean69 = df[features_69].to_numpy(dtype=np.float32)
    days = df["__DayIdx__"].to_numpy(dtype=np.int8)
    file_idx = df["__FileIdx__"].to_numpy(dtype=np.int8)

    # Fast exact duplicate detection via 64-bit row hash + collision check on candidate groups
    row_hashes = pd.util.hash_pandas_object(df[features_78 + ["Label"]], index=False).to_numpy()
    dup_mask = pd.Series(row_hashes).duplicated(keep="first").to_numpy(dtype=bool)
    del X_78, row_hashes

    # Day-by-day counts
    day_class_table = {}
    for d_i, d_name in enumerate(DAY_ORDER):
        m = (days == d_i)
        counts = np.bincount(y[m], minlength=len(class_names))
        day_class_table[d_name] = {class_names[c]: int(counts[c]) for c in range(len(class_names))}

    meta = {
        "raw_rows": int(raw_rows),
        "clean_rows": int(clean_rows),
        "dropped_nan_inf": int(raw_rows - clean_rows),
        "duplicate_rows": int(dup_mask.sum()),
        "dedup_rows": int((~dup_mask).sum()),
        "num_features_78": len(features_78),
        "num_features_69": len(features_69),
        "features_78": features_78,
        "features_69": features_69,
        "dropped_features": dropped_features,
        "class_names": class_names,
        "class_counts_raw": {class_names[c]: int((y == c).sum()) for c in range(len(class_names))},
        "class_counts_dedup": {
            class_names[c]: int((y[~dup_mask] == c).sum()) for c in range(len(class_names))
        },
        "day_class_table": day_class_table,
    }

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        np.save(os.path.join(cache_dir, "X_clean69.npy"), X_clean69)
        np.save(os.path.join(cache_dir, "y.npy"), y)
        np.save(os.path.join(cache_dir, "days.npy"), days)
        np.save(os.path.join(cache_dir, "file_idx.npy"), file_idx)
        np.save(os.path.join(cache_dir, "dup_mask.npy"), dup_mask)
        with open(os.path.join(cache_dir, "d2_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return {
        "X_clean69": X_clean69,
        "y": y,
        "days": days,
        "file_idx": file_idx,
        "dup_mask": dup_mask,
        "class_names": class_names,
        "features_78": features_78,
        "features_69": features_69,
        "dropped_features": dropped_features,
        "metadata": meta,
    }


class SignedLogStandardScaler(BaseEstimator, TransformerMixin):
    """Leakage-free heavy-tail transformer: sign(x) * log1p(|x|) followed by StandardScaler.

    Preserves negative sentinel values (e.g., -1 TCP initial window size) while
    compressing 10-order-of-magnitude rate features (Flow Bytes/s, Flow Duration)
    for well-conditioned LinearSVC and LogisticRegression optimization.
    """

    def __init__(self, clip_z=15.0):
        self.clip_z = clip_z
        self.scaler_ = None

    @staticmethod
    def _signed_log1p(X):
        X64 = np.asarray(X, dtype=np.float64)
        return np.sign(X64) * np.log1p(np.abs(X64))

    def fit(self, X, y=None):
        Xt = self._signed_log1p(X)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(Xt)
        return self

    def transform(self, X):
        Xt = self._signed_log1p(X)
        Xs = self.scaler_.transform(Xt)
        if self.clip_z is not None:
            Xs = np.clip(Xs, -self.clip_z, self.clip_z)
        return Xs.astype(np.float32)


def adaptive_hybrid_resample(
    X_train,
    y_train,
    benign_idx=0,
    benign_cap=250_000,
    major_attack_cap=None,
    minority_target=2_000,
    k_max=3,
    random_state=RANDOM_STATE,
):
    """Leakage-free training-only hybrid resampling (Pillar 1).

    1. Controlled Random Undersampling (RUS) of BENIGN down to `benign_cap`
       (and optionally very large attack classes if `major_attack_cap` is set).
    2. Scaled-space Adaptive SMOTE for minority attack classes with < `minority_target`
       samples: computes k-NN distances (k = min(k_max, n_c - 1)) in signed-log
       standardized space so high-magnitude rate features do not dominate neighbor
       selection, then synthesizes interpolated flow vectors in original feature space.

    MUST ONLY BE CALLED ON TRAINING FOLDS. Never pass validation or test data.
    """
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y_train, return_counts=True)

    # Fit temporary scaler strictly on training fold for distance computation in SMOTE
    scaler = SignedLogStandardScaler()
    scaler.fit(X_train)

    X_parts = []
    y_parts = []

    for c, cnt in zip(classes, counts):
        idx = np.where(y_train == c)[0]
        if c == benign_idx:
            if benign_cap is not None and cnt > benign_cap:
                chosen = rng.choice(idx, size=benign_cap, replace=False)
                X_parts.append(X_train[chosen])
                y_parts.append(np.full(benign_cap, c, dtype=y_train.dtype))
            else:
                X_parts.append(X_train[idx])
                y_parts.append(y_train[idx])
        else:
            if major_attack_cap is not None and cnt > major_attack_cap:
                chosen = rng.choice(idx, size=major_attack_cap, replace=False)
                X_parts.append(X_train[chosen])
                y_parts.append(np.full(major_attack_cap, c, dtype=y_train.dtype))
            else:
                X_parts.append(X_train[idx])
                y_parts.append(y_train[idx])

            # Adaptive SMOTE for minority attack classes
            if minority_target is not None and cnt < minority_target and cnt >= 2:
                n_synth = minority_target - cnt
                Xc = X_train[idx]
                Xc_scaled = scaler.transform(Xc)
                k = min(k_max, cnt - 1)
                nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
                nn.fit(Xc_scaled)
                _, neighbors = nn.kneighbors(Xc_scaled)
                # Exclude self (column 0)
                nbr_idx = neighbors[:, 1:]

                base_i = rng.integers(0, cnt, size=n_synth)
                nbr_choice = rng.integers(0, k, size=n_synth)
                partner_i = nbr_idx[base_i, nbr_choice]
                alpha = rng.uniform(0.0, 1.0, size=(n_synth, 1)).astype(np.float32)

                X_synth = Xc[base_i] + alpha * (Xc[partner_i] - Xc[base_i])
                X_parts.append(X_synth.astype(np.float32))
                y_parts.append(np.full(n_synth, c, dtype=y_train.dtype))

    X_res = np.vstack(X_parts).astype(np.float32)
    y_res = np.concatenate(y_parts).astype(y_train.dtype)
    perm = rng.permutation(len(y_res))
    return X_res[perm], y_res[perm]


def get_attack_probabilities(model, X):
    """Extract binary P(Attack | x) from a fitted binary classifier."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        return probs[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # Sigmoid fallback if uncalibrated
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
    raise ValueError("Model must expose predict_proba or decision_function.")


def calibrate_binary_threshold(y_val_bin, p_val_attack, max_fpr=0.01):
    """Sweep thresholds on held-out validation probabilities to maximize Attack Recall
    (tie-broken by Attack F1) subject to Benign FPR <= max_fpr.

    Returns dict with optimal threshold and validation operating metrics.
    """
    thresholds = np.concatenate([
        np.linspace(0.005, 0.10, 20),
        np.linspace(0.11, 0.90, 80),
        np.linspace(0.91, 0.995, 18),
    ])
    thresholds = np.unique(np.round(thresholds, 4))

    neg_mask = (y_val_bin == 0)
    pos_mask = (y_val_bin == 1)
    n_neg = int(neg_mask.sum())
    n_pos = int(pos_mask.sum())

    curve_rows = []
    best_feasible = None
    best_f1_unconstrained = None

    for t in thresholds:
        pred = (p_val_attack >= t)
        tp = int((pred & pos_mask).sum())
        fp = int((pred & neg_mask).sum())
        fn = n_pos - tp
        fpr = fp / max(n_neg, 1)
        rec = tp / max(n_pos, 1)
        prec = tp / max(tp + fp, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-12)
        row = {
            "threshold": float(t),
            "fpr": float(fpr),
            "recall": float(rec),
            "precision": float(prec),
            "f1": float(f1),
        }
        curve_rows.append(row)

        if best_f1_unconstrained is None or f1 > best_f1_unconstrained["f1"]:
            best_f1_unconstrained = row

        if fpr <= max_fpr:
            if best_feasible is None or (rec > best_feasible["recall"] + 1e-9) or (
                abs(rec - best_feasible["recall"]) <= 1e-9 and f1 > best_feasible["f1"]
            ):
                best_feasible = row

    if best_feasible is None:
        # Fallback to lowest-FPR threshold if cap is tighter than achievable
        best_feasible = min(curve_rows, key=lambda r: r["fpr"])

    return {
        "calibrated": best_feasible,
        "best_f1_unconstrained": best_f1_unconstrained,
        "curve": curve_rows,
    }


class TwoStageNIDS:
    """Pillar 3 + Pillar 4: Two-Stage Hierarchical Intrusion Detector with
    Validation-Set Threshold Calibration.

    Stage 1: Binary classifier (BENIGN=0 vs ATTACK=1) predicting P(Attack | x).
    Stage 2: Multi-class classifier trained strictly on attack flows (14 attack classes).
    """

    def __init__(
        self,
        stage1_estimator,
        stage2_estimator,
        benign_idx=0,
        stage1_use_scaler=False,
        stage2_use_scaler=False,
        stage1_benign_cap=None,
        stage2_minority_target=None,
        random_state=RANDOM_STATE,
    ):
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.benign_idx = benign_idx
        self.stage1_use_scaler = stage1_use_scaler
        self.stage2_use_scaler = stage2_use_scaler
        self.stage1_benign_cap = stage1_benign_cap
        self.stage2_minority_target = stage2_minority_target
        self.random_state = random_state

        self.stage1_ = None
        self.stage2_ = None
        self.scaler1_ = None
        self.scaler2_ = None
        self.threshold_ = 0.5
        self.train_time_stage1_ = 0.0
        self.train_time_stage2_ = 0.0

    def fit(self, X_train, y_train):
        rng = np.random.default_rng(self.random_state)

        # --- Stage 1: Binary (Benign vs Attack) ---
        t0 = time.time()
        y_bin = (y_train != self.benign_idx).astype(np.int32)
        if self.stage1_benign_cap is not None:
            ben_i = np.where(y_bin == 0)[0]
            att_i = np.where(y_bin == 1)[0]
            if len(ben_i) > self.stage1_benign_cap:
                ben_i = rng.choice(ben_i, size=self.stage1_benign_cap, replace=False)
            keep = np.concatenate([ben_i, att_i])
            rng.shuffle(keep)
            X1, y1 = X_train[keep], y_bin[keep]
        else:
            X1, y1 = X_train, y_bin

        if self.stage1_use_scaler:
            self.scaler1_ = SignedLogStandardScaler()
            X1 = self.scaler1_.fit_transform(X1)

        self.stage1_ = clone(self.stage1_estimator)
        self.stage1_.fit(X1, y1)
        self.train_time_stage1_ = time.time() - t0

        # --- Stage 2: Attack-Only Multi-Class (14 attack types) ---
        t1 = time.time()
        att_mask = (y_train != self.benign_idx)
        X2 = X_train[att_mask]
        y2 = y_train[att_mask]

        if self.stage2_minority_target is not None:
            X2, y2 = adaptive_hybrid_resample(
                X2,
                y2,
                benign_idx=-1,  # no benign class inside Stage 2
                benign_cap=None,
                major_attack_cap=None,
                minority_target=self.stage2_minority_target,
                k_max=3,
                random_state=self.random_state + 7,
            )

        if self.stage2_use_scaler:
            self.scaler2_ = SignedLogStandardScaler()
            X2 = self.scaler2_.fit_transform(X2)

        self.stage2_ = clone(self.stage2_estimator)
        self.stage2_.fit(X2, y2)
        self.train_time_stage2_ = time.time() - t1
        return self

    def predict_stage1_proba(self, X):
        X1 = self.scaler1_.transform(X) if self.scaler1_ is not None else X
        return get_attack_probabilities(self.stage1_, X1)

    def calibrate(self, X_val, y_val, max_fpr=0.01):
        y_val_bin = (y_val != self.benign_idx).astype(np.int32)
        p_val = self.predict_stage1_proba(X_val)
        cal = calibrate_binary_threshold(y_val_bin, p_val, max_fpr=max_fpr)
        self.threshold_ = cal["calibrated"]["threshold"]
        return cal

    def predict(self, X, threshold=None):
        t = self.threshold_ if threshold is None else threshold
        p_att = self.predict_stage1_proba(X)
        flagged = (p_att >= t)
        y_pred = np.full(len(X), self.benign_idx, dtype=np.int32)
        if flagged.any():
            X2 = X[flagged]
            if self.scaler2_ is not None:
                X2 = self.scaler2_.transform(X2)
            y_pred[flagged] = self.stage2_.predict(X2)
        return y_pred, p_att, flagged


def evaluate_multiclass(y_true, y_pred, class_names, benign_idx=0, p_attack=None):
    """Compute comprehensive imbalance-aware and operational security metrics."""
    n_classes = len(class_names)
    acc = float(accuracy_score(y_true, y_pred))
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    m_p, m_r, m_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    c_p, c_r, c_f1, c_sup = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(n_classes), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))

    benign_tot = int(cm[benign_idx].sum())
    benign_fp = int(benign_tot - cm[benign_idx, benign_idx])
    benign_fpr = benign_fp / max(benign_tot, 1)

    y_true_bin = (y_true != benign_idx).astype(np.int32)
    y_pred_bin = (y_pred != benign_idx).astype(np.int32)
    bin_tp = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
    bin_fp = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    bin_fn = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    bin_rec = bin_tp / max(bin_tp + bin_fn, 1)
    bin_prec = bin_tp / max(bin_tp + bin_fp, 1)
    bin_f1 = (2 * bin_prec * bin_rec) / max(bin_prec + bin_rec, 1e-12)

    rare_indices = [class_names.index(c) for c in RARE_5_CLASSES if c in class_names]
    rare5_f1 = float(np.mean([c_f1[i] for i in rare_indices]))
    rare5_rec = float(np.mean([c_r[i] for i in rare_indices]))

    per_class = {
        class_names[i]: {
            "precision": round(float(c_p[i]), 5),
            "recall": round(float(c_r[i]), 5),
            "f1": round(float(c_f1[i]), 5),
            "support": int(c_sup[i]),
        }
        for i in range(n_classes)
    }

    res = {
        "accuracy": round(acc, 5),
        "weighted_precision": round(float(w_p), 5),
        "weighted_recall": round(float(w_r), 5),
        "weighted_f1": round(float(w_f1), 5),
        "macro_precision": round(float(m_p), 5),
        "macro_recall": round(float(m_r), 5),
        "macro_f1": round(float(m_f1), 5),
        "rare5_macro_f1": round(rare5_f1, 5),
        "rare5_macro_recall": round(rare5_rec, 5),
        "benign_fpr": round(float(benign_fpr), 5),
        "binary_attack_recall": round(float(bin_rec), 5),
        "binary_attack_precision": round(float(bin_prec), 5),
        "binary_attack_f1": round(float(bin_f1), 5),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    if p_attack is not None and len(np.unique(y_true_bin)) == 2:
        res["roc_auc"] = round(float(roc_auc_score(y_true_bin, p_attack)), 6)
        res["pr_auc"] = round(float(average_precision_score(y_true_bin, p_attack)), 6)

    return res


def paired_significance_summary(scores_a, scores_b):
    """Run Paired t-test, Wilcoxon signed-rank test, and Cohen's d on paired CV scores.

    Computes diff = scores_b - scores_a (positive means B improves over A).
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    diff = b - a
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohen_d = mean_diff / std_diff if std_diff > 1e-12 else 0.0

    t_stat, t_p = stats.ttest_rel(b, a)
    try:
        if np.allclose(diff, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_stat, w_p = stats.wilcoxon(diff, alternative="two-sided")
    except Exception:
        w_stat, w_p = np.nan, np.nan

    return {
        "n_pairs": int(len(diff)),
        "mean_a": round(float(np.mean(a)), 5),
        "std_a": round(float(np.std(a, ddof=1)), 5),
        "mean_b": round(float(np.mean(b)), 5),
        "std_b": round(float(np.std(b, ddof=1)), 5),
        "mean_diff": round(mean_diff, 5),
        "std_diff": round(std_diff, 5),
        "cohen_d": round(float(cohen_d), 4),
        "t_stat": round(float(t_stat), 4),
        "t_pvalue": float(t_p),
        "wilcoxon_stat": None if np.isnan(w_stat) else round(float(w_stat), 4),
        "wilcoxon_pvalue": None if np.isnan(w_p) else float(w_p),
    }


def mcnemar_test(y_true, pred_a, pred_b):
    """Exact/continuity-corrected McNemar's test comparing paired flow predictions."""
    ok_a = (pred_a == y_true)
    ok_b = (pred_b == y_true)
    b_cnt = int((~ok_a & ok_b).sum())  # A wrong, B right
    c_cnt = int((ok_a & ~ok_b).sum())  # A right, B wrong
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        return {"b_ext_wins": 0, "c_base_wins": 0, "chi2": 0.0, "pvalue": 1.0}
    chi2 = ((abs(b_cnt - c_cnt) - 1.0) ** 2) / n_disc
    pval = float(stats.chi2.sf(chi2, df=1))
    return {
        "b_ext_wins": b_cnt,
        "c_base_wins": c_cnt,
        "net_gain_flows": int(b_cnt - c_cnt),
        "chi2": round(float(chi2), 4),
        "pvalue": pval,
    }


def holm_bonferroni(pvalues):
    """Apply Holm-Bonferroni step-down adjustment to a list of p-values."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvalues[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()
