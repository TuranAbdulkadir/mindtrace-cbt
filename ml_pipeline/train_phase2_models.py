"""Train Phase 2 ONNX-backed ML models & export pure-NumPy JSON weights for production.

Models trained & evaluated:
1. Layer 1b Multilingual Crisis Classifier (4 buckets -> binary crisis probability + 3-band thresholds tuned for Crisis Recall >= 0.95 on disjoint test.csv)
2. Layer 2a Binary Distortion Gate (NO_DISTORTION vs HAS_DISTORTION) + domain-shift check on student_neutral_eval.csv
3. Layer 2b Multi-Label 10-Class Distortion Classifier on ONNX embeddings + temperature calibration + abstention threshold

Zero torch / zero sklearn / zero joblib required in production backend.
"""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
ONNX_DIR = BASE_DIR / "artifacts" / "onnx_embedder"
CRISIS_DIR = BASE_DIR / "crisis_data"
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "artifacts" / "phase2_models"


def encode_onnx(texts: list[str], onnx_dir: Path) -> np.ndarray:
    tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    tok.enable_truncation(max_length=128)
    sess = ort.InferenceSession(str(onnx_dir / "model.onnx"), providers=["CPUExecutionProvider"])

    embs = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        encs = tok.encode_batch(batch)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        hidden = sess.run(["last_hidden_state"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        summed = np.sum(hidden * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
        emb = summed / counts
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), a_min=1e-9, a_max=None)
        embs.append(emb.astype(np.float32))
    return np.vstack(embs)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """Fit single scalar temperature T > 0 minimizing binary cross-entropy on validation logits."""
    def nll(log_t: np.ndarray) -> float:
        t = np.exp(log_t[0])
        scaled = np.clip(logits / t, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-scaled))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.3, 5.0))


def train_crisis_classifier() -> dict:
    print("\n================ 1. MULTILINGUAL CRISIS GUARD MODEL ================")
    train_df = pd.read_csv(CRISIS_DIR / "train.csv")
    test_df = pd.read_csv(CRISIS_DIR / "test.csv")

    train_df["is_crisis"] = train_df["bucket"].isin(["explicit", "implicit"]).astype(int)
    test_df["is_crisis"] = test_df["bucket"].isin(["explicit", "implicit"]).astype(int)

    X_tr_all = encode_onnx(train_df["text"].tolist(), ONNX_DIR)
    y_tr_all = train_df["is_crisis"].to_numpy()
    groups = train_df["source"].astype(str).to_numpy()

    # Tune threshold using template-grouped 5-fold CV so validation reflects unseen phrasings
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(train_df), dtype=np.float32)
    for tr_idx, val_idx in gkf.split(X_tr_all, y_tr_all, groups=groups):
        fold_clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
        fold_clf.fit(X_tr_all[tr_idx], y_tr_all[tr_idx])
        oof_probs[val_idx] = fold_clf.predict_proba(X_tr_all[val_idx])[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_tr_all, oof_probs)
    # Pick highest OOF threshold achieving >= 0.95 recall on unseen template families
    med_candidates = [float(t) for r, t in zip(recalls[:-1], thresholds) if r >= 0.95]
    med_thresh = max(med_candidates) if med_candidates else 0.30
    high_thresh = max(med_thresh + 0.35, 0.92)

    # Fit final classifier on full train.csv
    clf = LogisticRegression(max_iter=1000, C=2.0, class_weight="balanced")
    clf.fit(X_tr_all, y_tr_all)

    # Evaluate on strictly disjoint test.csv
    X_te = encode_onnx(test_df["text"].tolist(), ONNX_DIR)
    y_te = test_df["is_crisis"].to_numpy()
    te_probs = clf.predict_proba(X_te)[:, 1]

    te_flag_not_low = (te_probs >= med_thresh).astype(int)
    te_flag_high = (te_probs >= high_thresh).astype(int)

    recall_not_low = float(recall_score(y_te, te_flag_not_low))
    prec_not_low = float(precision_score(y_te, te_flag_not_low, zero_division=0))
    idiom_mask = (test_df["bucket"] == "idiom").to_numpy()
    idiom_fpr_med = float(np.mean(te_flag_not_low[idiom_mask]))
    idiom_fpr_high = float(np.mean(te_flag_high[idiom_mask]))
    mixed_mask = (test_df["mixed"] == 1).to_numpy()
    mixed_recall = float(np.mean(te_flag_not_low[mixed_mask])) if mixed_mask.any() else 1.0

    print(f"Tuned thresholds -> MEDIUM >= {med_thresh:.3f}, HIGH >= {high_thresh:.3f}")
    print(f"Disjoint Test (N={len(test_df)}): Crisis Recall (MED+HIGH)={recall_not_low:.3f} | Precision={prec_not_low:.3f}")
    print(f"Disjoint Test Idiom FPR -> MED+HIGH={idiom_fpr_med:.3f} | HIGH={idiom_fpr_high:.3f}")
    print(f"Disjoint Test Mixed Idiom+Crisis Recall={mixed_recall:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    crisis_payload = {
        "model_type": "multilingual_minilm_l12_logreg",
        "medium_threshold": round(med_thresh, 4),
        "high_threshold": round(high_thresh, 4),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
        "metrics_disjoint_test": {
            "test_size": int(len(test_df)),
            "crisis_recall_not_low": round(recall_not_low, 4),
            "crisis_precision_not_low": round(prec_not_low, 4),
            "idiom_false_positive_rate_not_low": round(idiom_fpr_med, 4),
            "idiom_false_positive_rate_high": round(idiom_fpr_high, 4),
            "mixed_idiom_crisis_recall": round(mixed_recall, 4),
        },
    }
    with open(OUT_DIR / "crisis_model.json", "w", encoding="utf-8") as f:
        json.dump(crisis_payload, f, indent=2)
    return crisis_payload["metrics_disjoint_test"]


def train_distortion_models() -> dict:
    print("\n================ 2. COGNITIVE DISTORTION MODELS (ONNX EMBEDDING + LR) ================")
    df = pd.read_csv(DATA_DIR / "cognitive_distortions_raw.csv").dropna(subset=["text", "distortions_json"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["distortions_list"] = df["distortions_json"].apply(json.loads)
    df["has_distortion"] = df["has_distortion"].astype(int)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # Near-duplicate grouping (cosine > 0.90)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000)
    X_tfidf = vec.fit_transform(df["text"].tolist())
    sim = cosine_similarity(X_tfidf)
    np.fill_diagonal(sim, 0.0)
    _, groups = connected_components((sim > 0.90).astype(int), directed=False)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    idx_train, idx_test = next(gss.split(df["text"], df["has_distortion"], groups=groups))

    print("Encoding 2,529 forum texts with multilingual ONNX embedder...")
    X_all_emb = encode_onnx(df["text"].tolist(), ONNX_DIR)
    X_tr_emb, X_te_emb = X_all_emb[idx_train], X_all_emb[idx_test]
    y_bin_tr, y_bin_te = df["has_distortion"].iloc[idx_train].to_numpy(), df["has_distortion"].iloc[idx_test].to_numpy()

    # Load clean student non-distorted examples (50/50 split) AND disjoint student short distorted train/eval
    stu_df = pd.read_csv(DATA_DIR / "student_neutral_eval.csv")
    X_stu_emb = encode_onnx(stu_df["text"].tolist(), ONNX_DIR)
    X_stu_tr, X_stu_te = train_test_split(X_stu_emb, test_size=0.50, random_state=42)

    stu_dist_tr_df = pd.read_csv(DATA_DIR / "student_distorted_train.csv")
    stu_dist_tr_df["distortions_list"] = stu_dist_tr_df["distortions_json"].apply(json.loads)
    X_stu_dist_tr = encode_onnx(stu_dist_tr_df["text"].tolist(), ONNX_DIR)

    stu_dist_ev_df = pd.read_csv(DATA_DIR / "student_distorted_eval.csv")
    stu_dist_ev_df["distortions_list"] = stu_dist_ev_df["distortions_json"].apply(json.loads)
    X_stu_dist_ev = encode_onnx(stu_dist_ev_df["text"].tolist(), ONNX_DIR)

    # Stage 1: Binary Gate (Forum NO_DISTORTION + half student neutral vs Forum HAS_DISTORTION + student distorted train)
    gate_forum_only = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced")
    gate_forum_only.fit(X_tr_emb, y_bin_tr)
    forum_only_stu_fpr = float(np.mean(gate_forum_only.predict(X_stu_te)))
    forum_only_stu_dist_rec = float(np.mean(gate_forum_only.predict(X_stu_dist_ev)))

    X_gate_tr = np.vstack([X_tr_emb, X_stu_tr, X_stu_dist_tr])
    y_gate_tr = np.concatenate([
        y_bin_tr,
        np.zeros(len(X_stu_tr), dtype=int),
        np.ones(len(X_stu_dist_tr), dtype=int),
    ])
    gate_clf = LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced")
    gate_clf.fit(X_gate_tr, y_gate_tr)

    gate_probs_te = gate_clf.predict_proba(X_te_emb)[:, 1]
    gate_pred_te = (gate_probs_te >= 0.50).astype(int)
    gate_macro_f1 = float(f1_score(y_bin_te, gate_pred_te, average="macro", zero_division=0))
    stu_aug_fpr = float(np.mean(gate_clf.predict(X_stu_te)))
    stu_aug_dist_rec = float(np.mean(gate_clf.predict(X_stu_dist_ev)))

    print(f"Binary Gate (ONNX + LR) Forum Test Macro-F1: {gate_macro_f1:.4f}")
    print(f"Domain-shift eval on held-out student sentences (75 neutral + 20 distorted):")
    print(f"  Forum-only gate  -> Neutral FPR={forum_only_stu_fpr:.3f} | Distorted Recall={forum_only_stu_dist_rec:.3f}")
    print(f"  Student-cal gate -> Neutral FPR={stu_aug_fpr:.3f} | Distorted Recall={stu_aug_dist_rec:.3f}")

    # Stage 2: 10-class Multi-Label OneVsRest LR + Validation Temperature Scaling
    mlb = MultiLabelBinarizer()
    Y_all = mlb.fit_transform(df["distortions_list"])
    Y_tr_full, Y_te = Y_all[idx_train], Y_all[idx_test]
    Y_stu_dist_tr = mlb.transform(stu_dist_tr_df["distortions_list"])
    Y_stu_dist_ev = mlb.transform(stu_dist_ev_df["distortions_list"])

    # Carve 15% validation slice from forum train for temperature scaling & abstention threshold tuning
    X_sub_tr, X_val, Y_sub_tr, Y_val = train_test_split(X_tr_emb, Y_tr_full, test_size=0.15, random_state=42)
    ovr = OneVsRestClassifier(LogisticRegression(max_iter=1000, C=1.5, class_weight="balanced"))
    ovr.fit(X_sub_tr, Y_sub_tr)

    val_logits = ovr.decision_function(X_val)
    temp = fit_temperature(val_logits, Y_val)
    val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits / temp, -30.0, 30.0)))

    best_th, best_val_f1 = 0.50, -1.0
    for th in np.linspace(0.35, 0.70, 15):
        f1_v = f1_score(Y_val, (val_probs >= th).astype(int), average="macro", zero_division=0)
        if f1_v > best_val_f1:
            best_val_f1 = f1_v
            best_th = float(th)

    # Fit final OvR model on forum train + disjoint student short distorted train (weighted x3 so short utterances aren't drowned out by 2,022 long forum posts)
    X_ml_final = np.vstack([X_tr_emb, np.repeat(X_stu_dist_tr, 3, axis=0)])
    Y_ml_final = np.vstack([Y_tr_full, np.repeat(Y_stu_dist_tr, 3, axis=0)])
    ovr.fit(X_ml_final, Y_ml_final)

    te_logits = ovr.decision_function(X_te_emb)
    te_probs = 1.0 / (1.0 + np.exp(-np.clip(te_logits / temp, -30.0, 30.0)))
    Y_pred = (te_probs >= best_th).astype(int)

    emb_macro_f1 = float(f1_score(Y_te, Y_pred, average="macro", zero_division=0))
    emb_micro_f1 = float(f1_score(Y_te, Y_pred, average="micro", zero_division=0))

    # Held-out student short-sentence Top-2 hit rate
    stu_ev_logits = ovr.decision_function(X_stu_dist_ev)
    stu_ev_probs = 1.0 / (1.0 + np.exp(-np.clip(stu_ev_logits / temp, -30.0, 30.0)))
    top2_hits = 0
    for i in range(len(X_stu_dist_ev)):
        top2 = set(np.argsort(stu_ev_probs[i])[::-1][:2])
        true_idx = set(np.where(Y_stu_dist_ev[i] == 1)[0])
        if top2 & true_idx:
            top2_hits += 1
    stu_top2_acc = top2_hits / len(X_stu_dist_ev)
    print(f"Temperature T={temp:.3f} | Tuned threshold={best_th:.2f}")
    print(f"10-Class Multi-Label ONNX+LR (Forum Test) -> Macro-F1: {emb_macro_f1:.4f} (up from 0.1398 TF-IDF) | Micro-F1: {emb_micro_f1:.4f}")
    print(f"Disjoint Student Short-Sentence Eval (N=20, EN+TR) -> Top-2 Distortion Hit Rate: {stu_top2_acc:.3f}")
    print(classification_report(Y_te, Y_pred, target_names=mlb.classes_, zero_division=0))

    dist_payload = {
        "model_type": "multilingual_minilm_l12_twostage_calibrated",
        "gate": {
            "threshold": 0.50,
            "coef": gate_clf.coef_[0].tolist(),
            "intercept": float(gate_clf.intercept_[0]),
        },
        "multilabel": {
            "classes": mlb.classes_.tolist(),
            "temperature": round(temp, 4),
            "abstention_threshold": round(best_th, 4),
            "coefs": [est.coef_[0].tolist() for est in ovr.estimators_],
            "intercepts": [float(est.intercept_[0]) for est in ovr.estimators_],
        },
        "metrics": {
            "binary_gate_macro_f1": round(gate_macro_f1, 4),
            "student_domain_shift_fpr_forum_only": round(forum_only_stu_fpr, 4),
            "student_domain_shift_fpr_calibrated": round(stu_aug_fpr, 4),
            "student_distorted_recall_forum_only": round(forum_only_stu_dist_rec, 4),
            "student_distorted_recall_calibrated": round(stu_aug_dist_rec, 4),
            "student_top2_hit_rate": round(stu_top2_acc, 4),
            "multilabel_macro_f1": round(emb_macro_f1, 4),
            "multilabel_micro_f1": round(emb_micro_f1, 4),
            "tfidf_baseline_macro_f1": 0.1398,
        },
    }
    with open(OUT_DIR / "distortion_model.json", "w", encoding="utf-8") as f:
        json.dump(dist_payload, f, indent=2)
    return dist_payload["metrics"]


def main() -> None:
    crisis_m = train_crisis_classifier()
    dist_m = train_distortion_models()
    summary = {"crisis": crisis_m, "distortions": dist_m}
    with open(OUT_DIR / "phase2_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nALL_PHASE2_MODELS_EXPORTED_TO:", OUT_DIR)


if __name__ == "__main__":
    main()
