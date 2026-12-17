"""Leak-free baseline evaluation for MindTrace CBT (Phase 1 hardened).

Improvements over naive train/test split:
1. Exact deduplication + near-duplicate cluster grouping (TF-IDF cosine > 0.90)
   via connected components + GroupShuffleSplit so near-identical forum reposts
   cannot straddle train and test.
2. Trains on the human-annotated 10-class `corpus` split (no synthetic Claude rows).
3. Inspects top positive TF-IDF coefficients per class to expose lexical artifacts.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "cognitive_distortions_raw.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def assign_near_duplicate_groups(texts: pd.Series, threshold: float = 0.90) -> tuple[np.ndarray, int]:
    """Cluster texts with TF-IDF cosine similarity > threshold into shared group IDs."""
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000)
    X = vec.fit_transform(texts.tolist())
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, 0.0)
    adj = (sim > threshold).astype(int)
    n_components, labels = connected_components(adj, directed=False)
    n_multi = int((np.bincount(labels) > 1).sum())
    return labels, n_multi


def train_and_evaluate(csv_path: Path, test_size: float = 0.2, seed: int = 42) -> None:
    """Deduplicate, cluster near-duplicates, split by group, and report honest baselines."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at {csv_path}. Run download_and_explore.py first."
        )

    df = pd.read_csv(csv_path).dropna(subset=["text", "distortions_json"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df["distortions_list"] = df["distortions_json"].apply(json.loads)
    df["has_distortion"] = df["has_distortion"].astype(int)

    before = len(df)
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Exact deduplication: {before} -> {len(df)} unique texts (removed {before - len(df)}).")

    groups, n_clusters = assign_near_duplicate_groups(df["text"], threshold=0.90)
    print(f"Near-duplicate clustering (cosine > 0.90): {n_clusters} multi-row clusters kept intact during split.")

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    idx_train, idx_test = next(gss.split(df["text"], df["has_distortion"], groups=groups))

    X_train, X_test = df["text"].iloc[idx_train], df["text"].iloc[idx_test]
    y_bin_train, y_bin_test = df["has_distortion"].iloc[idx_train], df["has_distortion"].iloc[idx_test]
    print(f"Group-safe split -> Train: {len(X_train)} | Test: {len(X_test)}")

    # Task 1: Binary Distortion Gate (NO_DISTORTION vs HAS_DISTORTION)
    dummy_bin = DummyClassifier(strategy="most_frequent")
    dummy_bin.fit(X_train, y_bin_train)
    y_bin_dummy = dummy_bin.predict(X_test)
    bin_dummy_f1 = f1_score(y_bin_test, y_bin_dummy, average="macro", zero_division=0)

    bin_tfidf_lr = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
    ])
    bin_tfidf_lr.fit(X_train, y_bin_train)
    y_bin_pred = bin_tfidf_lr.predict(X_test)
    bin_lr_f1 = f1_score(y_bin_test, y_bin_pred, average="macro", zero_division=0)
    bin_cm = confusion_matrix(y_bin_test, y_bin_pred, labels=[0, 1])

    print("\n=== Task 1: Binary Gate (0=NO_DISTORTION, 1=HAS_DISTORTION) ===")
    print(f"Majority Baseline Macro-F1:  {bin_dummy_f1:.4f}")
    print(f"TF-IDF + LR Macro-F1:        {bin_lr_f1:.4f}")
    print(classification_report(y_bin_test, y_bin_pred, target_names=["NO_DISTORTION", "HAS_DISTORTION"], zero_division=0))

    # Task 2: Multi-Label Classification (Pure human-annotated classes)
    mlb = MultiLabelBinarizer()
    Y_all = mlb.fit_transform(df["distortions_list"])
    Y_train = Y_all[idx_train]
    Y_test = Y_all[idx_test]

    Y_zero = np.zeros_like(Y_test)
    ml_zero_macro = f1_score(Y_test, Y_zero, average="macro", zero_division=0)

    ml_tfidf_lr = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True)),
        ("clf", OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0))),
    ])
    ml_tfidf_lr.fit(X_train, Y_train)
    Y_pred = ml_tfidf_lr.predict(X_test)

    ml_macro_f1 = f1_score(Y_test, Y_pred, average="macro", zero_division=0)
    ml_micro_f1 = f1_score(Y_test, Y_pred, average="micro", zero_division=0)

    print(f"=== Task 2: Multi-Label Distortion Classification ({len(mlb.classes_)} Classes) ===")
    print(f"All-Zero Baseline Macro-F1:  {ml_zero_macro:.4f}")
    print(f"TF-IDF + OvR LR Macro-F1:    {ml_macro_f1:.4f} | Micro-F1: {ml_micro_f1:.4f}")
    print(classification_report(Y_test, Y_pred, target_names=mlb.classes_, zero_division=0))

    # Lexical artifact audit: top TF-IDF coefficients per class
    tfidf_vec = ml_tfidf_lr.named_steps["tfidf"]
    ovr_clf = ml_tfidf_lr.named_steps["clf"]
    feat_names = np.array(tfidf_vec.get_feature_names_out())
    top_terms: dict[str, list[tuple[str, float]]] = {}
    print("=== Top TF-IDF Terms Per Class (Artifact Audit) ===")
    for i, cls_name in enumerate(mlb.classes_):
        coefs = ovr_clf.estimators_[i].coef_[0]
        top_idx = np.argsort(coefs)[-6:][::-1]
        terms = [(str(feat_names[k]), round(float(coefs[k]), 2)) for k in top_idx]
        top_terms[cls_name] = terms
        print(f"  {cls_name:<22}: {terms}")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bin_tfidf_lr, ARTIFACTS_DIR / "binary_gate_tfidf_lr.joblib")
    joblib.dump({"model": ml_tfidf_lr, "classes": mlb.classes_.tolist()}, ARTIFACTS_DIR / "multilabel_tfidf_lr.joblib")

    metrics = {
        "dataset_unique_rows": int(len(df)),
        "near_duplicate_clusters": n_clusters,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "binary_gate": {
            "majority_macro_f1": round(float(bin_dummy_f1), 4),
            "tfidf_lr_macro_f1": round(float(bin_lr_f1), 4),
            "confusion_matrix_labels": ["NO_DISTORTION", "HAS_DISTORTION"],
            "confusion_matrix": bin_cm.tolist(),
        },
        "multilabel": {
            "num_classes": int(len(mlb.classes_)),
            "classes": mlb.classes_.tolist(),
            "all_zero_macro_f1": round(float(ml_zero_macro), 4),
            "tfidf_lr_macro_f1": round(float(ml_macro_f1), 4),
            "tfidf_lr_micro_f1": round(float(ml_micro_f1), 4),
            "top_tfidf_terms": top_terms,
        },
    }
    with open(ARTIFACTS_DIR / "baseline_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved baseline models & metrics to: {ARTIFACTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train group-split Binary Gate + Multi-label TF-IDF+LR baselines.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    train_and_evaluate(args.csv)


if __name__ == "__main__":
    main()
