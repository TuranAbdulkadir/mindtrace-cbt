"""Build <2MB Cloud-Lite artifacts so Render Free (512 MiB RAM) runs full 111-chunk RAG + Distortions without OOM."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
KB_PATH = ROOT / "backend" / "artifacts" / "clinical_rag" / "clinical_kb.json"
OUT_OPENAI_VECS = ROOT / "backend" / "artifacts" / "clinical_rag" / "clinical_kb_openai_vectors.npy"
OUT_TFIDF_LITE = ROOT / "backend" / "artifacts" / "phase2_models" / "tfidf_distortion_lite.json"
DATA_DIR = ROOT / "ml_pipeline" / "data"


def load_openai_key() -> str:
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("OPENAI_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENAI_API_KEY not found in .env")


def _chunk_embed_text(d: dict) -> str:
    if d.get("source_type") == "card":
        kw = " ".join(d.get("keywords_tr", []) + d.get("keywords_en", []))
        return f"{d.get('theory_name', '')} | {kw} | {d['source']} | {d['text']}"
    return f"{d.get('title', '')} | {d['source']} | {d['text']}"


def build_openai_kb_vectors() -> None:
    kb = json.loads(KB_PATH.read_text(encoding="utf-8"))
    texts = [_chunk_embed_text(d) for d in kb]
    key = load_openai_key()
    all_vecs = []
    with httpx.Client(timeout=45.0) as client:
        for i in range(0, len(texts), 128):
            batch = texts[i : i + 128]
            r = client.post(
                "https://api.openai.com/v1/embeddings",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": "text-embedding-3-small", "input": batch},
            )
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda x: x["index"])
            all_vecs.append(np.array([item["embedding"] for item in data], dtype=np.float32))
    vecs = np.vstack(all_vecs)
    norms = np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9, None)
    vecs = (vecs / norms).astype(np.float32)
    np.save(str(OUT_OPENAI_VECS), vecs)
    print(f"Saved {OUT_OPENAI_VECS.name}: shape={vecs.shape}, size={OUT_OPENAI_VECS.stat().st_size / 1024:.1f} KB")


def build_tfidf_lite() -> None:
    raw = pd.read_csv(DATA_DIR / "cognitive_distortions_raw.csv")
    st_tr = pd.read_csv(DATA_DIR / "student_distorted_train.csv")

    raw["text"] = raw["text"].astype(str)
    raw["parsed_labels"] = raw["distortions_json"].apply(lambda s: json.loads(s) if isinstance(s, str) else [])
    raw_clean = raw[raw["has_distortion"] == 1].copy()

    # Binary gate data
    gate_texts = raw["text"].tolist() + st_tr["text"].astype(str).tolist()
    gate_y = raw["has_distortion"].astype(int).tolist() + [1] * len(st_tr)

    vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    X_gate = vec.fit_transform(gate_texts)
    gate_clf = LogisticRegression(C=1.5, max_iter=500, class_weight="balanced").fit(X_gate, gate_y)

    # Multi-label 10-class distortion classifier
    ml_texts = raw_clean["text"].tolist() + st_tr["text"].astype(str).tolist()
    ml_labels = raw_clean["parsed_labels"].tolist() + [
        json.loads(s) if isinstance(s, str) else [] for s in st_tr["distortions_json"]
    ]
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(ml_labels)
    X_ml = vec.transform(ml_texts)
    ovr = OneVsRestClassifier(LogisticRegression(C=2.0, max_iter=500, class_weight="balanced")).fit(X_ml, Y)

    coefs = np.vstack([est.coef_[0] for est in ovr.estimators_])
    intercepts = np.array([est.intercept_[0] for est in ovr.estimators_])

    payload = {
        "vocab": {k: int(v) for k, v in vec.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vec.idf_],
        "gate": {
            "coef": [round(float(x), 6) for x in gate_clf.coef_[0]],
            "intercept": round(float(gate_clf.intercept_[0]), 6),
            "threshold": 0.50,
        },
        "multilabel": {
            "classes": mlb.classes_.tolist(),
            "coefs": [[round(float(x), 5) for x in row] for row in coefs],
            "intercepts": [round(float(x), 5) for x in intercepts],
            "abstention_threshold": 0.45,
        },
    }
    OUT_TFIDF_LITE.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {OUT_TFIDF_LITE.name}: {OUT_TFIDF_LITE.stat().st_size / 1024:.1f} KB, classes={len(mlb.classes_)}")


if __name__ == "__main__":
    build_openai_kb_vectors()
    if not OUT_TFIDF_LITE.exists():
        build_tfidf_lite()
