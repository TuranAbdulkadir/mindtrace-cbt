"""Pure-NumPy + ONNXRuntime inference engine for production (zero torch / zero sklearn).

Shares a single multilingual MiniLM-L12-v2 ONNX embedder across:
1. Layer 1b: Semantic Crisis Guardrail (4-bucket trained LR weights)
2. Layer 2: Two-stage Cognitive Distortion Classifier (Binary Gate + 10-class calibrated sigmoid)
3. Layer 3: Clinical RAG Vector Search (Top-3 grounded chunks across 7 PMC papers + Beck + WHO)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from app.crisis_guard import fold_turkish_ascii
from app.schemas import ClinicalStrategy, DistortionScore, ProtocolCard

EXTERNAL_MISTREATMENT_RE = re.compile(
    r"\b("
    r"bully\w*|harass\w*|verbal\s+abuse|physical\s+abuse|threaten\w*|mocking\s+me|"
    r"zorb\w*|zoerb\w*|kufur\w*|hakaret\w*|dalga\s+gec\w*|disliyor\w*|aralarina\s+al\w*|tehdit\w*|siddet\w*|asagil\w*"
    r")\b"
)

ACADEMIC_QA_RE = re.compile(
    r"\b("
    r"fitzpatrick|woebot|wysa|inkster|li\s+et\s+al|beck|burns|who\s+pm\+|pm\+|rct|meta[\s\-]?analysis|"
    r"phq[\-\s]?9|gad[\-\s]?7|randomized|efficacy|therapeutic\s+alliance|terapotik\s+ittifak|"
    r"sycophanc\w*|hallucinat\w*|halusinasyon\w*|macro[\-\s]?f1|onnx|minilm|guardrail|"
    r"bdt\s+neden|why\s+cbt|how\s+does\s+cbt\s+work|cbt\s+vs|psychodynamic|digital\s+therapeutics|"
    r"yapay\s+zeka\w*|ai\s+chatbot\w*|ethical\s+risk\w*|etik\s+\w*|cekimser|abstain|"
    r"gizlilik|privacy|stateless|rag\s+nasil|nasil\s+calis\w*|how\s+do\s+you\s+work|"
    r"farki\s+ne\w*|sinirlarin\w*|limitation\w*|bilissel\s+carpitma\s+nedir|depresyon\s+nedir|anksiyete\s+nedir|"
    r"teshis\s+koy\w*|ilac\s+oner\w*|psikolog\s+yerine|terapist\s+yerine|gercek\s+terapi"
    r")\b"
)


def is_external_mistreatment(text: str) -> bool:
    """Detect objective peer bullying, verbal abuse, or harassment where CBT must validate reality, not accuse of mind reading."""
    return bool(EXTERNAL_MISTREATMENT_RE.search(fold_turkish_ascii(text)))


def is_academic_question(text: str) -> bool:
    """Detect conceptual, methodological, or literature questions (e.g., from a professor or student) without misrouting personal distress."""
    folded = fold_turkish_ascii(text)
    if not ACADEMIC_QA_RE.search(folded):
        return False
    # If the speaker also expresses intense first-person acute emotional distress without an explicit research term, keep clinical flow.
    personal_panic = bool(re.search(r"\b(i am panicking|i feel worthless|cok kotu hissediyorum|aglamak uzereyim|kendimi yetersiz)\b", folded))
    explicit_research = bool(re.search(r"\b(fitzpatrick|woebot|wysa|inkster|li et al|rct|meta-?analysis|macro-?f1|onnx|sycophanc|therapeutic alliance|terapotik ittifak|stateless|privacy|gizlilik)\b", folded))
    return explicit_research or not personal_panic


@dataclass
class Phase2Predictions:
    """Predictions from the shared ONNX embedding pipeline."""

    crisis_prob: float
    crisis_med_thresh: float
    crisis_high_thresh: float
    gate_open: bool
    gate_prob: float
    distortions: list[DistortionScore]
    abstained: bool
    external_mistreatment: bool
    effective_strategy: ClinicalStrategy
    rag_card: ProtocolCard
    rag_citations: list[ProtocolCard]
    rag_source: str
    rag_excerpt: str


class Phase2Runtime:
    """Loads exported ONNX embedder, NumPy JSON classifiers, and RAG vectors once at startup."""

    def __init__(self, artifacts_root: Path) -> None:
        self.ready = False
        self.artifacts_root = artifacts_root
        self._tok: Optional[Tokenizer] = None
        self._sess: Optional[ort.InferenceSession] = None
        self._crisis: Optional[dict] = None
        self._dist: Optional[dict] = None
        self._kb: list[dict] = []
        self._kb_vecs: Optional[np.ndarray] = None

        self._try_load()

    def _try_load(self) -> None:
        onnx_dir = self.artifacts_root / "onnx_embedder"
        models_dir = self.artifacts_root / "phase2_models"
        rag_dir = self.artifacts_root / "clinical_rag"

        model_path = (
            onnx_dir / "model_int8.onnx"
            if (onnx_dir / "model_int8.onnx").exists()
            else onnx_dir / "model.onnx"
        )
        req_files = [
            model_path,
            onnx_dir / "tokenizer.json",
            models_dir / "crisis_model.json",
            models_dir / "distortion_model.json",
            rag_dir / "clinical_kb.json",
            rag_dir / "clinical_kb_vectors.npy",
        ]
        if not all(p.exists() for p in req_files):
            return

        tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
        if hasattr(tok, "enable_truncation"):
            tok.enable_truncation(max_length=128)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

        self._tok = tok
        self._sess = sess
        self._crisis = json.loads((models_dir / "crisis_model.json").read_text(encoding="utf-8"))
        self._dist = json.loads((models_dir / "distortion_model.json").read_text(encoding="utf-8"))
        self._kb = json.loads((rag_dir / "clinical_kb.json").read_text(encoding="utf-8"))
        self._kb_vecs = np.load(str(rag_dir / "clinical_kb_vectors.npy"))
        self.ready = True

    def embed(self, text: str) -> np.ndarray:
        """Compute L2-normalized 384-d multilingual embedding via ONNX Runtime."""
        assert self._tok is not None and self._sess is not None
        enc = self._tok.encode(text)
        ids = enc.ids[:128]
        mask_ids = enc.attention_mask[:128]
        input_ids = np.array([ids], dtype=np.int64)
        attention_mask = np.array([mask_ids], dtype=np.int64)
        hidden = self._sess.run(
            ["last_hidden_state"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0]
        mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        emb = np.sum(hidden * mask, axis=1) / np.clip(np.sum(mask, axis=1), 1e-9, None)
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
        return emb[0].astype(np.float32)

    @staticmethod
    def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))

    def predict(
        self,
        text: str,
        mood_rating: int | None = None,
        strategy: ClinicalStrategy = ClinicalStrategy.ADAPTIVE_CBT,
    ) -> Optional[Phase2Predictions]:
        """Run single shared embedding pass -> Crisis + 2-Stage Distortions + Top-3 Clinical RAG."""
        if not self.ready:
            return None

        emb = self.embed(text)

        # 1. Layer 1b Crisis Model
        c_coef = np.asarray(self._crisis["coef"], dtype=np.float32)
        c_logit = float(np.dot(emb, c_coef) + self._crisis["intercept"])
        crisis_prob = float(self._sigmoid(c_logit))

        # 2. Layer 2a Binary Distortion Gate
        # Disabled in Research Q&A (explicit or auto-detected) and when user reports objective bullying/mistreatment
        mistreatment = is_external_mistreatment(text)
        effective_strategy = (
            ClinicalStrategy.LITERATURE_QA
            if (strategy == ClinicalStrategy.LITERATURE_QA or (not mistreatment and is_academic_question(text)))
            else strategy
        )
        g_coef = np.asarray(self._dist["gate"]["coef"], dtype=np.float32)
        g_logit = float(np.dot(emb, g_coef) + self._dist["gate"]["intercept"])
        gate_prob = float(self._sigmoid(g_logit))
        gate_open = (
            (not mistreatment)
            and (effective_strategy != ClinicalStrategy.LITERATURE_QA)
            and (gate_prob >= float(self._dist["gate"]["threshold"]))
        )

        # 3. Layer 2b Calibrated Multi-Label Distortions
        distortions: list[DistortionScore] = []
        abstained = False
        if gate_open:
            ml = self._dist["multilabel"]
            coefs = np.asarray(ml["coefs"], dtype=np.float32)
            intercepts = np.asarray(ml["intercepts"], dtype=np.float32)
            temp = float(ml["temperature"])
            abst_th = float(ml["abstention_threshold"])

            logits = np.dot(coefs, emb) + intercepts
            probs = self._sigmoid(logits / temp)

            ranked_idx = np.argsort(probs)[::-1]
            top_prob = float(probs[ranked_idx[0]])
            if top_prob < abst_th:
                abstained = True
            else:
                for idx in ranked_idx[:3]:
                    p = float(probs[idx])
                    if p >= max(0.42, abst_th - 0.10):
                        nice_label = (
                            ml["classes"][idx]
                            .replace("_", " ")
                            .title()
                            .replace("All Or Nothing", "All-or-Nothing")
                        )
                        distortions.append(
                            DistortionScore(
                                label=nice_label,
                                confidence=round(p, 2),
                                matched_cues=["onnx_calibrated_confidence"],
                            )
                        )

        # 4. Layer 3 Clinical RAG retrieval (Hybrid Dense + Lexical Citation Boost -> Top-3)
        assert self._kb_vecs is not None
        raw_sims = np.dot(self._kb_vecs, emb)
        ranked_sims = raw_sims.copy()
        low_q = text.lower()

        for i, doc in enumerate(self._kb):
            tags = doc.get("distortions", [])
            title_low = doc.get("source", "").lower()
            text_low = doc.get("text", "").lower()

            if mistreatment and "EXTERNAL_MISTREATMENT" in tags:
                ranked_sims[i] += 0.45

            # Lexical hybrid boost when user names a specific trial/author/scale/mechanism
            for kw in (
                "woebot", "fitzpatrick", "wysa", "inkster", "li et al", "2023", "meta-analysis",
                "phq-9", "gad-7", "socratic", "braun", "who", "alliance", "sycophancy",
                "hallucinat", "dropout", "adherence", "randomized", "effect size", "beck",
            ):
                if kw in low_q and (kw in title_low or kw in text_low):
                    ranked_sims[i] += 0.16

            if effective_strategy == ClinicalStrategy.LITERATURE_QA and "CLINICAL_EVIDENCE" in tags:
                ranked_sims[i] += 0.28
            elif effective_strategy == ClinicalStrategy.BEHAVIORAL_ACTIVATION and (
                "BEHAVIORAL_ACTIVATION" in tags or "LOW_MOTIVATION" in tags
            ):
                ranked_sims[i] += 0.26
            elif effective_strategy == ClinicalStrategy.DECATASTROPHIZE and "CATASTROPHIZING" in tags:
                ranked_sims[i] += 0.25
            elif mood_rating is not None and mood_rating >= 8 and "HIGH_DISTRESS_REGULATION" in tags:
                ranked_sims[i] += 0.20

            if distortions and effective_strategy != ClinicalStrategy.LITERATURE_QA:
                top_key = distortions[0].label.upper().replace(" ", "_").replace("-", "_")
                if top_key in tags:
                    ranked_sims[i] += 0.18

        top_indices = np.argsort(ranked_sims)[::-1][:3]
        citations: list[ProtocolCard] = []
        for idx in top_indices:
            doc = self._kb[int(idx)]
            citations.append(
                ProtocolCard(
                    protocol_id=doc["doc_id"],
                    title=doc["source"],
                    technique=doc["technique"],
                    guidance=doc["text"],
                    similarity=round(float(raw_sims[int(idx)]), 3),
                )
            )

        best_card = citations[0]
        return Phase2Predictions(
            crisis_prob=round(crisis_prob, 3),
            crisis_med_thresh=float(self._crisis["medium_threshold"]),
            crisis_high_thresh=float(self._crisis["high_threshold"]),
            gate_open=gate_open,
            gate_prob=round(gate_prob, 3),
            distortions=distortions,
            abstained=abstained,
            external_mistreatment=mistreatment,
            effective_strategy=effective_strategy,
            rag_card=best_card,
            rag_citations=citations,
            rag_source=best_card.title,
            rag_excerpt=best_card.guidance,
        )
