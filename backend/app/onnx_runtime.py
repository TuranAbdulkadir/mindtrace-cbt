"""Pure-NumPy + ONNXRuntime inference engine for production (zero torch / zero sklearn).

Shares a single multilingual MiniLM-L12-v2 ONNX embedder across:
1. Layer 1b: Semantic Crisis Guardrail (4-bucket trained LR weights)
2. Layer 2: Two-stage Cognitive Distortion Classifier (Binary Gate + 10-class calibrated sigmoid)
3. Layer 3: Clinical RAG Vector Search (Top-3 grounded chunks across 7 PMC papers + Beck + WHO)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx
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
    r"fitzpatrick|woebot|wysa|inkster|li\s+et\s+al|beck|burns|ellis|rebt|rogers|seligman|frankl|young|bowlby|ainsworth|freud|erikson|linehan|hayes|neff|"
    r"who\s+pm\+|pm\+|rct|meta[\s\-]?analy\w*|phq[\-\s]?9|gad[\-\s]?7|randomized|efficacy|effect\s+size|etki\s+buyukl\w*|"
    r"therapeutic\s+alliance|terapotik\s+ittifak|bordin|sycophanc\w*|yagcil\w*|hallucinat\w*|halusinasyon\w*|macro[\-\s]?f1|onnx|minilm|guardrail|"
    r"bdt|cbt|act|dbt|mbct|erp|cpt|ipt|emdr|psychodynamic|psikodinamik|psikanaliz\w*|bilissel|cognitive|"
    r"digital\s+therapeutic\w*|yapay\s+zeka\w*|ai\s+chatbot\w*|ethical\s+risk\w*|etik\s+\w*|cekimser|abstain|"
    r"gizlilik|privacy|stateless|rag\b|farki\s+ne\w*|sinirlarin\w*|limitation\w*|kisitlil\w*|"
    r"bilissel\s+carpitma\w*|depresyon\w*|anksiyete\w*|savunma\s+mekanizm\w*|baglanma\w*|attachment|"
    r"ogrenilmis\s+caresizlik|learned\s+helplessness|sema\w*|schema\w*|ruminasyon|rumination|"
    r"oz[\s\-]?sefkat|self[\s\-]?compassion|mindfulness|farkindalik|motivasyonel\s+gorusme|motivational\s+interviewing|"
    r"travma\w*|ptsd|panik\s+bozukluk|panic\s+disorder|obses\w*|uykusuzluk|insomnia|nobiyoloji\w*|neurobiolog\w*|noron\w*|serotonin|amigdala|amygdala|kortizol|hpa|"
    r"teshis\s+koy\w*|ilac\s+oner\w*|psikolog\w*\s+yerine|terapist\w*\s+yerine|gercek\s+terapi|plasebo|placebo|"
    r"kuram\w*|teori\w*|hipotez\w*|mekanizma\w*|paradigma\w*|literatur\w*|metafor\w*"
    r")\b"
)

PERSONAL_DISTRESS_RE = re.compile(
    r"\b("
    r"i feel|i am feeling|i'm feeling|i cant|i can't|i am scared|i am panicking|help me|my friend|my family|my exam|tomorrow's presentation|"
    r"hissediyorum|korkuyorum|agliyorum|uyuyamiyorum|dayanamiyorum|cok\s+kotu|canim\s+sikkin|icimde\s+bosluk|"
    r"beni\s+disliyor|zorbal\w*|ailem\s+beni|sevgilim\w*|arkadaslarim\s+beni|sinavim\s+var|sunumum\s+var|basaramayacagim"
    r")\b"
)

CONCEPTUAL_QUESTION_RE = re.compile(
    r"(\?|\b(nedir|nasil|neden|nicin|hangi|arasindaki\s+fark|farki\s+nedir|rolu\s+nedir|etkisi\s+nedir|mumkun\s+mu|aciklanir|karsilastir|what\s+is|why\s+does|how\s+does|difference\s+between|compare|role\s+of|evidence\s+for)\b)"
)

TR_EN_CLINICAL_GLOSSARY: dict[str, tuple[str, ...]] = {
    "baglanma": ("attachment", "bowlby", "ainsworth", "relational"),
    "savunma": ("defense", "psychodynamic", "projection", "rationalization"),
    "sema": ("schema", "core belief", "young", "maladaptive"),
    "caresizlik": ("helplessness", "seligman", "attribution"),
    "ruminasyon": ("rumination", "mbct", "brooding"),
    "oz-sefkat": ("self-compassion", "neff", "compassion"),
    "oz sefkat": ("self-compassion", "neff", "compassion"),
    "travma": ("trauma", "ptsd", "cognitive processing"),
    "obsesyon": ("obsessive", "compulsive", "erp", "intrusive"),
    "uykusuzluk": ("insomnia", "cbt-i", "sleep"),
    "yas": ("grief", "bereavement", "loss"),
    "farkindalik": ("mindfulness", "mbct", "act", "defusion"),
    "motivasyonel": ("motivational", "oars", "ambivalence"),
    "ittifak": ("alliance", "bordin", "therapeutic"),
    "yagci": ("sycophancy", "apa", "pseudo-empathy"),
    "felaketlestirme": ("catastrophizing", "decatastrophizing"),
    "zihin okuma": ("mind reading", "socratic"),
    "duygusal": ("emotion regulation", "dbt", "tipp"),
    "maruz": ("exposure", "inhibitory", "expectancy", "habituation", "safety"),
    "inhibitor": ("inhibitory", "craske", "expectancy violation", "extinction"),
    "beklenti ihlali": ("expectancy violation", "craske", "inhibitory"),
    "habituasyon": ("habituation", "emotional processing", "inhibitory"),
    "guvenlik davranis": ("safety behavior", "safety signal", "extinction", "salkovskis"),
    "bilissel yeniden": ("cognitive restructuring", "bennett-levy", "cold", "hot", "behavioral experiment"),
    "davranissal deney": ("behavioural experiment", "behavioral experiment", "bennett-levy", "salkovskis"),
    "okb": ("ocd", "obsessive", "intrusive", "erp", "salkovskis", "rachman", "wegner"),
    "intruzif": ("intrusive", "ocd", "compulsion", "taf", "erp"),
    "kompulsiyon": ("compulsion", "neutralization", "erp", "ocd"),
    "tssb": ("ptsd", "trauma", "cpt", "resick", "prolonged exposure", "emdr"),
    "travma": ("trauma", "ptsd", "cpt", "resick", "pe", "emdr"),
    "bit": ("cpt", "cognitive processing therapy", "resick", "assimilation", "accommodation"),
    "bilissel isleme": ("cognitive processing therapy", "resick", "assimilation", "accommodation"),
    "ozumseme": ("assimilation", "resick", "stuck points", "manufactured"),
    "uyumsama": ("accommodation", "over-accommodation", "resick"),
    "dogal duygu": ("natural", "manufactured", "resick", "cpt"),
    "panik": ("panic", "clark", "interoceptive", "catastrophic"),
    "interoseptif": ("interoceptive", "panic", "clark"),
    "ustbilis": ("metacognitive", "wells", "s-ref", "cas", "detached mindfulness"),
    "yeme bozuklugu": ("eating disorders", "fairburn", "cbt-e"),
    "kisilerarasi": ("interpersonal", "ipt", "klerman"),
    "zihinsellestirme": ("mentalization", "mbt", "fonagy", "reflective functioning"),
    "amigdala": ("amygdala", "pfc", "hpa", "reappraisal"),
    "kortizol": ("cortisol", "hpa", "amygdala"),
}


def is_external_mistreatment(text: str) -> bool:
    """Detect objective peer bullying, verbal abuse, or harassment where CBT must validate reality, not accuse of mind reading."""
    return bool(EXTERNAL_MISTREATMENT_RE.search(fold_turkish_ascii(text)))


def is_academic_question(text: str, emotion_tag: Optional[str] = None) -> bool:
    """Detect conceptual, methodological, or literature questions without misrouting personal distress."""
    if emotion_tag == "curious":
        return True
    folded = fold_turkish_ascii(text)
    has_research = bool(ACADEMIC_QA_RE.search(folded))
    has_personal = bool(PERSONAL_DISTRESS_RE.search(folded))
    if has_personal and not bool(
        re.search(r"\b(fitzpatrick|woebot|wysa|inkster|li et al|rct|meta-?analysis|macro-?f1|onnx|sycophanc|bordin|therapeutic alliance|terapotik ittifak)\b", folded)
    ):
        return False
    if has_research:
        return True
    # Any conceptual/theoretical question mark query lacking first-person emotional framing
    return bool(CONCEPTUAL_QUESTION_RE.search(folded)) and not has_personal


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
    """Loads ONNX embedder locally OR Cloud-Lite (<80MB RAM) artifacts on 512MB Render Free."""

    def __init__(
        self,
        artifacts_root: Path,
        low_memory_mode: Optional[bool] = None,
        openai_api_key: Optional[str] = None,
    ) -> None:
        self.ready = False
        self.cloud_lite = False
        self.artifacts_root = artifacts_root
        self._openai_api_key = (openai_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        self._low_mem = (
            low_memory_mode
            if low_memory_mode is not None
            else os.getenv("LOW_MEMORY_MODE", "").lower() in ("1", "true", "yes")
        )
        self._tok: Optional[Tokenizer] = None
        self._sess: Optional[ort.InferenceSession] = None
        self._crisis: Optional[dict] = None
        self._dist: Optional[dict] = None
        self._tfidf_lite: Optional[dict] = None
        self._kb: list[dict] = []
        self._kb_vecs: Optional[np.ndarray] = None
        self._kb_openai_vecs: Optional[np.ndarray] = None

        self._try_load()

    def _try_load(self) -> None:
        onnx_dir = self.artifacts_root / "onnx_embedder"
        models_dir = self.artifacts_root / "phase2_models"
        rag_dir = self.artifacts_root / "clinical_rag"

        kb_path = rag_dir / "clinical_kb.json"
        if not kb_path.exists():
            return
        self._kb = json.loads(kb_path.read_text(encoding="utf-8"))

        model_path = (
            onnx_dir / "model_int8.onnx"
            if (onnx_dir / "model_int8.onnx").exists()
            else onnx_dir / "model.onnx"
        )
        onnx_ready = (
            (not self._low_mem)
            and model_path.exists()
            and (onnx_dir / "tokenizer.json").exists()
            and (models_dir / "crisis_model.json").exists()
            and (models_dir / "distortion_model.json").exists()
            and (rag_dir / "clinical_kb_vectors.npy").exists()
        )
        if onnx_ready:
            tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
            if hasattr(tok, "enable_truncation"):
                tok.enable_truncation(max_length=128)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._tok = tok
            self._sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
            self._crisis = json.loads((models_dir / "crisis_model.json").read_text(encoding="utf-8"))
            self._dist = json.loads((models_dir / "distortion_model.json").read_text(encoding="utf-8"))
            self._kb_vecs = np.load(str(rag_dir / "clinical_kb_vectors.npy"))
            self.ready = True
            return

        # Cloud-Lite fallback (<80 MB total RAM for 512 MiB Render Free containers)
        lite_path = models_dir / "tfidf_distortion_lite.json"
        if lite_path.exists():
            self._tfidf_lite = json.loads(lite_path.read_text(encoding="utf-8"))
        openai_vecs_path = rag_dir / "clinical_kb_openai_vectors.npy"
        if openai_vecs_path.exists():
            self._kb_openai_vecs = np.load(str(openai_vecs_path))
        self.cloud_lite = True
        self.ready = True

    def _tfidf_vectorize(self, text: str) -> np.ndarray:
        assert self._tfidf_lite is not None
        vocab: dict[str, int] = self._tfidf_lite["vocab"]
        idf = np.asarray(self._tfidf_lite["idf"], dtype=np.float32)
        tokens = re.findall(r"(?u)\b\w\w+\b", text.lower())
        counts: dict[int, int] = {}
        for i, tok in enumerate(tokens):
            if tok in vocab:
                idx = vocab[tok]
                counts[idx] = counts.get(idx, 0) + 1
            if i + 1 < len(tokens):
                bg = f"{tok} {tokens[i + 1]}"
                if bg in vocab:
                    bidx = vocab[bg]
                    counts[bidx] = counts.get(bidx, 0) + 1
        vec = np.zeros(len(idf), dtype=np.float32)
        for idx, cnt in counts.items():
            vec[idx] = (1.0 + np.log(float(cnt))) * idf[idx]
        norm = float(np.linalg.norm(vec))
        if norm > 1e-9:
            vec /= norm
        return vec

    def _embed_openai_query(self, text: str) -> Optional[np.ndarray]:
        api_key = self._openai_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key or self._kb_openai_vecs is None:
            return None
        try:
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={"model": "text-embedding-3-small", "input": text},
                )
                r.raise_for_status()
                vec = np.asarray(r.json()["data"][0]["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                return (vec / norm) if norm > 1e-9 else None
        except Exception:
            return None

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
        emotion_tag: Optional[str] = None,
    ) -> Optional[Phase2Predictions]:
        """Run single shared embedding pass -> Crisis + 2-Stage Distortions + Top-4 Clinical RAG."""
        if not self.ready:
            return None

        mistreatment = is_external_mistreatment(text)
        effective_strategy = (
            ClinicalStrategy.LITERATURE_QA
            if (strategy == ClinicalStrategy.LITERATURE_QA or (not mistreatment and is_academic_question(text, emotion_tag)))
            else strategy
        )

        if self.cloud_lite:
            crisis_prob = 0.0
            crisis_med_thresh = 0.99
            crisis_high_thresh = 0.99
            gate_prob = 0.0
            gate_open = False
            distortions: list[DistortionScore] = []
            abstained = False
            if self._tfidf_lite is not None:
                tv = self._tfidf_vectorize(text)
                g_coef = np.asarray(self._tfidf_lite["gate"]["coef"], dtype=np.float32)
                gate_prob = float(self._sigmoid(float(np.dot(tv, g_coef) + self._tfidf_lite["gate"]["intercept"])))
                gate_open = (
                    (not mistreatment)
                    and (effective_strategy != ClinicalStrategy.LITERATURE_QA)
                    and (gate_prob >= float(self._tfidf_lite["gate"]["threshold"]))
                )
                if gate_open:
                    ml = self._tfidf_lite["multilabel"]
                    coefs = np.asarray(ml["coefs"], dtype=np.float32)
                    intercepts = np.asarray(ml["intercepts"], dtype=np.float32)
                    abst_th = float(ml["abstention_threshold"])
                    probs = self._sigmoid(np.dot(coefs, tv) + intercepts)
                    ranked_idx = np.argsort(probs)[::-1]
                    if float(probs[ranked_idx[0]]) < abst_th:
                        abstained = True
                    else:
                        for idx in ranked_idx[:3]:
                            p = float(probs[idx])
                            if p >= max(0.40, abst_th - 0.06):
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
                                        matched_cues=["tfidf_lite_calibrated"],
                                    )
                                )
            q_cloud = self._embed_openai_query(text)
            if q_cloud is not None and self._kb_openai_vecs is not None:
                raw_sims = np.dot(self._kb_openai_vecs, q_cloud)
            else:
                raw_sims = np.full(len(self._kb), 0.25, dtype=np.float32)
        else:
            emb = self.embed(text)
            # 1. Layer 1b Crisis Model
            c_coef = np.asarray(self._crisis["coef"], dtype=np.float32)
            c_logit = float(np.dot(emb, c_coef) + self._crisis["intercept"])
            crisis_prob = float(self._sigmoid(c_logit))
            crisis_med_thresh = float(self._crisis["medium_threshold"])
            crisis_high_thresh = float(self._crisis["high_threshold"])

            # 2. Layer 2a Binary Distortion Gate
            g_coef = np.asarray(self._dist["gate"]["coef"], dtype=np.float32)
            g_logit = float(np.dot(emb, g_coef) + self._dist["gate"]["intercept"])
            gate_prob = float(self._sigmoid(g_logit))
            gate_open = (
                (not mistreatment)
                and (effective_strategy != ClinicalStrategy.LITERATURE_QA)
                and (gate_prob >= float(self._dist["gate"]["threshold"]))
            )

            # 3. Layer 2b Calibrated Multi-Label Distortions
            distortions = []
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

            # 4. Layer 3 Clinical RAG retrieval
            assert self._kb_vecs is not None
            raw_sims = np.dot(self._kb_vecs, emb)

        ranked_sims = raw_sims.copy()
        low_q = text.lower()
        folded_q = fold_turkish_ascii(text)
        ai_chatbot_query = any(
            k in folded_q
            for k in ("woebot", "fitzpatrick", "wysa", "inkster", "li et al", "chatbot", "yapay zeka", "sycophanc", "macro", "guardrail", "onnx")
        )

        for i, doc in enumerate(self._kb):
            tags = doc.get("distortions", [])
            title_low = doc.get("source", "").lower()
            text_low = doc.get("text", "").lower()

            if mistreatment and "EXTERNAL_MISTREATMENT" in tags:
                ranked_sims[i] += 0.45

            # Bilingual Turkish -> English clinical concept expansion
            for tr_key, en_syns in TR_EN_CLINICAL_GLOSSARY.items():
                if tr_key in folded_q and any(syn in title_low or syn in text_low for syn in en_syns):
                    ranked_sims[i] += 0.22

            # Lexical hybrid boost when user names a specific trial/author/scale/mechanism
            for kw in (
                "woebot", "fitzpatrick", "wysa", "inkster", "li et al", "2023", "meta-analysis",
                "phq-9", "gad-7", "socratic", "braun", "who", "alliance", "sycophancy",
                "hallucinat", "dropout", "adherence", "randomized", "effect size", "beck",
                "act", "dbt", "mbct", "mindfulness", "attachment", "compassion", "motivational",
                "rumination", "schema", "triad", "apa", "ethic", "rebt", "ellis", "rogers",
                "seligman", "helplessness", "frankl", "psychodynamic", "defense", "ptsd",
                "trauma", "panic", "social anxiety", "obsessive", "erp", "insomnia", "grief",
            ):
                if kw in low_q and (kw in title_low or kw in text_low):
                    ranked_sims[i] += 0.16

            if effective_strategy == ClinicalStrategy.LITERATURE_QA and "CLINICAL_EVIDENCE" in tags and ai_chatbot_query:
                ranked_sims[i] += 0.22
            elif effective_strategy == ClinicalStrategy.BEHAVIORAL_ACTIVATION and (
                "BEHAVIORAL_ACTIVATION" in tags or "LOW_MOTIVATION" in tags
            ):
                ranked_sims[i] += 0.26
            elif effective_strategy == ClinicalStrategy.DECATASTROPHIZE and "CATASTROPHIZING" in tags:
                ranked_sims[i] += 0.25
            elif effective_strategy == ClinicalStrategy.EMOTION_REGULATION and (
                "HIGH_DISTRESS_REGULATION" in tags or "PANIC" in tags or "EMOTIONAL_REASONING" in tags
            ):
                ranked_sims[i] += 0.26
            elif mood_rating is not None and mood_rating >= 8 and "HIGH_DISTRESS_REGULATION" in tags:
                ranked_sims[i] += 0.20

            if distortions and effective_strategy != ClinicalStrategy.LITERATURE_QA:
                top_key = distortions[0].label.upper().replace(" ", "_").replace("-", "_")
                if top_key in tags:
                    ranked_sims[i] += 0.18

        # Enforce per-source diversity (max 2 chunks per paper/source) so 1 paper never hogs all 4 slots
        ranked_order = np.argsort(ranked_sims)[::-1]
        top_indices: list[int] = []
        source_counts: dict[str, int] = {}
        for idx in ranked_order:
            doc = self._kb[int(idx)]
            src_key = doc.get("source", "").split("·")[0].strip()
            if source_counts.get(src_key, 0) >= 2:
                continue
            top_indices.append(int(idx))
            source_counts[src_key] = source_counts.get(src_key, 0) + 1
            if len(top_indices) >= 4:
                break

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
            crisis_med_thresh=crisis_med_thresh,
            crisis_high_thresh=crisis_high_thresh,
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
