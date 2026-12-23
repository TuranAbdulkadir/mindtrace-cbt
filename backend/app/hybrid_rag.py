"""
Step 3 Hybrid Retrieval Engine:
- Bilingual TR -> EN clinical query expansion (before embedding & sparse scoring)
- Pure-NumPy BM25 sparse index (zero extra heavy dependencies, Render <512 MiB safe)
- Dense cosine + BM25 + lightweight metadata/keyword reranker
- Hard relevance threshold with explicit PASS / ABSTAIN decision & structured logging
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.schemas import ClinicalStrategy, ProtocolCard

rag_logger = logging.getLogger("mindtrace.rag")

_TR_FOLD_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")

CLINICAL_TR_EN_EXPANSIONS: dict[str, str] = {
    "bilissel yeniden yapilandirma": "cognitive restructuring socratic questioning cold cognition verbal evidence",
    "davranissal deney": "behavioral experiment behavioural experiment hot cognition prediction error hypothesis testing",
    "inhibitör ogrenme": "inhibitory learning craske expectancy violation CS-noUS exposure",
    "inhibitor ogrenme": "inhibitory learning craske expectancy violation CS-noUS exposure",
    "beklenti ihlali": "expectancy violation prediction error inhibitory learning",
    "habituasyon": "habituation emotional processing within-session fear reduction",
    "guvenlik davranis": "safety behaviors safety signals salkovskis threat disconfirmation",
    "maruz birakma": "exposure therapy erp prolonged exposure",
    "tepki onleme": "exposure and response prevention erp ocd",
    "panik": "panic disorder catastrophic misinterpretation bodily sensations interoceptive",
    "okb": "obsessive compulsive disorder ocd erp intrusive thoughts",
    "obsesif": "obsessive compulsive disorder ocd intrusive thoughts",
    "intruzif": "intrusive thoughts neutralizing mental compulsion thought action fusion",
    "geri teper": "backfire mental compulsion neutralizing reassurance ironic suppression",
    "zihinsel kompulsiyon": "mental compulsion neutralizing reassurance seeking ocd",
    "dusunce eylem kaynasmasi": "thought action fusion taf rachman ocd",
    "abartilmis sorumluluk": "inflated responsibility salkovskis ocd",
    "dusunce bastirma": "thought suppression ironic process wegner",
    "sosyal kaygi": "social anxiety disorder sad clark wells self focused attention",
    "skb": "social anxiety disorder sad clark wells self focused attention",
    "kendine odakli dikkat": "self focused attention processing self as social object clark wells",
    "gozlemci perspektifi": "observer perspective mental image wells 1998 social anxiety",
    "olay sonrasi islemleme": "post event processing rumination social anxiety",
    "video geri bildirim": "video feedback distorted self image social anxiety",
    "tssb": "ptsd posttraumatic stress disorder cognitive processing therapy cpt",
    "travma": "trauma ptsd cpt prolonged exposure emdr",
    "bit": "cognitive processing therapy cpt resick schnicke",
    "bilissel isleme terapisi": "cognitive processing therapy cpt resick schnicke",
    "ozumseme": "assimilation stuck points self blame resick schnicke cpt",
    "asiri uyumsama": "over accommodation overgeneralized safety trust resick schnicke cpt",
    "dengeli uyumsama": "accommodation balanced integration resick schnicke cpt",
    "uretilmis duygu": "manufactured emotions secondary guilt shame cpt",
    "dogal duygu": "natural emotions primary grief fear anger cpt",
    "bilissel uclu": "cognitive triad beck 1979 self world future depression",
    "kognitif uclu": "cognitive triad beck 1979 self world future depression",
    "sokratik": "socratic questioning cognitive therapy",
    "sema terapi": "schema therapy young early maladaptive schemas",
    "zihinsellestirme": "mentalization mbt fonagy bateman reflective functioning",
    "savunma mekanizma": "defense mechanisms hierarchy vaillant psychodynamic",
    "oz sefkat": "self compassion neff common humanity",
    "farkindalik": "mindfulness mbct",
    "davranissal aktivasyon": "behavioral activation martell trap trac avoidance positive reinforcement",
    "trap-trac": "trap trac behavioral activation martell avoidance coping",
    "trap–trac": "trap trac behavioral activation martell avoidance coping",
    "kacinma dongusu": "avoidance cycle trap trac behavioral activation",
    "kabul ve kararlilik": "acceptance and commitment therapy act cognitive defusion",
    "diyalektik davranis": "dialectical behavior therapy dbt distress tolerance",
    "kisilerarasi psikoterapi": "interpersonal psychotherapy ipt klerman weissman",
    "yeme bozuklugu": "eating disorders cbt-e fairburn",
    "dalkavukluk": "sycophancy pseudo empathy ai safety",
    # Everyday Turkish symptom paraphrases -> clinical English equivalents
    "kalbim carp": "panic disorder palpitations catastrophic misinterpretation bodily sensations clark",
    "kalp carp": "panic disorder palpitations catastrophic misinterpretation bodily sensations clark",
    "olecekmisim": "panic disorder catastrophic misinterpretation imminent death fear",
    "mantiken": "cold cognition hot cognition dissociation intellectual emotional belief",
    "yuzum kizar": "social anxiety blushing self focused attention observer perspective clark wells",
    "yuzu kizar": "social anxiety blushing self focused attention observer perspective clark wells",
    "kafamda dondur": "post event processing rumination social anxiety clark wells",
    "saatlerce dusun": "post event processing rumination",
    "herkesin beni": "mind reading social anxiety observer perspective",
    "uykusuzluk": "insomnia cbt-i stimulus control sleep restriction spielman",
    "uyuyamiyorum": "insomnia cbt-i stimulus control sleep restriction spielman",
    "uyku kisitlama": "sleep restriction stimulus control cbt-i insomnia",
    "uyaran kontrol": "stimulus control bootzin cbt-i insomnia",
    "yaygin kaygi": "generalized anxiety disorder gad intolerance of uncertainty dugas",
    "yab": "generalized anxiety disorder gad intolerance of uncertainty dugas",
    "belirsizlige tahammul": "intolerance of uncertainty gad dugas worry",
    "ustbilissel": "metacognitive therapy mct wells detached mindfulness cas",
    "metakognitif": "metacognitive therapy mct wells detached mindfulness cas",
    "ruminasyon odaklı": "rumination-focused cbt rf-cbt watkins concrete processing",
    "ruminasyon odakli": "rumination-focused cbt rf-cbt watkins concrete processing",
    "mukemmeliyetcilik": "clinical perfectionism cbt shafran",
    "guvenlik plani": "safety planning intervention spi stanley brown suicide prevention",
    "nuks onleme": "relapse prevention major depression cbt mbct",
    "erken donem sema": "early maladaptive schemas young schema therapy cognitive distortions",
    "bilissel carpitma": "cognitive distortions beck automatic thoughts schemas",
    "internet tabanli bdt": "internet-based cbt icbt guided unguided digital cbt university students",
    "rehberli bdt": "guided icbt internet-based cbt adherence dropout",
    "universite ogrenci": "university students college students depression anxiety cbt meta-analysis",
    "asagi ok": "downward arrow core belief beck helplessness unlovability worthlessness",
    "cekirdek inanc": "core belief downward arrow schema beck",
    "temel inanc": "core belief downward arrow schema beck",
    "terapotik ittifak": "working alliance therapeutic alliance bordin goal task bond digital",
    "calisma ittifaki": "working alliance bordin goal task bond",
    "sosyal fobi": "social anxiety disorder sad clark wells cbt",
}

_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were", "into",
    "theory", "model", "therapy", "disorder", "disorders", "clinical", "psychology",
    "bir", "ve", "ile", "icin", "neden", "nasil", "nedir", "gibi", "daha", "olan", "olarak",
    "bu", "su", "o", "da", "de", "mi", "mu", "ne", "ya", "veya", "ama", "fakat", "ancak",
    "kuram", "kurami", "modeli", "terapi", "terapisi", "terapisinde", "psikoloji", "psikolojide", "klinik",
    "travma", "travma sonrasi", "trauma", "ptsd", "tssb", "kaygi", "anksiyete", "anxiety",
}


def fold_tr(text: str) -> str:
    return text.translate(_TR_FOLD_MAP).lower()


def tokenize_clinical(text: str) -> list[str]:
    folded = fold_tr(text)
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", folded)
    return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]


def expand_bilingual_query(query: str) -> str:
    folded = fold_tr(query)
    additions: list[str] = []
    for tr_phrase, en_exp in CLINICAL_TR_EN_EXPANSIONS.items():
        if tr_phrase in folded:
            additions.append(en_exp)
    if not additions:
        return query.strip()
    seen: set[str] = set()
    uniq_terms: list[str] = []
    for chunk in additions:
        for tok in chunk.split():
            if tok not in seen:
                seen.add(tok)
                uniq_terms.append(tok)
    return f"{query.strip()} {' '.join(uniq_terms[:28])}".strip()


class BM25Index:
    """Lightweight pure-Python/NumPy BM25 sparse index over clinical KB documents."""

    def __init__(self, docs: list[dict], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for d in docs:
            kw_tr = " ".join(d.get("keywords_tr", []))
            kw_en = " ".join(d.get("keywords_en", []))
            disorders = " ".join(d.get("target_disorders", []))
            # Repeat structured title/keywords twice to reflect higher clinical salience
            blob = (
                f"{d.get('theory_name', '')} {d.get('theory_name', '')} "
                f"{kw_tr} {kw_en} {kw_tr} {kw_en} {disorders} "
                f"{d.get('source', '')} {d.get('text', '')}"
            )
            toks = tokenize_clinical(blob)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_normalized(self, query: str) -> np.ndarray:
        q_toks = tokenize_clinical(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_toks or self.n_docs == 0:
            return scores
        for i in range(self.n_docs):
            tf_map = self.doc_tfs[i]
            dl = self.doc_lens[i] or 1
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            s = 0.0
            for t in q_toks:
                tf = tf_map.get(t, 0)
                if tf > 0:
                    idf = self.idf.get(t, 0.0)
                    s += idf * ((tf * (self.k1 + 1.0)) / (tf + denom_norm))
            scores[i] = s
        # Smooth saturation to [0, 1)
        return scores / (scores + 5.5)


@dataclass
class HybridRetrievalResult:
    rag_decision: str  # "PASS" | "ABSTAIN"
    expanded_query: str
    citations: list[ProtocolCard]


def retrieve_hybrid(
    raw_query: str,
    expanded_query: str,
    kb_docs: list[dict],
    dense_sims: np.ndarray,
    bm25_index: BM25Index,
    strategy: ClinicalStrategy,
    mood_rating: int | None,
    mistreatment: bool,
    top_distortion_tag: str | None,
    top_k: int = 3,
    is_openai_dense: bool = False,
) -> HybridRetrievalResult:
    """Fuse dense cosine + BM25 + metadata reranker and enforce hard abstention threshold."""
    bm25_norm = bm25_index.score_normalized(expanded_query)
    folded_exp = fold_tr(expanded_query)
    q_tokens = set(tokenize_clinical(expanded_query))

    hybrid_scores = np.zeros(len(kb_docs), dtype=np.float32)
    rerank_scores = np.zeros(len(kb_docs), dtype=np.float32)

    for i, doc in enumerate(kb_docs):
        dense = float(max(0.0, dense_sims[i]))
        sparse = float(bm25_norm[i])
        source_type = doc.get("source_type", "pmc_study")
        tags = doc.get("distortions", [])

        # Lightweight metadata/keyword reranker (favor multi-word mechanism terms over broad 1-word tags)
        rerank = 0.0
        kw_list = [fold_tr(k) for k in (doc.get("keywords_tr", []) + doc.get("keywords_en", []))]
        specific_hits = sum(1 for kw in kw_list if kw and len(kw) >= 6 and kw in folded_exp)
        if specific_hits:
            rerank += min(0.65, 0.22 * specific_hits)

        theory_tokens = set(tokenize_clinical(doc.get("theory_name", "")))
        if theory_tokens and q_tokens:
            overlap = len(theory_tokens & q_tokens) / max(1, min(len(theory_tokens), 6))
            rerank += min(0.35, 0.35 * overlap)

        if source_type == "pmc_review" and dense >= 0.35:
            rerank += 0.06

        if strategy != ClinicalStrategy.LITERATURE_QA:
            if mistreatment and "EXTERNAL_MISTREATMENT" in tags:
                rerank += 0.50
            elif strategy == ClinicalStrategy.BEHAVIORAL_ACTIVATION and ("BEHAVIORAL_ACTIVATION" in tags or "LOW_MOTIVATION" in tags):
                rerank += 0.25
            elif strategy == ClinicalStrategy.DECATASTROPHIZE and "CATASTROPHIZING" in tags:
                rerank += 0.25
            elif strategy == ClinicalStrategy.EMOTION_REGULATION and ("HIGH_DISTRESS_REGULATION" in tags or "PANIC" in tags):
                rerank += 0.25
            elif strategy == ClinicalStrategy.EARLY_SCREENING and doc.get("doc_id", "") in {
                "beck-1979-cognitive-triad-depression",
                "dugas-gad-intolerance-of-uncertainty",
                "cbti-spielman-3p-insomnia",
                "martell-behavioral-activation-trap-trac",
                "watkins-rumination-focused-cbt",
                "stanley-brown-safety-planning",
            }:
                rerank += 0.30
            elif mood_rating is not None and mood_rating >= 8 and "HIGH_DISTRESS_REGULATION" in tags:
                rerank += 0.20
            if top_distortion_tag and top_distortion_tag in tags:
                rerank += 0.15

        rerank = min(1.0, rerank)
        rerank_scores[i] = rerank
        hybrid_scores[i] = 0.72 * dense + 0.18 * sparse + 0.10 * rerank

    ranked_order = np.argsort(hybrid_scores)[::-1]

    # Two-tier hard relevance threshold for LITERATURE_QA (OpenAI dense: top1 >= 0.55, supporting >= 0.45)
    if strategy == ClinicalStrategy.LITERATURE_QA:
        top1_dense_min = 0.55 if is_openai_dense else 0.43
        support_dense_min = 0.45 if is_openai_dense else 0.35
        hybrid_min = 0.45 if is_openai_dense else 0.40
    else:
        top1_dense_min = 0.26
        support_dense_min = 0.26
        hybrid_min = 0.32

    selected: list[int] = []
    pmc_counts: dict[str, int] = {}

    for idx in ranked_order:
        i = int(idx)
        h = float(hybrid_scores[i])
        d = float(dense_sims[i])
        doc = kb_docs[i]
        is_mistreatment_card = mistreatment and "EXTERNAL_MISTREATMENT" in doc.get("distortions", [])
        if not is_mistreatment_card:
            req_dense = top1_dense_min if len(selected) == 0 else support_dense_min
            if d < req_dense or h < hybrid_min:
                continue
        pmcid = doc.get("pmcid", doc.get("doc_id", ""))
        if doc.get("source_type", "").startswith("pmc") and pmc_counts.get(pmcid, 0) >= 2:
            continue
        selected.append(i)
        if pmcid:
            pmc_counts[pmcid] = pmc_counts.get(pmcid, 0) + 1
        if len(selected) >= top_k:
            break

    rag_decision = "PASS" if selected else "ABSTAIN"
    citations: list[ProtocolCard] = []
    log_chunks = []

    for i in selected:
        doc = kb_docs[i]
        st = doc.get("source_type", "card")
        citations.append(
            ProtocolCard(
                protocol_id=doc["doc_id"],
                title=doc["source"],
                technique=doc["technique"],
                guidance=doc["text"],
                similarity=round(float(dense_sims[i]), 3),
                source_type=st,
                hybrid_score=round(float(hybrid_scores[i]), 3),
            )
        )
        log_chunks.append(
            {
                "source_id": doc["doc_id"],
                "source_type": st,
                "title": doc["source"],
                "similarity_score": round(float(dense_sims[i]), 4),
                "bm25_score": round(float(bm25_norm[i]), 4),
                "hybrid_score": round(float(hybrid_scores[i]), 4),
            }
        )

    # Also log top-1 candidate score when abstaining so diagnostics are transparent
    top1_info = None
    if not selected and len(ranked_order) > 0:
        t0 = int(ranked_order[0])
        top1_info = {
            "top1_rejected_id": kb_docs[t0]["doc_id"],
            "top1_dense": round(float(dense_sims[t0]), 4),
            "top1_bm25": round(float(bm25_norm[t0]), 4),
            "top1_hybrid": round(float(hybrid_scores[t0]), 4),
        }

    rag_logger.info(
        json.dumps(
            {
                "event": "rag_retrieval",
                "raw_query": raw_query[:160],
                "expanded_query": expanded_query[:260],
                "rag_decision": rag_decision,
                "returned_chunks": log_chunks,
                "rejected_top1": top1_info,
            },
            ensure_ascii=False,
        )
    )

    return HybridRetrievalResult(
        rag_decision=rag_decision,
        expanded_query=expanded_query,
        citations=citations,
    )
