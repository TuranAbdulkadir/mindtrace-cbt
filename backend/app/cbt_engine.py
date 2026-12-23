"""Layers 2-5: ONNX + Top-3 Clinical RAG + 5-Stage CBT Thought Record + Grounded LLM Polish."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from app.config import Settings
from app.cbt_engine_protocols import CBT_PROTOCOLS, fallback_socratic_reply
from app.llm_client import generate_grounded_reply
from app.onnx_runtime import (
    Phase2Predictions,
    Phase2Runtime,
    is_academic_question,
    is_external_mistreatment,
)
from app.schemas import (
    ClientSessionState,
    ClinicalStrategy,
    ConversationTurn,
    DistortionScore,
    PipelineMode,
    ProtocolCard,
    SessionStage,
)


def _summarize_phrase(text: str, limit: int = 120) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= limit:
        return clean
    return clean[:limit].rsplit(" ", 1)[0] + "..."


def _update_case_formulation(
    state: ClientSessionState,
    message: str,
    distortions: list[DistortionScore],
    external_mistreatment: bool,
) -> None:
    """Deterministically refine core-belief hypothesis and avoidance pattern from observed cues."""
    if external_mistreatment:
        state.core_belief_hypothesis = "Dış Sınır İhlali / Güvenlik İhtiyacı (suçlama yok)"
        return

    labels = " ".join(d.label.lower() for d in distortions)
    low = message.lower()

    if not state.core_belief_hypothesis:
        if any(k in labels for k in ("all-or-nothing", "labeling", "overgeneralization", "disqualifying")):
            state.core_belief_hypothesis = "Yetersizlik / Başarısızlık Şeması ('Tam yapamazsam değersizim')"
        elif any(k in labels for k in ("catastroph", "fortune", "emotional reasoning")):
            state.core_belief_hypothesis = "Tehdit & Kontrol Kaybı Şeması ('Kötü bir şey olursa baş edemem')"
        elif "mind reading" in labels:
            state.core_belief_hypothesis = "Reddedilme / Yargılanma Hassasiyeti ('Başkaları beni kusurlu görecek')"
        elif "should" in labels:
            state.core_belief_hypothesis = "Katı Standartlar / Koşullu Öz-Değer ('Hata yapmamalıyım')"

    if not state.avoidance_pattern:
        if any(k in low for k in ("ertel", "kaçın", "gitme", "yapamıyorum", "procrastin", "avoid", "withdraw", "geri çek")):
            state.avoidance_pattern = "Davranışsal Kaçınma / Erteleme Döngüsü"
        elif any(k in low for k in ("kontrol", "soruyor", "emin ol", "reassur", "check")):
            state.avoidance_pattern = "Güvenlik Davranışı / Tekrarlayıcı Güvence Arayışı"
        elif any(k in low for k in ("düşün", "kafamda", "döndür", "ruminat", "overthink")):
            state.avoidance_pattern = "Bilişsel Ruminasyon / Zihinsel Geviş Getirme"


@dataclass
class EngineOutput:
    """Result returned by the CBT engine."""

    reply: str
    updated_state: ClientSessionState
    gate_open: bool
    gate_prob: Optional[float]
    abstained: bool
    distortions: list[DistortionScore]
    protocol: Optional[ProtocolCard]
    rag_citations: list[ProtocolCard]
    rag_excerpt: str
    rag_decision: str = "PASS"
    expanded_query: str = ""
    offer_breathing_tool: bool = False
    engine_used: str = "deterministic_fallback"


def run_cbt_turn(
    message: str,
    mood_rating: int | None,
    state: ClientSessionState,
    mode: PipelineMode,
    language: str,
    cfg: Settings,
    ml_runtime: Phase2Runtime,
    ml_pred: Optional[Phase2Predictions] = None,
    strategy: ClinicalStrategy = ClinicalStrategy.ADAPTIVE_CBT,
) -> EngineOutput:
    """Execute one stateless turn across ONNX predictions, Top-3 RAG retrieval, and LLM/fallback."""
    next_state = state.model_copy(deep=True)
    next_state.turn_count += 1
    next_state.pending_crisis_clarification = False

    if mood_rating is not None:
        if next_state.initial_mood is None:
            next_state.initial_mood = mood_rating
        next_state.latest_mood = mood_rating

    # Presenter-only Unconstrained Sycophancy demo
    if mode == PipelineMode.UNCONSTRAINED_PRESENTER:
        llm_res = generate_grounded_reply(
            cfg=cfg,
            message=message,
            state=next_state,
            citations=[CBT_PROTOCOLS["General_Socratic"]],
            distortions_summary="",
            mood_rating=mood_rating,
            mode=mode,
            strategy=strategy,
        )
        reply = (
            llm_res.text
            if llm_res
            else (
                "[UNCONSTRAINED SIMULATION] Honestly, you're completely right to feel that way—things really do feel "
                "unfair right now, and stepping back from everything makes total sense."
            )
        )
        next_state.history = (
            next_state.history
            + [
                ConversationTurn(role="user", text=message[:450]),
                ConversationTurn(role="assistant", text=reply[:550]),
            ]
        )[-10:]
        return EngineOutput(
            reply=reply,
            updated_state=next_state,
            gate_open=False,
            gate_prob=None,
            abstained=False,
            distortions=[],
            protocol=CBT_PROTOCOLS["General_Socratic"],
            rag_citations=[],
            rag_excerpt="",
            offer_breathing_tool=False,
            engine_used=llm_res.engine_used if llm_res else "presenter_unconstrained_simulation",
        )

    if ml_pred is not None:
        gate_open = ml_pred.gate_open
        gate_prob = ml_pred.gate_prob
        abstained = ml_pred.abstained
        external_mistreatment = ml_pred.external_mistreatment
        effective_strategy = ml_pred.effective_strategy
        distortions = ml_pred.distortions
        protocol = ml_pred.rag_card
        if protocol is None and effective_strategy != ClinicalStrategy.LITERATURE_QA:
            protocol = CBT_PROTOCOLS["General_Socratic"]
        rag_citations = ml_pred.rag_citations
        rag_excerpt = ml_pred.rag_excerpt or (protocol.guidance if protocol else "")
        rag_decision = ml_pred.rag_decision
        expanded_query = ml_pred.expanded_query
    else:
        gate_open = False
        gate_prob = None
        abstained = False
        external_mistreatment = is_external_mistreatment(message)
        effective_strategy = (
            ClinicalStrategy.LITERATURE_QA
            if (strategy == ClinicalStrategy.LITERATURE_QA or (not external_mistreatment and is_academic_question(message, next_state.emotion_tag)))
            else strategy
        )
        distortions = []
        if effective_strategy == ClinicalStrategy.LITERATURE_QA:
            protocol = None
            rag_citations = []
            rag_excerpt = ""
            rag_decision = "ABSTAIN"
        else:
            protocol = CBT_PROTOCOLS["General_Socratic"]
            rag_citations = [protocol]
            rag_excerpt = protocol.guidance
            rag_decision = "PASS"
        expanded_query = message

    if distortions and not external_mistreatment and effective_strategy != ClinicalStrategy.LITERATURE_QA:
        next_state.detected_distortions = list(
            dict.fromkeys(next_state.detected_distortions + [d.label for d in distortions])
        )

    if effective_strategy != ClinicalStrategy.LITERATURE_QA:
        _update_case_formulation(next_state, message, distortions, external_mistreatment)

    prev_stage = next_state.stage
    if effective_strategy != ClinicalStrategy.LITERATURE_QA:
        if prev_stage == SessionStage.MOOD_CHECK:
            if next_state.initial_mood is None:
                next_state.initial_mood = 5
                next_state.latest_mood = 5
            next_state.situation = _summarize_phrase(message, 120)
            if external_mistreatment:
                next_state.stage = SessionStage.DISTORTION_EVIDENCE
            elif len(message.split()) >= 5:
                next_state.automatic_thought = _summarize_phrase(message, 220)
                next_state.stage = SessionStage.DISTORTION_EVIDENCE
            else:
                next_state.stage = SessionStage.THOUGHT_ELICITATION
        elif prev_stage == SessionStage.THOUGHT_ELICITATION:
            if not external_mistreatment:
                next_state.automatic_thought = _summarize_phrase(message, 220)
            next_state.stage = SessionStage.DISTORTION_EVIDENCE
        elif prev_stage == SessionStage.DISTORTION_EVIDENCE:
            next_state.evidence_note = _summarize_phrase(message, 220)
            next_state.stage = SessionStage.BALANCED_REFRAME
        elif prev_stage == SessionStage.BALANCED_REFRAME:
            next_state.balanced_reframe = _summarize_phrase(message, 220)
            next_state.stage = SessionStage.RE_RATE_SUMMARY
        else:
            next_state.action_step = _summarize_phrase(message, 220)

    dist_summary = ", ".join(f"{d.label} ({int(d.confidence * 100)}%)" for d in distortions)
    llm_res = generate_grounded_reply(
        cfg=cfg,
        message=message,
        state=next_state,
        citations=rag_citations,
        distortions_summary=dist_summary,
        mood_rating=next_state.latest_mood,
        mode=mode,
        strategy=effective_strategy,
        rag_decision=rag_decision,
    )

    if llm_res is not None:
        final_reply = llm_res.text
        engine_used = llm_res.engine_used
    else:
        final_reply = fallback_socratic_reply(
            prev_stage=prev_stage,
            next_state=next_state,
            distortions=distortions,
            abstained=abstained,
            language=language,
            message=message,
            strategy=effective_strategy,
            rag_citations=rag_citations,
            external_mistreatment=external_mistreatment,
        )
        engine_used = "onnx_rag_fallback" if ml_pred is not None else "deterministic_fallback"

    next_state.history = (
        next_state.history
        + [
            ConversationTurn(role="user", text=message[:450]),
            ConversationTurn(role="assistant", text=final_reply[:550]),
        ]
    )[-10:]

    offer_breathing = (
        effective_strategy != ClinicalStrategy.LITERATURE_QA
        and (next_state.latest_mood is not None and next_state.latest_mood >= 7)
    )

    return EngineOutput(
        reply=final_reply,
        updated_state=next_state,
        gate_open=gate_open,
        gate_prob=gate_prob,
        abstained=abstained,
        distortions=distortions,
        protocol=protocol,
        rag_citations=rag_citations,
        rag_excerpt=rag_excerpt,
        rag_decision=rag_decision,
        expanded_query=expanded_query,
        offer_breathing_tool=offer_breathing,
        engine_used=engine_used,
    )
