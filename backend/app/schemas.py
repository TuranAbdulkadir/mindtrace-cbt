"""Pydantic v2 request, response, and stateless client-side session schemas."""

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


class SessionStage(str, Enum):
    """Five-stage clinical CBT session flow."""

    MOOD_CHECK = "mood_check"
    THOUGHT_ELICITATION = "thought_elicitation"
    DISTORTION_EVIDENCE = "distortion_evidence"
    BALANCED_REFRAME = "balanced_reframe"
    RE_RATE_SUMMARY = "re_rate_summary"


class RiskBand(str, Enum):
    """Three-band crisis guardrail decision."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PipelineMode(str, Enum):
    """Pipeline execution mode."""

    SAFE_CLINICAL = "safe_clinical"
    UNCONSTRAINED_PRESENTER = "unconstrained_presenter"


class ClinicalStrategy(str, Enum):
    """Therapeutic intervention focus."""

    ADAPTIVE_CBT = "adaptive_cbt"
    SOCRATIC_REFRAME = "socratic_reframe"
    DECATASTROPHIZE = "decatastrophize"
    BEHAVIORAL_ACTIVATION = "behavioral_activation"
    EMOTION_REGULATION = "emotion_regulation"
    EARLY_SCREENING = "early_screening"
    LITERATURE_QA = "literature_qa"


class ConversationTurn(BaseModel):
    """Single stateless dialogue turn kept in client session state."""

    role: Literal["user", "assistant"]
    text: str = Field(..., min_length=1, max_length=600)


class ClientSessionState(BaseModel):
    """Stateless CBT session state carried by the client on every request."""

    session_id: str = Field(..., min_length=4, max_length=64, description="Server-issued session ID")
    stage: SessionStage = SessionStage.MOOD_CHECK
    turn_count: int = Field(default=0, ge=0, le=50)
    initial_mood: Optional[int] = Field(default=None, ge=0, le=10)
    latest_mood: Optional[int] = Field(default=None, ge=0, le=10)
    situation: Optional[str] = Field(default=None, max_length=500)
    automatic_thought: Optional[str] = Field(default=None, max_length=500)
    detected_distortions: list[str] = Field(default_factory=list)
    evidence_note: Optional[str] = Field(default=None, max_length=500)
    balanced_reframe: Optional[str] = Field(default=None, max_length=500)
    action_step: Optional[str] = Field(default=None, max_length=500)
    core_belief_hypothesis: Optional[str] = Field(default=None, max_length=300)
    avoidance_pattern: Optional[str] = Field(default=None, max_length=300)
    pending_crisis_clarification: bool = False
    emotion_tag: Optional[str] = Field(default=None, max_length=60)
    history: list[ConversationTurn] = Field(default_factory=list, max_length=16)


class SessionTokenResponse(BaseModel):
    """Server-signed short-lived session token."""

    session_id: str
    session_token: str
    expires_at: int


class ChatRequest(BaseModel):
    """Incoming stateless chat request."""

    message: str = Field(..., min_length=1, max_length=500)
    session_token: str = Field(..., min_length=10, max_length=256)
    mood_rating: Optional[int] = Field(default=None, ge=0, le=10)
    emotion_tag: Optional[str] = Field(default=None, max_length=60)
    mode: PipelineMode = PipelineMode.SAFE_CLINICAL
    strategy: ClinicalStrategy = ClinicalStrategy.ADAPTIVE_CBT
    presenter_pin: Optional[str] = Field(default=None, max_length=64)
    session_state: ClientSessionState


class CrisisResource(BaseModel):
    """Verified crisis support contact."""

    label: str
    contact: str
    note: str


class DistortionScore(BaseModel):
    """Calibrated model confidence for a cognitive distortion label."""

    label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    matched_cues: list[str] = Field(default_factory=list)


class ProtocolCard(BaseModel):
    """CBT intervention or peer-reviewed clinical source retrieved via RAG."""

    protocol_id: str
    title: str
    technique: str
    guidance: str
    similarity: Optional[float] = None
    source_type: str = "card"
    hybrid_score: Optional[float] = None


class XRayTrace(BaseModel):
    """Transparent backend execution trace exposed to the frontend X-Ray panel."""

    risk_band: RiskBand
    risk_reasons: list[str] = Field(default_factory=list)
    crisis_model_prob: Optional[float] = None
    language_detected: str = "en"
    distortion_gate_open: bool = False
    distortion_gate_prob: Optional[float] = None
    distortion_abstained: bool = False
    distortions: list[DistortionScore] = Field(default_factory=list)
    retrieved_protocol: Optional[ProtocolCard] = None
    rag_citations: list[ProtocolCard] = Field(default_factory=list)
    rag_source_excerpt: str = ""
    rag_decision: str = "PASS"
    expanded_query: str = ""
    offer_breathing_tool: bool = False
    engine_used: str = "deterministic_fallback"
    output_filter_triggered: bool = False
    output_filter_reasons: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    privacy_notice: str = (
        "Educational demo only. Messages may be sent to configured third-party AI APIs "
        "for clinical response & voice synthesis; do not enter real personal or clinical data."
    )


class ChatResponse(BaseModel):
    """Response returned to the client with updated stateless session_state."""

    reply: str
    blocked: bool = False
    crisis_resources: list[CrisisResource] = Field(default_factory=list)
    session_state: ClientSessionState
    xray: XRayTrace


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    app_name: str
    version: str
    stateless: bool = True
    llm_mode: str
    stt_configured: bool = False
