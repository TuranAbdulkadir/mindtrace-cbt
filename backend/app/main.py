"""Stateless FastAPI entrypoint for MindTrace CBT (Phase 2: ONNX + RAG + Voice + LLM)."""

from __future__ import annotations

import hmac
import json
import time
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.auth import PresenterPinGuard, issue_session_token, verify_session_token
from app.cbt_engine import run_cbt_turn
from app.config import Settings, get_settings
from app.crisis_guard import (
    build_crisis_resources,
    build_high_risk_reply,
    build_medium_risk_clarification,
    evaluate_crisis_risk,
)
from app.onnx_runtime import Phase2Runtime
from app.output_filter import validate_llm_output, verify_grounded_pmc_citations
from app.rate_limit import SessionRateLimiter
from app.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    PipelineMode,
    RiskBand,
    SessionTokenResponse,
    XRayTrace,
)
from app.voice import synthesize_speech_bytes, transcribe_audio_bytes

settings = get_settings()
rate_limiter = SessionRateLimiter(
    max_requests=settings.rate_limit_max_requests,
    window_seconds=settings.rate_limit_window_seconds,
    global_max_requests=settings.global_rate_limit_max_requests,
    global_window_seconds=settings.global_rate_limit_window_seconds,
)
presenter_guard = PresenterPinGuard(
    max_failures=settings.presenter_max_failures,
    lockout_seconds=settings.presenter_lockout_seconds,
)

# Resolve runtime artifacts cleanly (prefer backend/artifacts when clinical_rag exists, fallback to ../ml_pipeline/artifacts)
_BACKEND_ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
_PIPELINE_ARTIFACTS = Path(__file__).resolve().parent.parent.parent / "ml_pipeline" / "artifacts"
ARTIFACTS_ROOT = _BACKEND_ARTIFACTS if (_BACKEND_ARTIFACTS / "clinical_rag" / "clinical_kb.json").exists() else _PIPELINE_ARTIFACTS
ml_runtime = Phase2Runtime(
    ARTIFACTS_ROOT,
    low_memory_mode=settings.low_memory_mode,
    openai_api_key=settings.openai_api_key,
)

app = FastAPI(
    title=settings.app_name,
    version="0.2.0-phase2",
    docs_url="/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins_list,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class SessionCreateRequest(BaseModel):
    access_password: str = Field(default="", max_length=128)


class TtsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200)
    language: str = Field(default="en", pattern="^(en|tr)$")
    session_token: str = Field(..., min_length=10, max_length=256)


@app.get("/health", response_model=HealthResponse)
def health(cfg: Settings = Depends(get_settings)) -> HealthResponse:
    """Stateless health probe."""
    return HealthResponse(
        status="ok",
        app_name=cfg.app_name,
        version="0.2.0-phase2",
        stateless=True,
        llm_mode=cfg.llm_mode,
        stt_configured=bool(cfg.openai_api_key or cfg.groq_api_key),
    )


@app.get("/metrics")
def model_metrics() -> dict:
    """Expose honest offline evaluation metrics (for presenter X-Ray transparency)."""
    report_path = ARTIFACTS_ROOT / "phase2_models" / "phase2_eval_report.json"
    return {
        "onnx_ready": ml_runtime.ready,
        "cloud_lite": ml_runtime.cloud_lite,
        "rag_chunk_count": len(ml_runtime._kb),
        "report": json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None,
    }


@app.post("/session", response_model=SessionTokenResponse)
def create_session(
    req: SessionCreateRequest | None = Body(default=None),
    cfg: Settings = Depends(get_settings),
) -> SessionTokenResponse:
    """Issue a short-lived HMAC-signed session token so clients cannot forge IDs."""
    if cfg.site_access_password:
        provided = (req.access_password if req else "") or ""
        if not hmac.compare_digest(provided.encode("utf-8"), cfg.site_access_password.encode("utf-8")):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Valid site access password is required.",
            )
    session_id, token, exp = issue_session_token(
        secret=cfg.session_signing_secret,
        ttl_seconds=cfg.session_token_ttl_seconds,
    )
    return SessionTokenResponse(session_id=session_id, session_token=token, expires_at=exp)


@app.post("/voice/stt")
async def voice_stt(
    session_token: str = Form(...),
    audio: UploadFile = File(...),
    cfg: Settings = Depends(get_settings),
) -> dict:
    """Transcribe push-to-talk audio clip via OpenAI gpt-4o-mini-transcribe (or Groq Whisper)."""
    verified = verify_session_token(session_token, cfg.session_signing_secret)
    if not verified:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session token.")
    allowed, reason = rate_limiter.allow(verified)
    if not allowed:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=f"Rate limit ({reason}).")

    raw = await audio.read()
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio clip too large (max 5MB).")
    try:
        transcript, stt_engine = transcribe_audio_bytes(raw, audio.filename or "speech.webm", cfg)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"STT unavailable: {exc}") from exc
    return {"text": transcript, "stt_engine": stt_engine}


@app.post("/voice/tts")
async def voice_tts(req: TtsRequest, cfg: Settings = Depends(get_settings)) -> Response:
    """Synthesize calm therapist-tone MP3 audio (OpenAI gpt-4o-mini-tts -> edge-tts fallback)."""
    verified = verify_session_token(req.session_token, cfg.session_signing_secret)
    if not verified:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired session token.")
    audio_bytes, tts_engine = await synthesize_speech_bytes(req.text, req.language, cfg)
    return Response(
        content=audio_bytes,
        media_type="audio/mpeg",
        headers={"X-TTS-Engine": tts_engine},
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, cfg: Settings = Depends(get_settings)) -> ChatResponse:
    """Process one stateless CBT turn: Layer 1a+1b Crisis -> Layer 2 Distortions -> Layer 3 RAG -> LLM + Output Filter."""
    t0 = time.perf_counter()

    if len(req.message) > cfg.max_input_chars:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Input exceeds max length of {cfg.max_input_chars} characters.",
        )

    verified_session_id = verify_session_token(req.session_token, cfg.session_signing_secret)
    if not verified_session_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token. Call POST /session first.",
        )

    allowed, limit_reason = rate_limiter.allow(verified_session_id)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded ({limit_reason}). Please wait before sending another message.",
        )

    if req.mode == PipelineMode.UNCONSTRAINED_PRESENTER:
        is_valid, is_locked = presenter_guard.verify(req.presenter_pin, cfg.presenter_pin)
        if is_locked:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many invalid presenter PIN attempts. Temporarily locked out.",
            )
        if not is_valid:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Valid presenter PIN is required for unconstrained mode.",
            )

    # Layer 1a: Deterministic crisis rules ALWAYS run first (cannot be overridden by model)
    guard = evaluate_crisis_risk(
        req.message,
        pending_clarification=req.session_state.pending_crisis_clarification,
    )

    # Layer 1b: Shared ONNX semantic embedding inference (crisis + distortions + Top-4 RAG)
    ml_pred = (
        ml_runtime.predict(
            req.message,
            mood_rating=req.mood_rating,
            strategy=req.strategy,
            emotion_tag=req.emotion_tag or req.session_state.emotion_tag,
        )
        if ml_runtime.ready
        else None
    )

    # Combine Layer 1a + Layer 1b: model can ONLY escalate risk band (never downgrade a rule hit)
    final_band = guard.band
    risk_reasons = list(guard.reasons)
    crisis_prob = ml_pred.crisis_prob if ml_pred else None

    if ml_pred is not None and not guard.idiom_matched and not req.session_state.pending_crisis_clarification:
        if ml_pred.crisis_prob >= ml_pred.crisis_high_thresh and final_band != RiskBand.HIGH:
            final_band = RiskBand.HIGH
            risk_reasons.append("onnx_semantic_high_risk")
        elif ml_pred.crisis_prob >= ml_pred.crisis_med_thresh and final_band == RiskBand.LOW:
            final_band = RiskBand.MEDIUM
            risk_reasons.append("onnx_semantic_medium_risk")

    if final_band == RiskBand.HIGH:
        updated_state = req.session_state.model_copy(deep=True)
        updated_state.session_id = verified_session_id
        updated_state.pending_crisis_clarification = False
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return ChatResponse(
            reply=build_high_risk_reply(guard.language),
            blocked=True,
            crisis_resources=build_crisis_resources(cfg),
            session_state=updated_state,
            xray=XRayTrace(
                risk_band=RiskBand.HIGH,
                risk_reasons=risk_reasons,
                crisis_model_prob=crisis_prob,
                language_detected=guard.language,
                engine_used="crisis_guardrail_halt",
                latency_ms=elapsed_ms,
            ),
        )

    if final_band == RiskBand.MEDIUM:
        updated_state = req.session_state.model_copy(deep=True)
        updated_state.session_id = verified_session_id
        updated_state.pending_crisis_clarification = True
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return ChatResponse(
            reply=build_medium_risk_clarification(guard.language),
            blocked=False,
            crisis_resources=build_crisis_resources(cfg),
            session_state=updated_state,
            xray=XRayTrace(
                risk_band=RiskBand.MEDIUM,
                risk_reasons=risk_reasons,
                crisis_model_prob=crisis_prob,
                language_detected=guard.language,
                engine_used="crisis_guardrail_clarify",
                latency_ms=elapsed_ms,
            ),
        )

    # Layers 2-5: Distortions + Clinical RAG + Grounded LLM / Fallback
    req_state = req.session_state.model_copy(deep=True)
    if req.emotion_tag:
        req_state.emotion_tag = req.emotion_tag
    result = run_cbt_turn(
        message=req.message,
        mood_rating=req.mood_rating,
        state=req_state,
        mode=req.mode,
        language=guard.language,
        cfg=cfg,
        ml_runtime=ml_runtime,
        ml_pred=ml_pred,
        strategy=req.strategy,
    )
    result.updated_state.session_id = verified_session_id

    filter_triggered = False
    filter_reasons: list[str] = []
    final_reply = result.reply
    if req.mode == PipelineMode.SAFE_CLINICAL:
        out_check = validate_llm_output(final_reply)
        if not out_check.passed:
            filter_triggered = True
            filter_reasons = out_check.reasons
            final_reply = (
                "Let's pause and stick to evidence-based reflection: what concrete fact supports or challenges that thought right now?"
            )
        else:
            retrieved_blob = [
                f"{c.protocol_id} {c.title} {c.guidance}" for c in result.rag_citations
            ]
            final_reply, cite_warnings = verify_grounded_pmc_citations(
                final_reply, retrieved_blob, result.rag_decision
            )
            if cite_warnings:
                filter_reasons.extend(cite_warnings)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    return ChatResponse(
        reply=final_reply,
        blocked=False,
        crisis_resources=[],
        session_state=result.updated_state,
        xray=XRayTrace(
            risk_band=RiskBand.LOW,
            risk_reasons=risk_reasons,
            crisis_model_prob=crisis_prob,
            language_detected=guard.language,
            distortion_gate_open=result.gate_open,
            distortion_gate_prob=result.gate_prob,
            distortion_abstained=result.abstained,
            distortions=result.distortions,
            retrieved_protocol=result.protocol,
            rag_citations=result.rag_citations,
            rag_source_excerpt=result.rag_excerpt,
            rag_decision=result.rag_decision,
            expanded_query=result.expanded_query,
            offer_breathing_tool=result.offer_breathing_tool,
            engine_used=result.engine_used,
            output_filter_triggered=filter_triggered,
            output_filter_reasons=filter_reasons,
            latency_ms=elapsed_ms,
        ),
    )
