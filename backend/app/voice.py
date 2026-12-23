"""Bilingual Speech-to-Text (STT) and Therapist-Tone Text-to-Speech (TTS).

Primary (when OPENAI_API_KEY is configured):
- STT: OpenAI gpt-4o-mini-transcribe ($0.003/min)
- TTS: OpenAI gpt-4o-mini-tts with warm, unhurried clinical tone instructions

Zero-cost automatic fallback:
- TTS: edge-tts (Microsoft neural EN + TR voices, $0)
"""

from __future__ import annotations

import io
import httpx
from app.config import Settings


def transcribe_audio_bytes(audio_bytes: bytes, filename: str, cfg: Settings) -> tuple[str, str]:
    """Transcribe uploaded audio using OpenAI gpt-4o-mini-transcribe (or Groq Whisper fallback)."""
    if cfg.openai_api_key:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
                files={"file": (filename or "speech.webm", audio_bytes, "audio/webm")},
                data={
                    "model": cfg.openai_stt_model,
                    "prompt": "Klinik psikoloji, BDT, kaygı, depresyon, zorbalık, kendime zarar, sunum heyecanı, Beck, Woebot.",
                },
            )
            resp.raise_for_status()
            return resp.json().get("text", "").strip(), f"openai:{cfg.openai_stt_model}"

    if cfg.groq_api_key:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {cfg.groq_api_key}"},
                files={"file": (filename or "speech.webm", audio_bytes, "audio/webm")},
                data={"model": "whisper-large-v3-turbo"},
            )
            resp.raise_for_status()
            return resp.json().get("text", "").strip(), "groq:whisper-large-v3-turbo"

    raise RuntimeError("No STT API key configured (set OPENAI_API_KEY or GROQ_API_KEY).")


async def synthesize_speech_bytes(text: str, language: str, cfg: Settings) -> tuple[bytes, str]:
    """Synthesize calm therapist-tone MP3 bytes (edge-tts primary by default, or OpenAI TTS if TTS_PROVIDER=openai)."""
    clean_text = text.replace("**", "").strip()[:1200]
    if cfg.tts_provider.lower().strip() == "openai" and cfg.openai_api_key:
        try:
            voice = "shimmer" if language == "en" else "sage"
            instructions = (
                "Speak in the calm, grounded, unhurried voice of an experienced clinical psychologist in a quiet therapy room. "
                "Use gentle warmth, steady pacing, natural micro-pauses after empathic reflections, and clear, natural Turkish/English pronunciation—never sound rushed or robotic."
            )
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/audio/speech",
                    headers={
                        "Authorization": f"Bearer {cfg.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": cfg.openai_tts_model,
                        "voice": voice,
                        "input": clean_text,
                        "instructions": instructions,
                        "response_format": "mp3",
                    },
                )
                resp.raise_for_status()
                return resp.content, f"openai:{cfg.openai_tts_model}"
        except Exception:
            pass

    # Free neural primary/fallback via edge-tts
    import edge_tts

    voice_name = "tr-TR-EmelNeural" if language == "tr" else "en-US-JennyNeural"
    communicate = edge_tts.Communicate(clean_text, voice=voice_name, rate="-4%")
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue(), f"edge-tts:{voice_name}"
