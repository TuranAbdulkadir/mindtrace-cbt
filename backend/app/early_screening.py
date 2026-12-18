"""Deterministic bilingual (TR + EN) symptom-signal extractor for Early Screening mode.

Extracts strictly observed depression, anxiety, sleep/somatic, rumination, avoidance,
and duration cues from the user's own messages across turns—zero LLM cost, zero fabrication.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.hybrid_rag import fold_tr
from app.schemas import ClientSessionState

_DEPRESSION_CUES = (
    "zevk al", "keyif al", "ilgim azal", "isteksiz", "cokkun", "uzgun", "mutsuz",
    "umutsuz", "bosluk", "degersiz", "yetersiz", "basarisiz", "agliyor", "hicbir sey",
    "anhedonia", "hopeless", "depressed", "sad", "empty", "worthless", "no interest",
    "lost interest", "feeling down",
)

_ANXIETY_CUES = (
    "endise", "kaygi", "panik", "kotu bir sey", "belirsiz", "kalbim carp", "kalp carp",
    "nefesim", "gergin", "diken ustunde", "huzursuz", "korkuyor", "felaket", "ya olursa",
    "worry", "worrying", "anxious", "anxiety", "panic", "on edge", "restless", "what if",
)

_SLEEP_ENERGY_CUES = (
    "uyuyam", "uykusuz", "uyku", "yorgun", "bitkin", "enerjim yok", "halsiz",
    "sabah", "uyan", "kabus", "insomnia", "sleep", "tired", "exhausted", "fatigue",
)

_RUMINATION_CUES = (
    "dondur", "kafamda", "neden boyle", "sucluluk", "pisman", "surekli dusun",
    "kafamdan atam", "overthink", "ruminat", "guilt", "replay", "why me",
)

_AVOIDANCE_CUES = (
    "ertel", "kacin", "odaklanam", "konsantre", "derse", "ise", "evden cik",
    "kimseyle gorus", "geri cekil", "yapamiyorum", "procrastinat", "avoid",
    "can't focus", "cannot focus", "withdraw",
)

_DURATION_RE = re.compile(
    r"\b(\d+\s*(?:gun|gundur|hafta|haftadir|ay|aydir|yil|yildir|day|days|week|weeks|month|months))"
    r"|(?:uzun\s+zamandir|birkac\s+(?:gun|hafta|ay)|son\s+(?:zamanlarda|gunlerde|haftalarda)|for\s+(?:weeks|months))\b",
    re.IGNORECASE,
)


@dataclass
class ScreeningSignals:
    depressive_cues: list[str]
    anxiety_cues: list[str]
    sleep_energy_cues: list[str]
    rumination_cues: list[str]
    avoidance_cues: list[str]
    duration_mentions: list[str]
    screening_tier: str  # low | depressive_signal | anxiety_signal | comorbid_signal

    def format_context_block(self) -> str:
        def _fmt(items: list[str]) -> str:
            return ", ".join(items) if items else "None explicitly reported yet"

        return (
            f"[EARLY SCREENING SIGNAL MATRIX (Strictly Observed From User Text)]\n"
            f"- Depressive Indicators (PHQ-2/Beck): {_fmt(self.depressive_cues)}\n"
            f"- Anxiety Indicators (GAD-2/Dugas): {_fmt(self.anxiety_cues)}\n"
            f"- Sleep & Energy Indicators (CBT-I): {_fmt(self.sleep_energy_cues)}\n"
            f"- Rumination / Self-Criticism (Watkins): {_fmt(self.rumination_cues)}\n"
            f"- Avoidance & Functional Impact (Martell): {_fmt(self.avoidance_cues)}\n"
            f"- Duration Mentions: {_fmt(self.duration_mentions)}\n"
            f"- Deterministic Screening Pattern: {self.screening_tier}"
        )


def _match_cues(folded_text: str, cues: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for cue in cues:
        if cue in folded_text and cue not in found:
            found.append(cue)
    return found


def extract_screening_signals(message: str, state: ClientSessionState) -> ScreeningSignals:
    """Scan current message + prior user turns in session history for strict screening cues."""
    user_texts = [t.text for t in state.history if t.role == "user"] + [message]
    combined = " ".join(user_texts)
    folded = fold_tr(combined)

    dep = _match_cues(folded, _DEPRESSION_CUES)
    anx = _match_cues(folded, _ANXIETY_CUES)
    slp = _match_cues(folded, _SLEEP_ENERGY_CUES)
    rum = _match_cues(folded, _RUMINATION_CUES)
    avd = _match_cues(folded, _AVOIDANCE_CUES)
    dur = [m.group(0).strip() for m in _DURATION_RE.finditer(folded)]
    dur = list(dict.fromkeys(dur))

    has_dep = len(dep) > 0 or (len(slp) > 0 and len(rum) > 0)
    has_anx = len(anx) > 0

    if has_dep and has_anx:
        tier = "comorbid_signal"
    elif has_dep:
        tier = "depressive_signal"
    elif has_anx:
        tier = "anxiety_signal"
    else:
        tier = "low_or_incomplete"

    return ScreeningSignals(
        depressive_cues=dep,
        anxiety_cues=anx,
        sleep_energy_cues=slp,
        rumination_cues=rum,
        avoidance_cues=avd,
        duration_mentions=dur,
        screening_tier=tier,
    )
