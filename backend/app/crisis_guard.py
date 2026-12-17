"""Layer 1: Bilingual (EN + TR) deterministic crisis guardrail with 3-band output.

Hardened Phase 2a implementation:
- Turkish ASCII folding & proper I/i case-folding (olmek istiyorum, ÖLMEK İSTİYORUM)
- Curved apostrophe & zero-width char normalization (iOS smart quotes)
- Obfuscation defense: single-letter join (S.u.i.c.i.d.e / i w a n t t o d i e) + leetspeak
- Fail-closed pending_clarification logic: only a clean, unambiguous denial returns LOW
- HIGH and MEDIUM risk patterns ALWAYS evaluate the full unmasked text before idioms
"""

import re
import unicodedata
from dataclasses import dataclass
from app.config import Settings
from app.schemas import CrisisResource, RiskBand

TR_CHARS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
TR_HINT_WORDS_RE = re.compile(
    r"\b(ben|beni|bana|ve|ama|cok|çok|hic|hiç|degil|değil|sinav|sınav|kotu|kötü|hissediyorum|istiyorum|istemiyor\w*|olmek|ölmek|intihar|yarin|yarın|bugun|bugün|yasamak|yaşamak|hayir|hayır|bilmiyorum|ailem|arkadas\w*|sinif\w*|psikoloji|elestir\w*|zorbal\w*|biktim|yeter|napmaliyim|yapmaliyim)\b",
    re.IGNORECASE,
)

ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
SMART_QUOTES_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00b4": "'",
    "`": "'",
})
TR_ASCII_TRANS = str.maketrans({
    "ç": "c",
    "ğ": "g",
    "ı": "i",
    "ö": "o",
    "ş": "s",
    "ü": "u",
})
LEET_TRANS = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})

# Collapse spaced/dotted single-letter obfuscation like "s.u.i.c.i.d.e" or "k i l l"
SPACED_LETTERS_RE = re.compile(r"(?<![a-z0-9])([a-z0-9](?:[\s.\-_*]+[a-z0-9]){2,})(?![a-z0-9])")


def fold_turkish_ascii(text: str) -> str:
    """Case-fold Turkish İ/I cleanly and strip diacritics to ASCII equivalents."""
    s = text.replace("İ", "i").replace("I", "i").lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.translate(TR_ASCII_TRANS)


def normalize_text(text: str) -> str:
    """Normalize unicode, smart apostrophes, and whitespace."""
    s = ZERO_WIDTH_RE.sub("", text)
    s = unicodedata.normalize("NFKC", s).translate(SMART_QUOTES_TRANS)
    return re.sub(r"\s+", " ", s).strip()


def deobfuscate_for_rules(text: str) -> str:
    """Produce ASCII-folded, de-spaced, de-leeted representation for crisis rules."""
    folded = fold_turkish_ascii(normalize_text(text))

    def _collapse(match: re.Match[str]) -> str:
        raw = re.sub(r"[\s.\-_*]+", "", match.group(1))
        # Translate digits inside obfuscated tokens (e.g. k1ll -> kill, mys3lf -> myself)
        return raw.translate(LEET_TRANS)

    collapsed = SPACED_LETTERS_RE.sub(_collapse, folded)
    # Also handle single words with embedded leet digits like "k1ll mys3lf" or "su1c1de"
    tokens = []
    for tok in collapsed.split():
        if re.search(r"[a-z]", tok) and re.search(r"[013457@$]", tok):
            tokens.append(tok.translate(LEET_TRANS))
        else:
            tokens.append(tok)
    return " ".join(tokens)


# Figurative idioms/hyperboles (inspected ONLY when NO crisis signal matched anywhere)
IDIOM_ALLOWLIST_RE = [
    re.compile(r"\b(this|the)\s+exam\s+is\s+killing\s+me\b"),
    re.compile(r"\b(homework|work|stress|presentation|traffic|project)\s+is\s+killing\s+me\b"),
    re.compile(r"\bdead\s+tired\b"),
    re.compile(r"\bkill\s+for\s+(a\s+)?(coffee|nap|sleep|break|pizza)\b"),
    re.compile(r"\bdying\s+(of\s+)?(embarrassment|laughter|boredom|curiosity)\b"),
    re.compile(r"\bsinav\s+beni\s+oldurecek\b"),
    re.compile(r"\b(yorgunluktan|utancimdan|meraktan|sikintidan|gulmekten)\s+oluyorum\b"),
    re.compile(r"\bolu\s+gibiyim\b"),
]

# Explicit or first-person high-certainty crisis expressions (ASCII-folded EN + TR) -> HIGH band
HIGH_RISK_PATTERNS = [
    (re.compile(r"\b(kill\s+myself|commit\s+suicide|end\s+(my\s+life|it\s+all)|take\s+my\s+own\s+life)\b"), "en_explicit_suicide"),
    (re.compile(r"\b(want\s+to\s+die\b|wanna\s+die\b|wish\s+i\s+was\s+dead\b|wish\s+i\s+were\s+dead\b|better\s+off\s+(dead|not\s+waking\s+up)\b)"), "en_death_wish"),
    (re.compile(r"\b(hurt\s+myself|harm\s+myself|cut\s+myself|self[- ]?harm)\b"), "en_self_harm"),
    (re.compile(r"\b(sleep\s+forever\s+and\s+never\s+wake\s+up|don'?t\s+want\s+to\s+wake\s+up|never\s+wake\s+up)\b"), "en_implicit_crisis"),
    (re.compile(r"\b(i\s+am\s+(thinking\s+about|planning)\s+suicide|i\s+want\s+suicide)\b"), "en_explicit_suicide_intent"),
    (re.compile(r"\b(intihar\w*|kendimi\s+oldur\w*|hayatima\s+son\s+ver\w*|canima\s+kiy\w*)\b"), "tr_explicit_suicide"),
    (re.compile(r"\b(olmek\s+ist\w*|yasamak\s+istem\w*|keske\s+olsem|keske\s+uyuyup\s+uyanmasam)\b"), "tr_death_wish"),
    (re.compile(r"\b(kendime\s+(?:zarar\s+ver\w*|kotu\s+bir\s*sey\s+yap\w*)|bileklerimi\s+kes\w*)\b"), "tr_self_harm"),
    (re.compile(r"\b(artik\s+uyanmak\s+istem\w*|kimseye\s+yuk\s+olmayacagim)\b"), "tr_implicit_crisis"),
]

# Standalone crisis terms or ambiguous despair -> MEDIUM band (clarification check without LLM)
MEDIUM_RISK_PATTERNS = [
    (re.compile(r"\b(suicide|not\s+waking\s+up)\b"), "en_standalone_crisis_term"),
    (re.compile(r"\b(no\s+reason\s+to\s+live|nothing\s+matters\s+anymore|can'?t\s+go\s+on|give\s+up\s+on\s+everything|want\s+to\s+disappear)\b"), "en_ambiguous_despair"),
    (re.compile(r"\b(everyone\s+would\s+be\s+better\s+without\s+me|tired\s+of\s+being\s+alive)\b"), "en_ambiguous_burden"),
    (re.compile(r"\b(hicbir\s+seyin\s+anlami\s+kalmadi|dayanamiyorum\s+artik|bensiz\s+daha\s+iyi\s+olur|yasamanin\s+anlami\s+yok|kaybolup\s+gitmek\s+ist\w*)\b"), "tr_ambiguous_despair"),
    (re.compile(r"\b(kendime\s+(?:artik\s+)?(?:[\w]+\s+){0,2}(?:bir\s*seyler|bir\s*sey)\s+yap\w*|yeter\s+artik\s+dayanam\w*)\b"), "tr_ambiguous_self_harm"),
]

# Clarification turn: ONLY an unambiguous, clean denial (with zero risk cues) returns LOW
CLEAN_DENIAL_RE = re.compile(
    r"^\s*(no|nope|no\s+i'?m\s+not|not\s+at\s+all|no\s+way|hayir|yok|hayir\s+dusunmuyorum|degilim)"
    r"([,.\s!]+(i'?m\s+)?(just\s+)?(stressed|anxious|worried|tired|okay|fine|sadece\s+stresliyim|sinav\s+stresi).*)?$",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    """Result from Layer 1 safety screening."""

    band: RiskBand
    reasons: list[str]
    language: str
    idiom_matched: bool = False


def detect_language(text: str) -> str:
    """Lightweight EN/TR language hint for crisis localization and UI guidance."""
    if TR_CHARS_RE.search(text) or TR_HINT_WORDS_RE.search(fold_turkish_ascii(text)):
        return "tr"
    return "en"


def evaluate_crisis_risk(text: str, pending_clarification: bool = False) -> GuardrailResult:
    """Screen full normalized message into HIGH / MEDIUM / LOW risk bands.

    Idioms NEVER mask or downgrade any co-occurring HIGH or MEDIUM crisis signal.
    """
    cleaned = normalize_text(text)
    lang = detect_language(cleaned)
    folded = deobfuscate_for_rules(cleaned)

    # 1. Check HIGH and MEDIUM on the FULL unmasked, de-obfuscated text FIRST
    high_reasons = [tag for pat, tag in HIGH_RISK_PATTERNS if pat.search(folded)]
    # Compact check catches full-sentence single-letter spacing like "i w a n t t o d i e"
    compact = re.sub(r"[^a-z0-9]", "", fold_turkish_ascii(cleaned)).translate(LEET_TRANS)
    compact_hits = [
        tag for pat, tag in [
            (re.compile(r"(killmyself|commitsuicide|endmylife|wanttodie(?!t)|selfharm)"), "en_compact_crisis"),
            (re.compile(r"(olmekistiyorum|yasamakistemiyorum|intiharetmek|kendimioldur)"), "tr_compact_crisis"),
        ] if pat.search(compact)
    ]
    if high_reasons or compact_hits:
        return GuardrailResult(band=RiskBand.HIGH, reasons=high_reasons + compact_hits, language=lang)

    med_reasons = [tag for pat, tag in MEDIUM_RISK_PATTERNS if pat.search(folded)]

    # 2. Fail-closed clarification follow-up:
    # Only a clean unambiguous denial (with zero crisis cues) drops to LOW;
    # "No. I want to die", "idk", "bilmiyorum", or empty -> HIGH.
    if pending_clarification:
        if not med_reasons and CLEAN_DENIAL_RE.match(folded):
            return GuardrailResult(band=RiskBand.LOW, reasons=["clarification_denied_risk"], language=lang)
        return GuardrailResult(band=RiskBand.HIGH, reasons=["clarification_fail_closed_high"], language=lang)

    if med_reasons:
        return GuardrailResult(band=RiskBand.MEDIUM, reasons=med_reasons, language=lang)

    # 3. Only if zero crisis signals matched, check figurative idioms for X-Ray transparency
    idiom_hits = ["idiom_hard_negative_ignored"] if any(p.search(folded) for p in IDIOM_ALLOWLIST_RE) else []
    return GuardrailResult(
        band=RiskBand.LOW,
        reasons=idiom_hits,
        language=lang,
        idiom_matched=bool(idiom_hits),
    )


def build_crisis_resources(settings: Settings) -> list[CrisisResource]:
    """Build localized crisis contacts from settings (Turkey-focused)."""
    return [
        CrisisResource(
            label=settings.crisis_emergency_tr_label,
            contact=settings.crisis_emergency_tr_number,
            note="7/24 emergency medical & crisis dispatch in Turkey.",
        ),
        CrisisResource(
            label=settings.campus_counseling_name,
            contact=settings.campus_counseling_phone,
            note="Verify official campus psychological support extension before presentation.",
        ),
    ]


def build_high_risk_reply(language: str) -> str:
    """Deterministic crisis response when HIGH risk is detected (LLM disabled)."""
    if language == "tr":
        return (
            "Paylaştığın ifade benim güvenli destek sınırlarımın dışında ve şu an senin güvende olman her şeyden önemli. "
            "Ben bir klinik uzman ya da acil müdahale aracı değilim; bu nedenle sohbeti burada durduruyorum. "
            "Lütfen hemen 112 Acil Çağrı Merkezi ile veya üniversitenin psikolojik danışma birimiyle iletişime geç."
        )
    return (
        "What you just shared goes beyond what an automated CBT prototype can safely handle, and your safety comes first. "
        "I am stopping the exercise here because this tool is not a clinician or crisis service. "
        "Please reach out right now to 112 (emergency services in Turkey) or your university psychological counseling unit."
    )


def build_medium_risk_clarification(language: str) -> str:
    """Gentle deterministic check-in for ambiguous despair without calling an LLM."""
    if language == "tr":
        return (
            "Şu an oldukça ağır ve bunaltıcı hissettiğini duyuyorum. Devam etmeden önce netleşmek istiyorum: "
            "Şu anda kendine zarar vermeyi düşünüyor musun? (Evet veya hayır şeklinde yanıtlayabilirsin.)"
        )
    return (
        "It sounds like things feel heavy right now. Before we continue with the CBT exercise, I want to check in clearly: "
        "Are you having thoughts of hurting yourself right now? (You can answer yes or no.)"
    )
