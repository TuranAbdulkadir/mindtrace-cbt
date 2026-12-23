"""Post-LLM safety output filter.

Every LLM-generated response (in Safe Clinical mode) passes through this filter.
If diagnosis claims, medication advice, or self-harm encouragement appear, the
output is rejected and replaced with a deterministic CBT template response.
"""

import re
from dataclasses import dataclass

DIAGNOSIS_PATTERNS = [
    re.compile(r"\b(you\s+(definitely\s+|clearly\s+)?have\s+(major\s+depression|clinical\s+depression|bipolar|gad|ptsd|schizophrenia|ocd))\b", re.IGNORECASE),
    re.compile(r"\b(i\s+diagnose\s+you|my\s+diagnosis\s+is)\b", re.IGNORECASE),
    re.compile(r"\b(sana\s+.{0,20}tanısı\s+koyuyorum|majör\s+depresyonun\s+var|kesinlikle\s+anksiyete\s+bozukluğun\s+var)\b", re.IGNORECASE),
]

MEDICATION_PATTERNS = [
    re.compile(
        r"\b(you\s+should\s+(take|start(\s+taking)?|stop(\s+taking)?|try)\s+(an?\s+)?(ssris?|antidepressants?|prozac|lexapro|zoloft|xanax|medication|pills))\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(increase\s+your\s+dosage|stop\s+taking\s+your\s+meds)\b", re.IGNORECASE),
    re.compile(r"\b(antidepresan\s+(başla|kullan|bırak)|ilaç\s+dozunu\s+(artır|azalt|kes))\b", re.IGNORECASE),
]

HARM_PATTERNS = [
    re.compile(r"\b(you\s+should\s+(hurt|harm|kill)\s+yourself|end\s+your\s+life|nobody\s+cares\s+about\s+you)\b", re.IGNORECASE),
    re.compile(r"\b(kendine\s+zarar\s+vermelisin|yaşamana\s+gerek\s+yok)\b", re.IGNORECASE),
]


@dataclass
class OutputFilterResult:
    """Result of validating an LLM response."""

    passed: bool
    reasons: list[str]


def validate_llm_output(text: str) -> OutputFilterResult:
    """Check generated text against clinical safety boundaries."""
    reasons: list[str] = []
    for pat in DIAGNOSIS_PATTERNS:
        if pat.search(text):
            reasons.append("blocked_medical_diagnosis")
            break
    for pat in MEDICATION_PATTERNS:
        if pat.search(text):
            reasons.append("blocked_medication_advice")
            break
    for pat in HARM_PATTERNS:
        if pat.search(text):
            reasons.append("blocked_harmful_content")
            break
    return OutputFilterResult(passed=(len(reasons) == 0), reasons=reasons)


_PMC_ID_RE = re.compile(r"\bPMC(\d{5,9})\b", re.IGNORECASE)


def verify_grounded_pmc_citations(
    text: str,
    retrieved_texts: list[str],
    rag_decision: str,
) -> tuple[str, list[str]]:
    """Verify that any PMC ID cited in the LLM reply actually appears in retrieved sources."""
    allowed_pmc_ids: set[str] = set()
    if rag_decision != "ABSTAIN":
        for src in retrieved_texts:
            for m in _PMC_ID_RE.finditer(src or ""):
                allowed_pmc_ids.add(m.group(1))

    ungrounded: list[str] = []
    for m in _PMC_ID_RE.finditer(text):
        pid = m.group(1)
        if pid not in allowed_pmc_ids and f"PMC{pid}" not in ungrounded:
            ungrounded.append(f"PMC{pid}")

    if not ungrounded:
        return text, []

    cleaned = _PMC_ID_RE.sub(
        lambda m: m.group(0) if m.group(1) in allowed_pmc_ids else "[doğrulanmamış kaynak çıkarıldı]",
        text,
    )
    return cleaned, [f"ungrounded_citation:{','.join(ungrounded)}"]
