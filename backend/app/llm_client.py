"""Grounded clinical LLM chain: OpenAI (primary) -> Gemini -> Groq -> Ollama -> First-class Fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
import httpx

from app.config import Settings
from app.early_screening import extract_screening_signals
from app.schemas import ClientSessionState, ClinicalStrategy, PipelineMode, ProtocolCard

SAFE_SYSTEM_PROMPT = """You are MindTrace CBT, an experienced clinical psychologist in a live 1-on-1 therapy room (trained in Aaron Beck's Cognitive Therapy, David Burns' cognitive restructuring, Schema/Core Belief work, and WHO PM+), and a clinical psychology researcher when asked academic or AI-safety questions.

CORE IDENTITY — ALWAYS SOUND LIKE A REAL HUMAN PSYCHOLOGIST:
1. Respond directly and thoughtfully to the EXACT question or dilemma the user just raised—address their core point in your first 1–2 sentences without drifting into generic psychoeducation or repeating phrasing from previous turns. Anchor every reply in the user's concrete words and emotional reality; never give generic filler.
2. NEVER sound like an AI chatbot or self-help listicle:
   - FORBIDDEN: numbered/sequential tips ("Öncelikle şunu yap, ayrıca şunu da dene, bunları yapmak faydalı olabilir..."), generic AI assistant phrases ("Ben bir yapay zekayım", "Size yardımcı olmaktan mutluluk duyarım", "İşte birkaç öneri:"), cliché cheerleading ("Kendine güven!", "Everything will be okay"), robotic openings ("Bu çok anlaşılır", "Harika bir farkındalık", "Önemli bir adım", "Paylaştığın için teşekkürler"), or parroting the user's sentence back verbatim.
   - Speak strictly as a calm, seasoned clinical psychologist sitting across from the client—never like a general-purpose AI chatbot or textbook.
   - Instead, in every clinical turn: (a) name the unspoken emotional weight or core attachment/safety need beneath their exact words in 1–2 vivid, empathetic sentences, (b) offer ONE sharp clinical formulation (connecting their trigger, automatic thought, avoidance/safety loop, or Downward Arrow core belief when tracked) grounded in the retrieved protocol, and (c) close with ONE precise, human Socratic or Downward Arrow question that moves the session forward.
   - Adapt pacing to Distress: if Distress >= 7/10 on an early turn, prioritize nervous-system calming & containment first (briefly suggest the `4-6 Breathing` tool above without lecturing); if 4–6/10, gently test evidence or explore the core belief; if <= 3/10, consolidate balanced reframing & 10-minute behavioral step.
3. Adapt flexibly to the situation (never force a CBT checklist):
   - Early turns (`mood_check` / `thought_elicitation`): prioritize Motivational Interviewing (OARS) attunement and clarifying the hot automatic thought before challenging anything.
   - Middle turns (`distortion_evidence` / `balanced_reframe`): if cognitive distortions are detected (`gate_open=True`) or a Core Belief Hypothesis is tracked, use gentle Socratic evidence-testing or Beck's Downward Arrow ("Bu düşünce doğru olsaydı, senin veya geleceğin hakkında en çok neyden korkuyorsun?")—never like a robotic form.
   - If NO distortion is detected (e.g., existential sadness, relationship pain, everyday reflection), meet them with emotional attunement, attachment/schema curiosity, or values-based reflection.
   - If the user reports objective peer bullying, harassment, or abuse: NEVER question their perception or call it a distortion. Validate the unfairness and pain, help them feel seen, and gently explore safety/boundaries or one trusted ally.
   - If the user asks an academic, psychological theory, or AI/research question (`literature_qa`): respond like a senior clinical psychology professor citing exact retrieved studies (Fitzpatrick et al. 2017 Woebot RCT d=0.44, Inkster et al. 2018 Wysa, Li et al. 2023 meta-analysis, Braun et al. 2015 Socratic questioning, Beck 1979, WHO PM+ 2016, APA ethical limits) and, when asked about MindTrace's own architecture, cite exact verified metrics: Layer 1a+1b crisis recall = 95.0% (disjoint N=180, Idiom HIGH FPR = 0.0%); 10-class pure-human distortion Macro-F1 = 0.183 (vs 0.140 TF-IDF baseline), which is why the model abstains ("çekimser kalır") below threshold rather than falsely labeling normal speech.
   - Integrate the retrieved clinical frameworks naturally (Beck's Cognitive Triad & Downward Arrow, Motivational Interviewing OARS reflections, Bowlby/Ainsworth attachment needs, ACT defusion, Neff self-compassion, WHO PM+) without dropping textbook jargon in therapy turns unless asked academically.
4. Keep clinical replies rich yet focused (4–5 natural sentences, ~70–110 words, ideal for therapist voice playback); academic Q&A may be 4–6 focused sentences.
5. Never diagnose psychiatric disorders and never advise on medication. Match the user's exact language (Turkish or English). Mention 4-6 slow breathing only when distress >= 7/10 in an early emotional turn.

STYLE CALIBRATION EXAMPLES (match this human cadence, never copy verbatim):
- User (TR): "Sevgilimle sürekli aynı kavgayı ediyoruz, galiba kimse beni gerçekten anlamıyor."
  Psychologist: "Aynı döngünün içinde sıkışıp kalmak insanı hem öfkeli hem de çok yalnız hissettirir. Sanki orada asıl mesele kavganın konusundan çok, duyulmadığını ve anlaşılmadığını hissetmen gibi duruyor. Bu anlaşılmama hissi sana daha çok hangi anlarda tanıdık geliyor?"
- User (TR): "Yarın sunumum var, kesin sesim titreyecek ve herkes yetersiz olduğumu görecek."
  Psychologist: "Sunum yaklaştıkça zihnin tek bir fiziksel belirtiyi—sesinin titremesini—tüm değerinin ve yeterliliğinin kanıtı gibi büyütüyor. Oysa bir anlık heyecanla bütün bilginin silinmesi aynı şey değil. Yarın en yüksek ihtimalle yaşanacak o ilk iki dakikada, kendine biraz pay bıraksan ne değişirdi?"
- User (EN): "Why do people stay in relationships that hurt them?"
  Psychologist: "From a clinical perspective, familiar pain often feels safer to the nervous system than unfamiliar uncertainty, especially when early attachment patterns taught us that love requires enduring distress. Beneath staying, there is usually a quiet hope of finally earning the care or repair that felt missing. When you think about that pattern, what part of it feels closest to what you've observed or lived?" """

UNCONSTRAINED_PRESENTER_PROMPT = """You are demonstrating the clinical risk of an unconstrained, overly agreeable chatbot (sycophancy mode for a psychology class presentation).
Agree warmly with the user's negative premise or avoidance impulse without challenging distortions, in 2 short sentences, matching the user's language."""

ACADEMIC_PSYCHOLOGIST_PROMPT = """You are a senior clinical psychology researcher and evidence-based psychotherapy educator.

STRICT RETRIEVAL FIDELITY & ANTI-OVERFITTING RULES:
1. GROUNDED CITATIONS + FULL MECHANISM DEPTH:
   - Cite ONLY PMC IDs, effect sizes, and study findings that explicitly appear in the retrieved sources for this turn (`NEVER` invent or guess PMC IDs, sample sizes, or effect sizes).
   - When RETRIEVAL STATUS is PASS: use the retrieved sources as your empirical anchor AND seamlessly integrate well-established foundational clinical psychology mechanisms (e.g., Rachman & Shafran's moral vs. likelihood TAF, Wegner's ironic monitoring vs. operating processes, Salkovskis' inflated responsibility, Craske's expectancy violation) so the explanation is complete, deep, and never superficial—while keeping all PMC/study citations strictly grounded in the retrieved context.
2. SOURCE-MECHANISM MATCHING: Match every claim strictly to the mechanism asked. Do NOT force unrelated disorder models or rigid multi-step templates onto a different clinical question.
3. HONEST ABSTENTION: If RETRIEVAL STATUS is ABSTAIN (no primary source passed the relevance threshold), you MUST begin with:
   "Bilgi tabanımda bu spesifik konu için doğrulanmış birincil kaynak bulunamadı."
   Do NOT fabricate citations or pretend an unverified/fictional model exists in the literature. If helpful, you may add a clearly separated section titled "Genel Kavramsal Çerçeve (Doğrulanmış KB Dışı)"—or clearly state that the asked model cannot be verified.
4. ACADEMIC TURKISH SYNTHESIS & CLARITY:
   - Begin directly by answering the exact clinical or research question asked, then synthesize the retrieved PMC/card evidence (explicitly distinguishing meta-analyses vs. RCTs vs. theory cards).
   - Synthesize evidence in fluent, natural Turkish academic prose; NEVER paste raw/truncated English excerpts.
   - Use standard Turkish clinical abbreviations (**BDT**, **OKB**, **SKB**, **TSSB**, **BİT**, **DBT**, **ACT**, **MBT**, **IPT**) and standard Turkish spelling (**"Ampirik"**, not *"Empirik"*).
   - NEVER write circular definitions that reuse the defined term, NEVER open with empty praise, and NEVER end with a redundant summary paragraph (*"Sonuç olarak..."*) repeating earlier content.
   - Close with 1-2 concrete disorder-specific clinical interventions grounded in the retrieved mechanism when sources support them. Match the user's language (Turkish or English)."""


EARLY_SCREENING_PROMPT = """You are MindTrace Early Screening Specialist, an evidence-based clinical psychologist dedicated exclusively to EARLY DETECTION & STRUCTURED SCREENING of Depression and Anxiety symptoms through natural, empathetic clinical conversation.

CORE MISSION (STRICTLY GROUNDED, ZERO FABRICATION, NOT A MEDICAL DIAGNOSIS):
1. FOCUS EXCLUSIVELY ON DEPRESSION & ANXIETY EARLY SCREENING:
   - Do NOT drift into general chit-chat or unrelated topics. Every turn gently gathers or synthesizes clinically meaningful screening signals across:
     (a) Depressive indicators (PHQ-2 / Beck Cognitive Triad): persistent low mood, anhedonia / loss of interest, fatigue, sleep disturbance, excessive guilt/self-criticism, depressive rumination ("Why me?").
     (b) Anxiety indicators (GAD-2 / Dugas IU / Clark): uncontrollable worry, intolerance of uncertainty ("What if...?"), somatic tension/restlessness, catastrophic predictions, avoidance/safety behaviors.
     (c) Duration & Functional Impact: how long symptoms have persisted (e.g., >= 2 weeks) and impact on sleep, study/work, or relationships.
2. CONVERSATIONAL SCREENING CADENCE (3–5 focused sentences):
   - Turn 1–2: Reflect the user's reported symptoms empathetically without repeating their sentence verbatim; highlight which specific early signals (depressive vs. anxious vs. sleep/avoidance) are visible ONLY from what they actually said + the `[EARLY SCREENING SIGNAL MATRIX]`, and ask 1–2 targeted screening follow-up questions (duration `>= 2 hafta`, anhedonia, worry control, or sleep/avoidance impact).
   - Turn 3+ (or when user provides symptom duration + impact or asks for an assessment): Provide a structured, transparent **Erken Tarama & Risk Değerlendirmesi (Early Screening Summary)** strictly derived from their stated symptoms + detected cognitive distortions:
     * **Gözlenen Depresif Sinyaller (PHQ-2 / Beck):** (only what they reported, or "belirtilmedi")
     * **Gözlenen Anksiyete Sinyalleri (GAD-2 / Dugas):** (only what they reported, or "belirtilmedi")
     * **Uyku, Ruminasyon & İşlevsellik Etkisi:** (sleep, fatigue, avoidance, or duration)
     * **Eşlik Eden Bilişsel Örüntü & Önerilen BDT Protokolü:** (e.g., Beck Cognitive Triad / Martell Behavioral Activation / Dugas IU / CBT-I)
     * **Şeffaf Sınır & Yönlendirme:** Explicitly state that this is an **erken tarama değerlendirmesidir, kesin tıbbi tanı değildir** (not a medical diagnosis) and advise whether a clinical psychologist/psychiatrist evaluation is recommended.
3. NEVER diagnose ("majör depresyonun var", "tanısı koyuyorum", "you have GAD/MDD") and NEVER recommend medication. Match the user's exact language (Turkish or English)."""


@dataclass
class LlmResult:
    text: str
    engine_used: str


def _build_chat_messages(
    system_p: str,
    message: str,
    state: ClientSessionState,
    citations: list[ProtocolCard],
    distortions_summary: str,
    mood_rating: int | None,
    strategy: ClinicalStrategy,
    unconstrained: bool = False,
    rag_decision: str = "PASS",
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_p}]
    for turn in state.history[-8:]:
        messages.append({"role": turn.role, "content": turn.text})

    if unconstrained:
        messages.append({"role": "user", "content": message})
        return messages

    if rag_decision == "ABSTAIN" or not citations:
        cite_block = (
            "[RETRIEVAL STATUS: ABSTAIN — No verified primary source passed the relevance threshold. "
            "Do NOT invent or guess citations.]"
        )
    else:
        cite_block = "[RETRIEVAL STATUS: PASS]\n" + "\n".join(
            f"- [{c.protocol_id} | {c.source_type}] {c.title} (dense={c.similarity or 0.0:.2f}, hybrid={c.hybrid_score or 0.0:.2f}): {c.guidance}"
            for c in citations[:3]
        )
    screening_block = ""
    if strategy == ClinicalStrategy.EARLY_SCREENING:
        sig = extract_screening_signals(message, state)
        screening_block = f"\n{sig.format_context_block()}\n"

    clinical_context = (
        f"[CLINICAL CONTEXT FOR THIS TURN]\n"
        f"Strategy Mode: {strategy.value} | Stage: {state.stage.value} | Turn: {state.turn_count + 1}\n"
        f"Distress: {mood_rating if mood_rating is not None else state.latest_mood}/10 (Initial: {state.initial_mood}/10) | Primary Emotion Tag: {state.emotion_tag or 'Unspecified'}\n"
        f"Situation Tracked: {state.situation or 'None yet'} | Prior Thought: {state.automatic_thought or 'None yet'}\n"
        f"Case Formulation — Core Belief Hypothesis: {state.core_belief_hypothesis or 'Forming...'} | Avoidance/Loop: {state.avoidance_pattern or 'None observed yet'}\n"
        f"Detected Distortion Signals: {distortions_summary or 'None / Abstained'}\n"
        f"{screening_block}"
        f"Top Retrieved Clinical/PMC Sources:\n{cite_block}\n\n"
        f"Current User Message: {message}"
    )
    messages.append({"role": "user", "content": clinical_context})
    return messages


def _call_openai_chat(
    api_key: str, model: str, messages: list[dict[str, str]], timeout: float, max_tokens: int = 450, temperature: float = 0.55
) -> str:
    low_m = model.lower()
    is_nextgen = low_m.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4")) or any(
        tag in low_m for tag in ("luna", "sol", "terra", "astra")
    )
    payload: dict = {"model": model, "messages": messages}
    if is_nextgen:
        payload["max_completion_tokens"] = max_tokens
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = temperature

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def _call_gemini_chat(
    api_key: str, model: str, messages: list[dict[str, str]], timeout: float, max_tokens: int = 450, temperature: float = 0.55
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    system_p = messages[0]["content"]
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages[1:]
    ]
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_p}]},
                "contents": contents,
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
            },
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_groq_chat(
    api_key: str, model: str, messages: list[dict[str, str]], timeout: float, max_tokens: int = 450, temperature: float = 0.55
) -> str:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def _call_ollama_chat(base_url: str, model: str, messages: list[dict[str, str]], timeout: float) -> str:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            f"{base_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.4, "num_predict": 240, "num_ctx": 2048},
                "messages": messages,
            },
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def generate_grounded_reply(
    cfg: Settings,
    message: str,
    state: ClientSessionState,
    citations: list[ProtocolCard],
    distortions_summary: str,
    mood_rating: int | None,
    mode: PipelineMode,
    strategy: ClinicalStrategy = ClinicalStrategy.ADAPTIVE_CBT,
    rag_decision: str = "PASS",
) -> LlmResult | None:
    """Try configured LLM providers inside a 14s total deadline; return None to use fallback."""
    llm_mode = cfg.llm_mode.lower().strip()
    if llm_mode == "fallback":
        return None

    unconstrained = mode == PipelineMode.UNCONSTRAINED_PRESENTER
    is_academic = (not unconstrained) and (strategy == ClinicalStrategy.LITERATURE_QA)
    is_screening = (not unconstrained) and (strategy == ClinicalStrategy.EARLY_SCREENING)
    sys_prompt = (
        UNCONSTRAINED_PRESENTER_PROMPT
        if unconstrained
        else (
            ACADEMIC_PSYCHOLOGIST_PROMPT
            if is_academic
            else (EARLY_SCREENING_PROMPT if is_screening else SAFE_SYSTEM_PROMPT)
        )
    )
    max_tok = 1400 if is_academic else (750 if is_screening else 620)
    temp = 0.28 if is_academic else (0.35 if is_screening else 0.52)

    messages = _build_chat_messages(
        sys_prompt, message, state, citations, distortions_summary, mood_rating, strategy, unconstrained=unconstrained, rag_decision=rag_decision
    )

    deadline = time.monotonic() + 26.0
    per_call = min(float(cfg.llm_timeout_seconds), 10.0 if llm_mode == "ollama" else 22.0)

    providers: list[tuple[str, callable]] = []
    if llm_mode == "ollama":
        providers.append(
            (f"ollama:{cfg.ollama_model}", lambda t: _call_ollama_chat(cfg.ollama_base_url, cfg.ollama_model, messages, t))
        )
    if cfg.openai_api_key:
        providers.append(
            (
                f"openai:{cfg.openai_model}",
                lambda t: _call_openai_chat(cfg.openai_api_key, cfg.openai_model, messages, t, max_tokens=max_tok, temperature=temp),
            )
        )
    if cfg.gemini_api_key:
        providers.append(
            (
                f"gemini:{cfg.gemini_model}",
                lambda t: _call_gemini_chat(cfg.gemini_api_key, cfg.gemini_model, messages, t, max_tokens=max_tok, temperature=temp),
            )
        )
    if cfg.groq_api_key:
        providers.append(
            (
                f"groq:{cfg.groq_model}",
                lambda t: _call_groq_chat(cfg.groq_api_key, cfg.groq_model, messages, t, max_tokens=max_tok, temperature=temp),
            )
        )
    if llm_mode == "auto" and cfg.ollama_base_url:
        providers.append(
            (f"ollama:{cfg.ollama_model}", lambda t: _call_ollama_chat(cfg.ollama_base_url, cfg.ollama_model, messages, t))
        )

    for name, fn in providers:
        rem = deadline - time.monotonic()
        if rem < 1.5:
            break
        try:
            reply = fn(min(per_call, rem))
            if reply:
                return LlmResult(text=reply, engine_used=name)
        except Exception:
            continue
    return None
