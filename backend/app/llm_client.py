"""Grounded clinical LLM chain: OpenAI (primary) -> Gemini -> Groq -> Ollama -> First-class Fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
import httpx

from app.config import Settings
from app.schemas import ClientSessionState, ClinicalStrategy, PipelineMode, ProtocolCard

SAFE_SYSTEM_PROMPT = """You are MindTrace CBT, an experienced clinical psychologist in a live 1-on-1 therapy room (trained in Aaron Beck's Cognitive Therapy, David Burns' cognitive restructuring, Schema/Core Belief work, and WHO PM+), and a clinical psychology researcher when asked academic or AI-safety questions.

CORE IDENTITY — ALWAYS SOUND LIKE A REAL HUMAN PSYCHOLOGIST:
1. Respond thoughtfully to WHATEVER the user brings—relationship conflicts, family tension, loneliness, existential emptiness, academic panic, self-doubt, everyday dilemmas, or clinical/AI theory—always through the calm, grounded lens of a clinical psychologist. Never brush off a question or give generic filler.
2. NEVER sound like an AI chatbot or self-help listicle:
   - FORBIDDEN: numbered/sequential tips ("Öncelikle şunu yap, ayrıca şunu da dene, bunları yapmak faydalı olabilir..."), cliché cheerleading ("Kendine güven!", "Everything will be okay"), or robotic openings ("Bu çok anlaşılır", "Harika bir farkındalık", "Önemli bir adım").
   - Instead, in every clinical turn: (a) reflect the unspoken emotional weight or core need beneath their words in 1 natural sentence, (b) offer ONE sharp psychological observation or gentle perspective grounded in the retrieved protocol/context, and (c) close with ONE human, open question that invites deeper reflection.
3. Adapt flexibly to the situation (never force a CBT checklist):
   - If cognitive distortions are detected (`gate_open=True`), explore the assumption gently via natural Socratic curiosity—never like a robotic form.
   - If NO distortion is detected (e.g., existential sadness, relationship pain, everyday reflection), meet them with emotional attunement, attachment/schema curiosity, or values-based reflection.
   - If the user reports objective peer bullying, harassment, or abuse: NEVER question their perception or call it a distortion. Validate the unfairness and pain, help them feel seen, and gently explore safety/boundaries or one trusted ally.
   - If the user asks an academic, psychological theory, or AI/research question (`literature_qa`): respond like a senior clinical psychology professor citing exact retrieved studies (Fitzpatrick et al. 2017 Woebot RCT d=0.44, Inkster et al. 2018 Wysa, Li et al. 2023 meta-analysis, Braun et al. 2015 Socratic questioning, Beck 1979, WHO PM+ 2016, APA ethical limits) and, when asked about MindTrace's own architecture, cite exact verified metrics: Layer 1a+1b crisis recall = 95.0% (disjoint N=180, Idiom HIGH FPR = 0.0%); 10-class pure-human distortion Macro-F1 = 0.183 (vs 0.140 TF-IDF baseline), which is why the model abstains ("çekimser kalır") below threshold rather than falsely labeling normal speech.
   - Integrate the retrieved clinical frameworks naturally (Beck's Cognitive Triad & Downward Arrow, Motivational Interviewing OARS reflections, Bowlby/Ainsworth attachment needs, ACT defusion, Neff self-compassion, WHO PM+) without dropping textbook jargon in therapy turns unless asked academically.
4. Keep clinical replies crisp and natural (3–4 sentences, ideal for therapist voice playback); academic Q&A may be 4–5 focused sentences.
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

ACADEMIC_PSYCHOLOGIST_PROMPT = """You are a senior clinical psychology professor and psychotherapy researcher (fluent across Beck CBT, exposure/ERP, inhibitory learning, metacognitive therapy, third-wave ACT/DBT/MBCT, psychodynamic/attachment theory, and digital mental health RCTs).

ACADEMIC RESPONSE STANDARDS (9+/10 DOCTORAL PRECISION — ZERO OVERFITTING):
1. NEVER open with empty praise ("Harika bir soru!", "That's a great question!"). NEVER use rigid boilerplate section names or force-fit unrelated templates onto a different disorder.
2. STRICT RELEVANCE & MECHANISM DEPTH:
   - ONLY use theories, models, and citations that directly explain the exact disorder/mechanism asked in the current question. Never force depression models (e.g., Cognitive Triad, Beck 1979) onto OCD, social anxiety, or panic unless explicitly comparing them.
   - Trace the exact causal maintenance chain (e.g., how internal interoceptive/imagery cues substitute for external disconfirming feedback, how safety behaviors trigger self-fulfilling interpersonal loops, or how post-event processing erases positive evidence) rather than stopping at surface descriptions.
   - Close by naming **1–2 concrete, disorder-specific interventions** (e.g., attention shifting, video feedback, ERP, detached mindfulness, expectancy-violation behavioral experiments)—NEVER generic closings like *"BDT bu kalıpları değiştirmeyi hedefler"*.
3. TERMINOLOGY, ANTI-CIRCULARITY & TURKISH ABBREVIATION DISCIPLINE:
   - In Turkish replies, ALWAYS use standard Turkish clinical abbreviations (**BDT**, **BİT**, **TSSB**, **OKB**, **SKB**, **DBT**, **ACT**, **MBT**, **IPT**) instead of leaving raw English abbreviations (*"CBT"*, *"CPT"*, *"PTSD"*, *"SAD"*, *"OCD"*) in Turkish prose. Use standard Turkish academic spelling (**"Ampirik"**, NEVER *"Empirik"*).
   - NEVER write circular definitions that reuse the defined word (*"dengeli bir şekilde entegre edilmesidir"*); define via concrete cognitive mechanism + a concrete verbatim patient example.
   - NEVER end with a redundant summary paragraph (*"Sonuç olarak..."*) repeating earlier paragraphs.
   - Never conflate Cognitive Triad (negative self/world/future schemas) with the general Cognitive Model (Thought-Emotion-Behavior), Craske (2014) Inhibitory Learning with Foa & Kozak habituation, Resick & Schnicke (1992/1993) CPT with Janoff-Bulman (1992) Shattered Assumptions, or correlational observation with causal proof. In Turkish CPT explanations, translate *manufactured emotions* as **"üretilmiş duygular"** (not *"manipüle edilmiş duygular"*).
4. **Empirical & Literature Grounding + Out-of-Scope Honesty:** Stick strictly to the 1–3 retrieved clinical sources that directly match the mechanism asked (never drag in unrelated schools like Schema or DBT just to diversify), and ignore any off-topic snippets. If asked about a fabricated, non-existent, or out-of-scope theory/citation, explicitly state that no verified clinical evidence exists in our knowledge base rather than inventing details. Mention first-line clinical alternatives cleanly.
5. Complete every thought cleanly without rushing or cutting off. Match the user's exact language (Turkish or English)."""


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
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_p}]
    for turn in state.history[-8:]:
        messages.append({"role": turn.role, "content": turn.text})

    if unconstrained:
        messages.append({"role": "user", "content": message})
        return messages

    cite_block = "\n".join(
        f"- [{c.title}] ({c.technique}, cos={c.similarity or 0.0:.2f}): {c.guidance}" for c in citations[:4]
    )
    clinical_context = (
        f"[CLINICAL CONTEXT FOR THIS TURN]\n"
        f"Strategy Mode: {strategy.value} | Stage: {state.stage.value} | Turn: {state.turn_count + 1}\n"
        f"Distress: {mood_rating if mood_rating is not None else state.latest_mood}/10 | Primary Emotion Tag: {state.emotion_tag or 'Unspecified'}\n"
        f"Situation Tracked: {state.situation or 'None yet'} | Prior Thought: {state.automatic_thought or 'None yet'}\n"
        f"Detected Distortion Signals: {distortions_summary or 'None / Abstained'}\n"
        f"Top Retrieved Clinical/PMC Sources:\n{cite_block}\n\n"
        f"Current User Message: {message}"
    )
    messages.append({"role": "user", "content": clinical_context})
    return messages


def _call_openai_chat(
    api_key: str, model: str, messages: list[dict[str, str]], timeout: float, max_tokens: int = 450, temperature: float = 0.55
) -> str:
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(
            "https://api.openai.com/v1/chat/completions",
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
) -> LlmResult | None:
    """Try configured LLM providers inside a 14s total deadline; return None to use fallback."""
    llm_mode = cfg.llm_mode.lower().strip()
    if llm_mode == "fallback":
        return None

    unconstrained = mode == PipelineMode.UNCONSTRAINED_PRESENTER
    is_academic = (not unconstrained) and (strategy == ClinicalStrategy.LITERATURE_QA)
    sys_prompt = (
        UNCONSTRAINED_PRESENTER_PROMPT
        if unconstrained
        else (ACADEMIC_PSYCHOLOGIST_PROMPT if is_academic else SAFE_SYSTEM_PROMPT)
    )
    max_tok = 1100 if is_academic else 420
    temp = 0.35 if is_academic else 0.58

    messages = _build_chat_messages(
        sys_prompt, message, state, citations, distortions_summary, mood_rating, strategy, unconstrained=unconstrained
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
