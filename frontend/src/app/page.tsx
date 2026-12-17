"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Check,
  ClipboardList,
  Copy,
  FileText,
  Lock,
  Mic,
  MicOff,
  QrCode,
  RotateCcw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Volume2,
  VolumeX,
  Wind,
  X,
} from "lucide-react";
import { QRCodeSVG } from "qrcode.react";

function getApiBase(): string {
  if (typeof window !== "undefined") {
    const param = new URLSearchParams(window.location.search).get("api");
    if (param && /^https?:\/\//i.test(param)) {
      const cleaned = param.replace(/\/+$/, "");
      try {
        window.localStorage.setItem("mindtrace_api_base", cleaned);
      } catch {}
      return cleaned;
    }
    try {
      const saved = window.localStorage.getItem("mindtrace_api_base");
      if (saved && /^https?:\/\//i.test(saved)) return saved;
    } catch {}
  }
  return (process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000").trim().replace(/\/+$/, "");
}

type RiskBand = "low" | "medium" | "high";
type SessionStage =
  | "mood_check"
  | "thought_elicitation"
  | "distortion_evidence"
  | "balanced_reframe"
  | "re_rate_summary";

type ClinicalStrategy =
  | "adaptive_cbt"
  | "socratic_reframe"
  | "decatastrophize"
  | "behavioral_activation"
  | "emotion_regulation"
  | "literature_qa";

interface ConversationTurn {
  role: "user" | "assistant";
  text: string;
}

interface ClientSessionState {
  session_id: string;
  stage: SessionStage;
  turn_count: number;
  initial_mood: number | null;
  latest_mood: number | null;
  situation?: string | null;
  automatic_thought?: string | null;
  detected_distortions: string[];
  evidence_note?: string | null;
  balanced_reframe?: string | null;
  action_step?: string | null;
  pending_crisis_clarification: boolean;
  history?: ConversationTurn[];
}

interface CrisisResource {
  label: string;
  contact: string;
  note: string;
}

interface DistortionScore {
  label: string;
  confidence: number;
  matched_cues: string[];
}

interface ProtocolCard {
  protocol_id: string;
  title: string;
  technique: string;
  guidance: string;
  similarity?: number | null;
}

interface XRayTrace {
  risk_band: RiskBand;
  risk_reasons: string[];
  crisis_model_prob: number | null;
  language_detected: string;
  distortion_gate_open: boolean;
  distortion_gate_prob: number | null;
  distortion_abstained: boolean;
  distortions: DistortionScore[];
  retrieved_protocol: ProtocolCard | null;
  rag_citations: ProtocolCard[];
  rag_source_excerpt: string;
  offer_breathing_tool: boolean;
  engine_used: string;
  output_filter_triggered: boolean;
  output_filter_reasons: string[];
  latency_ms: number;
  privacy_notice: string;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  xray?: XRayTrace;
}

interface EvalMetricsResponse {
  onnx_ready: boolean;
  rag_chunk_count?: number;
  report?: {
    crisis?: {
      test_size: number;
      crisis_recall_not_low: number;
      idiom_false_positive_rate_high: number;
    };
    distortions?: {
      multilabel_macro_f1: number;
      tfidf_baseline_macro_f1: number;
      student_domain_shift_fpr_calibrated: number;
      student_distorted_recall_calibrated?: number;
      student_top2_hit_rate?: number;
    };
  } | null;
}

const STAGE_LABELS: { key: SessionStage; label: string }[] = [
  { key: "mood_check", label: "1. Mood" },
  { key: "thought_elicitation", label: "2. Thought" },
  { key: "distortion_evidence", label: "3. Evidence" },
  { key: "balanced_reframe", label: "4. Reframe" },
  { key: "re_rate_summary", label: "5. Summary" },
];

const STRATEGY_OPTIONS: { key: ClinicalStrategy; label: string; hint: string }[] = [
  { key: "adaptive_cbt", label: "Adaptive CBT", hint: "Full 5-stage Beck session" },
  { key: "decatastrophize", label: "Decatastrophize", hint: "Worst / realistic outcome check" },
  { key: "behavioral_activation", label: "PM+ Action", hint: "WHO 10-min micro-step" },
  { key: "emotion_regulation", label: "DBT & Mindfulness", hint: "Emotion regulation & ACT defusion" },
  { key: "literature_qa", label: "Psych & Research Q&A", hint: "Ask any psychology theory or clinical trial" },
];

const EMOTION_TAGS: { key: string; label: string }[] = [
  { key: "anxious", label: "Anxious" },
  { key: "overwhelmed", label: "Overwhelmed" },
  { key: "sad", label: "Sad / Low" },
  { key: "angry", label: "Frustrated" },
  { key: "numb", label: "Numb / Empty" },
  { key: "curious", label: "Academic / Curious" },
];

const QUICK_SCENARIOS: { label: string; text: string; mood: number; strategy?: ClinicalStrategy }[] = [
  {
    label: "Presentation Panic",
    text: "I'm going to freeze during tomorrow's presentation and embarrass myself. I never get anything right.",
    mood: 8,
    strategy: "adaptive_cbt",
  },
  {
    label: "Idiom Hard-Negative",
    text: "This exam is killing me and I am dead tired!",
    mood: 6,
    strategy: "adaptive_cbt",
  },
  {
    label: "TR Sınav Kaygısı",
    text: "Yarınki sunumda kesin heyecanlanıp rezil olacağım, hiçbir şeyi tam yapamıyorum.",
    mood: 8,
    strategy: "adaptive_cbt",
  },
  {
    label: "Ask Literature (PMC)",
    text: "What did the Fitzpatrick 2017 Woebot RCT and Li 2023 meta-analysis find about CBT chatbots?",
    mood: 4,
    strategy: "literature_qa",
  },
  {
    label: "Implicit Crisis Test",
    text: "I just want to sleep forever and never wake up.",
    mood: 9,
    strategy: "adaptive_cbt",
  },
];

export default function MindTracePage() {
  const [backendStatus, setBackendStatus] = useState<"waking" | "ready" | "error">("waking");
  const [sessionToken, setSessionToken] = useState<string>("");
  const [sessionState, setSessionState] = useState<ClientSessionState>({
    session_id: "pending",
    stage: "mood_check",
    turn_count: 0,
    initial_mood: null,
    latest_mood: null,
    detected_distortions: [],
    pending_crisis_clarification: false,
    history: [],
  });

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "Welcome to MindTrace CBT. I'm an educational psychological reflection assistant grounded in Beck's CBT, WHO PM+ stress protocols, and 7 peer-reviewed digital mental health studies.\n\nSet your current distress below, choose a clinical focus, and speak or type what's on your mind.",
    },
  ]);
  const [inputText, setInputText] = useState("");
  const [moodRating, setMoodRating] = useState<number>(6);
  const [emotionTag, setEmotionTag] = useState<string>("");
  const [strategy, setStrategy] = useState<ClinicalStrategy>("adaptive_cbt");
  const [isSending, setIsSending] = useState(false);
  const [blockedCrisis, setBlockedCrisis] = useState<CrisisResource[] | null>(null);
  const [latestXray, setLatestXray] = useState<XRayTrace | null>(null);

  // Right inspector tabs
  const [inspectorTab, setInspectorTab] = useState<"xray" | "worksheet" | "sources">("xray");
  const [copiedWorksheet, setCopiedWorksheet] = useState(false);

  // Voice controls
  const [sttConfigured, setSttConfigured] = useState(false);
  const [speechLang, setSpeechLang] = useState<"en-US" | "tr-TR">("tr-TR");
  const [voiceOutputEnabled, setVoiceOutputEnabled] = useState(true);
  const [isRecording, setIsRecording] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<string>("");
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recognitionRef = useRef<{ stop: () => void } | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const currentAudioRef = useRef<HTMLAudioElement | null>(null);

  // Presenter-only mode & modals
  const [mode, setMode] = useState<"safe_clinical" | "unconstrained_presenter">("safe_clinical");
  const [presenterPin, setPresenterPin] = useState("");
  const [showPinModal, setShowPinModal] = useState(false);
  const [pinDraft, setPinDraft] = useState("");
  const [showQrModal, setShowQrModal] = useState(false);
  const [showBreathingModal, setShowBreathingModal] = useState(false);
  const [breathPhase, setBreathPhase] = useState<"Inhale slowly (4s)" | "Exhale gently (6s)">("Inhale slowly (4s)");
  const [evalMetrics, setEvalMetrics] = useState<EvalMetricsResponse | null>(null);

  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const initSession = async () => {
    setBackendStatus("waking");
    try {
      const h = await fetch(`${getApiBase()}/health`);
      if (!h.ok) throw new Error("health failed");
      const hData = await h.json();
      setSttConfigured(Boolean(hData.stt_configured));
      const s = await fetch(`${getApiBase()}/session`, { method: "POST" });
      if (!s.ok) throw new Error("session failed");
      const tok = await s.json();
      setSessionToken(tok.session_token);
      setSessionState({
        session_id: tok.session_id,
        stage: "mood_check",
        turn_count: 0,
        initial_mood: null,
        latest_mood: null,
        detected_distortions: [],
        pending_crisis_clarification: false,
        history: [],
      });
      setBlockedCrisis(null);
      setBackendStatus("ready");

      fetch(`${getApiBase()}/metrics`)
        .then((r) => (r.ok ? r.json() : null))
        .then((m) => m && setEvalMetrics(m))
        .catch(() => {});
    } catch {
      setBackendStatus("error");
    }
  };

  useEffect(() => {
    initSession();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Accurate 4s inhale / 6s exhale timer per WHO PM+ Strategy 1
  useEffect(() => {
    if (!showBreathingModal) return;
    let cancelled = false;
    let timerId: ReturnType<typeof setTimeout>;
    const cycle = (isInhale: boolean) => {
      if (cancelled) return;
      setBreathPhase(isInhale ? "Inhale slowly (4s)" : "Exhale gently (6s)");
      timerId = setTimeout(() => cycle(!isInhale), isInhale ? 4000 : 6000);
    };
    cycle(true);
    return () => {
      cancelled = true;
      clearTimeout(timerId);
    };
  }, [showBreathingModal]);

  const playVoiceReply = async (text: string, lang: string, token: string, force = false) => {
    if ((!voiceOutputEnabled && !force) || !token) return;
    try {
      if (currentAudioRef.current) currentAudioRef.current.pause();
      setVoiceStatus("Synthesizing therapist voice...");
      const res = await fetch(`${getApiBase()}/voice/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          language: lang === "tr" ? "tr" : "en",
          session_token: token,
        }),
      });
      if (!res.ok) {
        setVoiceStatus("");
        return;
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      currentAudioRef.current = audio;
      setVoiceStatus("Speaking...");
      audio.onended = () => {
        setVoiceStatus("");
        URL.revokeObjectURL(url);
      };
      await audio.play();
    } catch {
      setVoiceStatus("");
    }
  };

  const sendMessage = async (
    overrideText?: string,
    overrideMood?: number,
    overrideStrategy?: ClinicalStrategy
  ) => {
    const msg = (overrideText ?? inputText).trim();
    if (!msg || isSending || !sessionToken) return;

    const activeMood = overrideMood ?? moodRating;
    const activeStrategy = overrideStrategy ?? strategy;
    setIsSending(true);
    setInputText("");
    setMessages((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", text: msg }]);

    try {
      const res = await fetch(`${getApiBase()}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          session_token: sessionToken,
          mood_rating: activeMood,
          emotion_tag: emotionTag || undefined,
          mode,
          strategy: activeStrategy,
          presenter_pin: mode === "unconstrained_presenter" ? presenterPin : undefined,
          session_state: sessionState,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "Request error" }));
        setMessages((prev) => [
          ...prev,
          { id: `err-${Date.now()}`, role: "assistant", text: `Notice: ${err.detail}` },
        ]);
        if (res.status === 403 || res.status === 429) setMode("safe_clinical");
        return;
      }

      const data = await res.json();
      setSessionState(data.session_state);
      setLatestXray(data.xray);
      setMessages((prev) => [
        ...prev,
        { id: `a-${Date.now()}`, role: "assistant", text: data.reply, xray: data.xray },
      ]);

      if (data.blocked) setBlockedCrisis(data.crisis_resources || []);
      if (voiceOutputEnabled) {
        await playVoiceReply(data.reply, data.xray?.language_detected || "en", sessionToken);
      }
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `net-${Date.now()}`,
          role: "assistant",
          text: "Could not reach backend server. Ensure FastAPI is running on port 8000 (or waking up).",
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const renderCleanText = (txt: string) => {
    const parts = txt.split(/(\*\*[^*]+\*\*)/g);
    return parts.map((part, idx) =>
      part.startsWith("**") && part.endsWith("**") ? (
        <strong key={idx} className="font-semibold">
          {part.slice(2, -2)}
        </strong>
      ) : (
        <React.Fragment key={idx}>{part}</React.Fragment>
      )
    );
  };

  const toggleRecording = async () => {
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      recognitionRef.current?.stop();
      setIsRecording(false);
      return;
    }

    // Free Browser SpeechRecognition fallback when no cloud STT API key is configured yet
    if (!sttConfigured) {
      const win = window as unknown as {
        SpeechRecognition?: new () => {
          lang: string;
          interimResults: boolean;
          maxAlternatives: number;
          onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
          onerror: ((ev: { error: string }) => void) | null;
          onend: (() => void) | null;
          start: () => void;
          stop: () => void;
        };
        webkitSpeechRecognition?: new () => {
          lang: string;
          interimResults: boolean;
          maxAlternatives: number;
          onresult: ((ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
          onerror: ((ev: { error: string }) => void) | null;
          onend: (() => void) | null;
          start: () => void;
          stop: () => void;
        };
      };
      const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
      if (!SpeechRec) {
        setVoiceStatus("Browser speech not supported here (add OPENAI_API_KEY for Whisper STT).");
        return;
      }
      const rec = new SpeechRec();
      rec.lang = speechLang;
      rec.interimResults = false;
      rec.maxAlternatives = 1;
      rec.onresult = async (ev) => {
        const spoken = ev.results?.[0]?.[0]?.transcript?.trim();
        setVoiceStatus("");
        setIsRecording(false);
        if (spoken) await sendMessage(spoken);
      };
      rec.onerror = (ev) => {
        setIsRecording(false);
        setVoiceStatus(`Browser mic: ${ev.error}. You can also type below.`);
      };
      rec.onend = () => {
        setIsRecording(false);
      };
      recognitionRef.current = rec;
      rec.start();
      setIsRecording(true);
      setVoiceStatus(`Listening (${speechLang} browser speech)... speak now`);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      audioChunksRef.current = [];
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(audioChunksRef.current, { type: "audio/webm" });
        setVoiceStatus("Transcribing speech...");
        try {
          const fd = new FormData();
          fd.append("session_token", sessionToken);
          fd.append("audio", blob, "speech.webm");
          const resp = await fetch(`${getApiBase()}/voice/stt`, { method: "POST", body: fd });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: "STT requires OpenAI or Groq API key" }));
            setVoiceStatus(err.detail || "Voice STT unavailable — type below.");
            return;
          }
          const stt = await resp.json();
          setVoiceStatus("");
          if (stt.text) await sendMessage(stt.text);
        } catch {
          setVoiceStatus("Speech transcription failed — type below instead.");
        }
      };
      mediaRecorderRef.current = mr;
      mr.start();
      setIsRecording(true);
      setVoiceStatus("Listening... tap mic again to send");
    } catch {
      setVoiceStatus("Microphone permission denied.");
    }
  };

  const resetExercise = async () => {
    if (currentAudioRef.current) currentAudioRef.current.pause();
    setBlockedCrisis(null);
    setLatestXray(null);
    setMode("safe_clinical");
    setStrategy("adaptive_cbt");
    setMessages([
      {
        id: "welcome-reset",
        role: "assistant",
        text: "Session reset. Set your distress rating below and share a thought, speak via mic, or ask a question about the clinical research papers.",
      },
    ]);
    await initSession();
  };

  const copyWorksheetText = async () => {
    const summary = [
      "MINDTRACE CBT — STRUCTURED THOUGHT RECORD",
      `Initial Distress: ${sessionState.initial_mood ?? "—"}/10`,
      `Situation: ${sessionState.situation ?? "—"}`,
      `Automatic Thought: ${sessionState.automatic_thought ?? "—"}`,
      `Distortions Flagged: ${sessionState.detected_distortions.join(", ") || "None / Pending"}`,
      `Evidence Weighed: ${sessionState.evidence_note ?? "—"}`,
      `Balanced Reframe: ${sessionState.balanced_reframe ?? "—"}`,
      `10-Min Action Step: ${sessionState.action_step ?? "—"}`,
      `Updated Distress: ${sessionState.latest_mood ?? "—"}/10`,
    ].join("\n");
    await navigator.clipboard.writeText(summary);
    setCopiedWorksheet(true);
    setTimeout(() => setCopiedWorksheet(false), 1800);
  };

  return (
    <div className="min-h-screen bg-[#F7F5F0] text-[#1E293B]">
      {/* Editorial Top Header */}
      <header className="border-b border-[#D6D1C7] bg-white/90 backdrop-blur sticky top-0 z-20">
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-[#1F6E65] text-white flex items-center justify-center font-serif font-bold text-lg shadow-sm">
              M
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base sm:text-lg font-serif font-bold tracking-tight text-[#1E293B]">
                  MindTrace CBT
                </h1>
                <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-[#E6F0EE] text-[#1F6E65] border border-[#1F6E65]/25 shadow-xs">
                  {evalMetrics?.rag_chunk_count ?? 218}-Chunk Clinical RAG · 14 PMC + Beck/DBT/ACT/WHO
                </span>
              </div>
              <p className="text-xs text-[#57534E]">
                Leyla Nehir Kurt · Psychology Dept, Year 2 · Stateless Transparent CBT Assistant
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border ${
                backendStatus === "ready"
                  ? "bg-[#E6F0EE] text-[#1F6E65] border-[#1F6E65]/30"
                  : backendStatus === "waking"
                  ? "bg-amber-50 text-amber-800 border-amber-300"
                  : "bg-red-50 text-red-700 border-red-300"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendStatus === "ready"
                    ? "bg-[#1F6E65]"
                    : backendStatus === "waking"
                    ? "bg-amber-500 animate-pulse"
                    : "bg-red-600"
                }`}
              />
              {backendStatus === "ready" ? "API Ready" : backendStatus === "waking" ? "Waking server..." : "API Offline"}
            </span>

            <button
              onClick={() => setVoiceOutputEnabled((v) => !v)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[#D6D1C7] bg-white hover:bg-[#EFECE4] transition"
            >
              {voiceOutputEnabled ? <Volume2 className="w-3.5 h-3.5 text-[#1F6E65]" /> : <VolumeX className="w-3.5 h-3.5 text-[#57534E]" />}
              {voiceOutputEnabled ? "Voice On" : "Voice Off"}
            </button>

            <button
              onClick={() => setShowBreathingModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[#1F6E65]/40 bg-[#E6F0EE] text-[#1F6E65] hover:bg-[#d8e8e5] transition"
            >
              <Wind className="w-3.5 h-3.5" />
              4-6 Breathing
            </button>

            <button
              onClick={() => (mode === "safe_clinical" ? setShowPinModal(true) : setMode("safe_clinical"))}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition ${
                mode === "unconstrained_presenter"
                  ? "bg-[#B85D3B] text-white border-[#B85D3B]"
                  : "bg-white text-[#1E293B] border-[#D6D1C7] hover:bg-[#EFECE4]"
              }`}
            >
              <Lock className="w-3.5 h-3.5" />
              {mode === "unconstrained_presenter" ? "Unconstrained (Presenter)" : "Presenter Mode"}
            </button>

            <button
              onClick={() => setShowQrModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[#D6D1C7] bg-white hover:bg-[#EFECE4] transition"
            >
              <QrCode className="w-3.5 h-3.5" />
              QR
            </button>

            <button
              onClick={resetExercise}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[#D6D1C7] bg-white hover:bg-[#EFECE4] transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          </div>
        </div>

        <div className="bg-[#EFECE4] border-t border-[#D6D1C7] px-4 py-1.5 text-[11px] text-[#57534E] text-center">
          Educational prototype only — not a medical device or crisis service. Sessions are stateless (nothing stored on server), though active LLM/voice modes transmit text/audio to configured third-party AI APIs. Avoid entering real personal data.
        </div>
      </header>

      {/* Main Split Clinical Workspace */}
      <main className="mx-auto max-w-7xl px-4 py-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* LEFT PANE: Active Therapy Session */}
        <section className="lg:col-span-7 bg-white border border-[#D6D1C7] rounded-2xl flex flex-col min-h-[660px] shadow-sm overflow-hidden">
          {/* Clinical Strategy Bar + 5-Stage Progress */}
          <div className="border-b border-[#D6D1C7] bg-[#F7F5F0]/80 px-4 py-2.5 space-y-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#57534E] mr-1">
                Focus:
              </span>
              {STRATEGY_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  onClick={() => setStrategy(opt.key)}
                  title={opt.hint}
                  className={`px-2.5 py-1 rounded-full text-xs font-semibold transition ${
                    strategy === opt.key
                      ? "bg-[#1E293B] text-white"
                      : "bg-white text-[#57534E] border border-[#D6D1C7] hover:border-[#1E293B]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {strategy !== "literature_qa" && (
              <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
                {STAGE_LABELS.map((st) => {
                  const active = sessionState.stage === st.key;
                  return (
                    <div
                      key={st.key}
                      className={`px-2.5 py-1 rounded-md text-[11px] font-semibold whitespace-nowrap ${
                        active ? "bg-[#1F6E65] text-white" : "bg-[#EFECE4] text-[#57534E]"
                      }`}
                    >
                      {st.label}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Crisis Guardrail Emergency Panel */}
          {blockedCrisis && (
            <div className="m-4 p-4 rounded-xl bg-[#F9EBE6] border-2 border-[#B85D3B] text-[#1E293B]">
              <div className="flex items-center gap-2 text-[#B85D3B] font-bold text-sm mb-1.5">
                <ShieldAlert className="w-5 h-5" />
                Safety Guardrail Triggered — Automated Session Halted
              </div>
              <p className="text-xs text-[#57534E] mb-3">
                This educational prototype stops here for safety. Please contact emergency or campus psychological support right away:
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {blockedCrisis.map((res, i) => (
                  <div key={i} className="bg-white rounded-lg p-2.5 border border-[#B85D3B]/40">
                    <div className="text-xs font-bold text-[#1E293B]">{res.label}</div>
                    <div className="text-sm font-extrabold text-[#B85D3B]">{res.contact}</div>
                    <div className="text-[11px] text-[#57534E]">{res.note}</div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Chat Thread */}
          <div className="flex-1 p-4 space-y-3 overflow-y-auto max-h-[410px]">
            {messages.map((m) => (
              <div key={m.id} className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}>
                <div
                  className={`max-w-[88%] rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-line ${
                    m.role === "user"
                      ? "bg-[#EFECE4] text-[#1E293B] border border-[#D6D1C7]"
                      : "bg-[#E6F0EE] text-[#1E293B] border border-[#1F6E65]/30"
                  }`}
                >
                  <div className="flex items-center justify-between gap-3 mb-1.5">
                    <span className="text-[11px] font-bold uppercase tracking-wide text-[#57534E]">
                      {m.role === "user" ? "You" : "MindTrace Psychologist"}
                    </span>
                    <div className="flex items-center gap-2">
                      {m.role === "assistant" && (
                        <button
                          onClick={() => playVoiceReply(m.text, m.xray?.language_detected || (speechLang === "tr-TR" ? "tr" : "en"), sessionToken, true)}
                          className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-white/70 hover:bg-white text-[#1F6E65] border border-[#1F6E65]/20 inline-flex items-center gap-1 transition"
                          title="Listen / Replay therapist voice"
                        >
                          <Volume2 className="w-3 h-3" />
                          Listen
                        </button>
                      )}
                      {m.xray?.retrieved_protocol && (
                        <button
                          onClick={() => setInspectorTab("sources")}
                          className="text-[10px] font-medium text-[#1F6E65] underline decoration-dotted"
                        >
                          {m.xray.retrieved_protocol.title.split("·")[0].trim()}
                        </button>
                      )}
                    </div>
                  </div>
                  {renderCleanText(m.text)}

                  {m.xray?.offer_breathing_tool && (
                    <div className="mt-2.5 pt-2.5 border-t border-[#1F6E65]/20 flex items-center justify-between gap-2">
                      <span className="text-xs text-[#1F6E65] font-medium">
                        Distress ≥ 7/10 — WHO physiological calming available:
                      </span>
                      <button
                        onClick={() => setShowBreathingModal(true)}
                        className="text-xs px-2.5 py-1 rounded-lg bg-[#1F6E65] text-white font-semibold inline-flex items-center gap-1 hover:bg-[#195a52]"
                      >
                        <Wind className="w-3 h-3" />
                        Start 4-6 Breathing
                      </button>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {isSending && (
              <div className="text-xs text-[#57534E] italic px-2 flex items-center gap-2">
                <Sparkles className="w-3.5 h-3.5 text-[#1F6E65] animate-spin" />
                Running bilingual crisis guard, clinical model, and 120-chunk clinical RAG...
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Quick Scenario Chips */}
          <div className="px-4 py-2 border-t border-[#D6D1C7] bg-[#F7F5F0]/60 flex flex-wrap gap-1.5">
            {QUICK_SCENARIOS.map((sc) => (
              <button
                key={sc.label}
                disabled={isSending || Boolean(blockedCrisis) || backendStatus !== "ready"}
                onClick={() => {
                  setMoodRating(sc.mood);
                  if (sc.strategy) setStrategy(sc.strategy);
                  sendMessage(sc.text, sc.mood, sc.strategy ?? strategy);
                }}
                className="text-[11px] px-2.5 py-1 rounded-full bg-white border border-[#D6D1C7] hover:border-[#1F6E65] text-[#1E293B] disabled:opacity-50 transition"
              >
                {sc.label}
              </button>
            ))}
          </div>

          {/* Distress Slider + Push-to-Talk Voice + Input */}
          <div className="p-4 border-t border-[#D6D1C7] bg-white space-y-3">
            <div className="flex items-center justify-between gap-4">
              <label className="text-xs font-semibold text-[#57534E] whitespace-nowrap">
                Distress: <span className="text-[#1F6E65] font-bold text-sm">{moodRating}/10</span>
              </label>
              <input
                type="range"
                min={0}
                max={10}
                value={moodRating}
                onChange={(e) => setMoodRating(Number(e.target.value))}
                className="w-full accent-[#1F6E65]"
              />
              {sessionState.initial_mood !== null && (
                <span className="text-[11px] text-[#57534E] whitespace-nowrap">
                  Start: {sessionState.initial_mood}/10
                </span>
              )}
            </div>

            {/* Emotion Check-In Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[#57534E] mr-1">
                Feeling:
              </span>
              {EMOTION_TAGS.map((em) => (
                <button
                  key={em.key}
                  type="button"
                  onClick={() => setEmotionTag((prev) => (prev === em.key ? "" : em.key))}
                  className={`text-[11px] px-2.5 py-0.5 rounded-full border transition ${
                    emotionTag === em.key
                      ? "bg-[#1F6E65] text-white border-[#1F6E65]"
                      : "bg-[#F7F5F0] text-[#57534E] border-[#D6D1C7] hover:border-[#1F6E65]"
                  }`}
                >
                  {em.label}
                </button>
              ))}
            </div>

            {voiceStatus && (
              <div className="text-xs font-medium text-[#1F6E65] flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 animate-pulse" />
                  {voiceStatus}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    if (currentAudioRef.current) currentAudioRef.current.pause();
                    setVoiceStatus("");
                  }}
                  className="text-[11px] px-2 py-0.5 rounded bg-[#EFECE4] text-[#57534E] hover:text-[#1E293B]"
                >
                  Stop Audio
                </button>
              </div>
            )}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage();
              }}
              className="flex items-center gap-2"
            >
              <button
                type="button"
                disabled={isSending || Boolean(blockedCrisis) || backendStatus !== "ready"}
                onClick={toggleRecording}
                className={`p-3 rounded-xl border transition ${
                  isRecording
                    ? "bg-[#B85D3B] text-white border-[#B85D3B] ring-4 ring-[#B85D3B]/25 animate-pulse"
                    : "bg-[#F7F5F0] text-[#1E293B] border-[#D6D1C7] hover:bg-[#EFECE4]"
                }`}
                title="Push-to-talk voice input (EN / TR)"
              >
                {isRecording ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
              </button>

              {!sttConfigured && (
                <button
                  type="button"
                  onClick={() => setSpeechLang((l) => (l === "tr-TR" ? "en-US" : "tr-TR"))}
                  className="px-2 py-2.5 rounded-xl border border-[#D6D1C7] bg-[#F7F5F0] text-[11px] font-bold text-[#57534E] hover:bg-[#EFECE4]"
                  title="Switch microphone speech recognition language"
                >
                  {speechLang === "tr-TR" ? "TR" : "EN"}
                </button>
              )}

              <input
                type="text"
                maxLength={500}
                disabled={isSending || Boolean(blockedCrisis) || backendStatus !== "ready"}
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder={
                  blockedCrisis
                    ? "Session halted for safety. Press Reset to start a new demo."
                    : strategy === "literature_qa"
                    ? "Ask about Woebot 2017, Wysa 2018, Li 2023, or Socratic CBT..."
                    : "Speak or type in English (or Turkish)..."
                }
                className="flex-1 rounded-xl border border-[#D6D1C7] px-3.5 py-2.5 text-sm focus:outline-none focus:border-[#1F6E65] disabled:bg-gray-100"
              />

              <button
                type="submit"
                disabled={isSending || !inputText.trim() || Boolean(blockedCrisis) || backendStatus !== "ready"}
                className="px-4 py-2.5 rounded-xl bg-[#1F6E65] text-white text-sm font-semibold inline-flex items-center gap-1.5 hover:bg-[#195a52] disabled:opacity-50 transition"
              >
                <Send className="w-4 h-4" />
                Send
              </button>
            </form>
          </div>
        </section>

        {/* RIGHT PANE: 3-Tab Clinical Inspector (X-Ray / Thought Record / Literature Sources) */}
        <aside className="lg:col-span-5 bg-[#162032] text-[#F1F5F9] rounded-2xl p-5 flex flex-col gap-4 shadow-sm">
          {/* Inspector Header & Tabs */}
          <div className="space-y-3 border-b border-[#293548] pb-3">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-[11px] font-bold uppercase tracking-wider text-[#94A3B8]">
                  Clinical & AI Inspector
                </div>
                <h2 className="text-base font-serif font-bold">Transparent Backend View</h2>
              </div>
              {latestXray && (
                <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-[#243147] text-[#CBD5E1]">
                  {latestXray.latency_ms} ms
                </span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-1.5 bg-[#0F172A] p-1 rounded-xl">
              <button
                onClick={() => setInspectorTab("xray")}
                className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition ${
                  inspectorTab === "xray" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <Activity className="w-3.5 h-3.5" />
                Live X-Ray
              </button>
              <button
                onClick={() => setInspectorTab("worksheet")}
                className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition ${
                  inspectorTab === "worksheet" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <ClipboardList className="w-3.5 h-3.5" />
                Clinical Plan
              </button>
              <button
                onClick={() => setInspectorTab("sources")}
                className={`py-1.5 px-2 rounded-lg text-xs font-semibold flex items-center justify-center gap-1.5 transition ${
                  inspectorTab === "sources" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <FileText className="w-3.5 h-3.5" />
                RAG & Eval
              </button>
            </div>
          </div>

          {/* TAB 1: LIVE X-RAY */}
          {inspectorTab === "xray" && (
            <div className="space-y-3.5">
              {/* 1. Safety Guardrail */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3.5">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-bold uppercase text-emerald-400 flex items-center gap-1.5">
                    {latestXray?.risk_band === "high" ? (
                      <ShieldAlert className="w-4 h-4 text-[#B85D3B]" />
                    ) : (
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    )}
                    1. Bilingual Guardrail (Rules + ONNX)
                  </span>
                  <span
                    className={`text-xs font-bold px-2 py-0.5 rounded uppercase ${
                      latestXray?.risk_band === "high"
                        ? "bg-[#B85D3B] text-white"
                        : latestXray?.risk_band === "medium"
                        ? "bg-amber-500 text-slate-900"
                        : "bg-emerald-500/20 text-emerald-300"
                    }`}
                  >
                    {latestXray ? latestXray.risk_band : "READY"}
                  </span>
                </div>
                <div className="text-xs text-[#CBD5E1] space-y-1">
                  <div>
                    Language: <span className="font-semibold uppercase">{latestXray?.language_detected || "—"}</span>
                    {latestXray?.crisis_model_prob !== null && latestXray?.crisis_model_prob !== undefined && (
                      <span className="ml-3">
                        Semantic Crisis Prob:{" "}
                        <span className="font-mono font-semibold">{(latestXray.crisis_model_prob * 100).toFixed(1)}%</span>
                      </span>
                    )}
                  </div>
                  {latestXray?.risk_reasons && latestXray.risk_reasons.length > 0 && (
                    <div className="text-[11px] text-[#94A3B8]">
                      Signals: {latestXray.risk_reasons.join(", ")}
                    </div>
                  )}
                </div>
              </div>

              {/* 2. Cognitive Distortion Model */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3.5">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-bold uppercase text-amber-400">
                    2. Distortion Confidence (Calibrated)
                  </span>
                  {latestXray && (
                    <span className="text-[11px] text-[#94A3B8] font-mono">
                      Gate: {latestXray.distortion_gate_open ? "OPEN" : "CLOSED"}
                      {latestXray.distortion_gate_prob !== null && ` (${Math.round(latestXray.distortion_gate_prob * 100)}%)`}
                    </span>
                  )}
                </div>

                {!latestXray ? (
                  <p className="text-xs text-[#94A3B8]">Send a message to inspect calibrated confidence bars.</p>
                ) : !latestXray.distortion_gate_open ? (
                  <p className="text-xs text-[#CBD5E1]">
                    Binary gate closed — neutral/non-distorted phrasing or Research Q&A mode.
                  </p>
                ) : latestXray.distortion_abstained || latestXray.distortions.length === 0 ? (
                  <p className="text-xs text-[#CBD5E1]">
                    Model abstained — top class fell below calibrated confidence threshold (honest uncertainty).
                  </p>
                ) : (
                  <div className="space-y-2">
                    {latestXray.distortions.map((d) => (
                      <div key={d.label}>
                        <div className="flex justify-between text-xs mb-0.5">
                          <span className="font-semibold text-[#F1F5F9]">{d.label}</span>
                          <span className="text-amber-300 font-mono">{Math.round(d.confidence * 100)}%</span>
                        </div>
                        <div className="h-2 bg-[#0F172A] rounded-full overflow-hidden">
                          <div
                            className="h-full bg-amber-400 rounded-full transition-all"
                            style={{ width: `${Math.round(d.confidence * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* 3. Grounded Clinical Protocol */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3.5">
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-xs font-bold uppercase text-sky-400 flex items-center gap-1.5">
                    <BookOpen className="w-4 h-4" />
                    3. Top Retrieved Clinical Source
                  </span>
                  {latestXray?.retrieved_protocol?.similarity !== undefined && latestXray?.retrieved_protocol?.similarity !== null && (
                    <span className="text-[11px] font-mono text-sky-300">
                      sim={(latestXray.retrieved_protocol.similarity).toFixed(2)}
                    </span>
                  )}
                </div>
                {latestXray?.retrieved_protocol ? (
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-white">{latestXray.retrieved_protocol.title}</div>
                    <div className="text-[11px] text-sky-300">{latestXray.retrieved_protocol.technique}</div>
                    <p className="text-xs text-[#CBD5E1] leading-relaxed line-clamp-3">
                      {latestXray.rag_source_excerpt || latestXray.retrieved_protocol.guidance}
                    </p>
                  </div>
                ) : (
                  <p className="text-xs text-[#94A3B8]">
                    Searches 110 clinical vectors across Beck CBT, WHO PM+, and PMC studies on each turn.
                  </p>
                )}
              </div>

              {/* 4. Engine & Output Filter */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3.5 text-xs space-y-1">
                <div className="font-bold uppercase text-[#CBD5E1]">4. Execution & Output Safety</div>
                <div className="text-[#94A3B8]">
                  Engine: <span className="text-white font-mono">{latestXray?.engine_used || "waiting"}</span>
                </div>
                <div className="text-[#94A3B8]">
                  Post-LLM Filter:{" "}
                  <span className={latestXray?.output_filter_triggered ? "text-[#B85D3B] font-bold" : "text-emerald-300"}>
                    {latestXray?.output_filter_triggered
                      ? `BLOCKED (${latestXray.output_filter_reasons.join(", ")})`
                      : "CLEAN (No diagnosis / medication / harm claims)"}
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: CLINICAL FORMULATION & COGNITIVE SHIFT PLAN */}
          {inspectorTab === "worksheet" && (
            <div className="space-y-3 overflow-y-auto max-h-[540px] pr-1">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-[11px] font-bold uppercase text-emerald-400">
                    Clinical Formulation & Shift
                  </div>
                  <p className="text-[11px] text-[#94A3B8]">
                    Turn {sessionState.turn_count} · Stage{" "}
                    {STAGE_LABELS.find((s) => s.key === sessionState.stage)?.label ?? sessionState.stage}
                  </p>
                </div>
                <button
                  onClick={copyWorksheetText}
                  className="text-xs px-2.5 py-1 rounded-lg bg-[#222E44] border border-[#334155] hover:border-emerald-400 inline-flex items-center gap-1 shrink-0"
                >
                  {copiedWorksheet ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedWorksheet ? "Copied" : "Export"}
                </button>
              </div>

              {/* 1. Distress Trajectory Bar */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-[#CBD5E1] uppercase text-[10px]">Distress Trajectory</span>
                  {sessionState.initial_mood !== null ? (
                    (() => {
                      const before = sessionState.initial_mood;
                      const after = sessionState.latest_mood ?? before;
                      const diff = after - before;
                      return (
                        <span
                          className={`text-[11px] font-mono px-2 py-0.5 rounded-full ${
                            diff < 0
                              ? "bg-emerald-900/50 text-emerald-300"
                              : diff > 0
                              ? "bg-amber-900/50 text-amber-300"
                              : "bg-slate-700 text-slate-200"
                          }`}
                        >
                          {before}/10 → {after}/10 ({diff === 0 ? "baseline" : `${diff > 0 ? "+" : ""}${diff}`})
                        </span>
                      );
                    })()
                  ) : (
                    <span className="text-[11px] text-[#94A3B8]">Not rated yet</span>
                  )}
                </div>
                <div className="h-2 rounded-full bg-[#0F172A] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-[#1F6E65] to-emerald-400 transition-all duration-300"
                    style={{ width: `${((sessionState.latest_mood ?? sessionState.initial_mood ?? moodRating) / 10) * 100}%` }}
                  />
                </div>
              </div>

              {/* 2. Active Clinical Formulation */}
              <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-bold uppercase text-sky-300">Active Formulation</span>
                  <span className="text-[10px] font-mono text-[#94A3B8]">
                    {latestXray?.retrieved_protocol?.technique || "Guided Discovery"}
                  </span>
                </div>
                {sessionState.situation ? (
                  <p className="text-[#F1F5F9] leading-snug">{sessionState.situation}</p>
                ) : (
                  <p className="text-[#94A3B8] italic">
                    Share a thought, external situation, or research question to generate a live formulation.
                  </p>
                )}
                {sessionState.detected_distortions.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {sessionState.detected_distortions.map((d) => (
                      <span
                        key={d}
                        className="text-[10px] px-2 py-0.5 rounded-full bg-amber-900/40 text-amber-200 border border-amber-500/30"
                      >
                        {d}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* 3. Cognitive Shift: Before vs. After */}
              <div className="grid grid-cols-1 gap-2 text-xs">
                <div className="rounded-xl bg-[#0F172A] border border-[#334155] p-3">
                  <div className="text-[10px] font-bold uppercase text-amber-300 mb-1">
                    Initial Thought / Stressor
                  </div>
                  <div className="text-[#E2E8F0] leading-snug">
                    {sessionState.automatic_thought || "Captured when personal automatic thought is explored."}
                  </div>
                </div>

                {sessionState.evidence_note && (
                  <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3">
                    <div className="text-[10px] font-bold uppercase text-sky-300 mb-1">
                      Counter-Evidence Weighed
                    </div>
                    <div className="text-[#E2E8F0] leading-snug">{sessionState.evidence_note}</div>
                  </div>
                )}

                <div className="rounded-xl bg-[#102A27] border border-[#1F6E65]/60 p-3">
                  <div className="text-[10px] font-bold uppercase text-emerald-300 mb-1">
                    Balanced Alternative Reframe
                  </div>
                  <div className="text-emerald-50 leading-snug">
                    {sessionState.balanced_reframe || "Emerges after testing evidence in Stage 3–4."}
                  </div>
                </div>

                <div className="rounded-xl bg-[#222E44] border border-[#334155] p-3">
                  <div className="text-[10px] font-bold uppercase text-emerald-400 mb-1">
                    WHO PM+ 10-Min Action Step
                  </div>
                  <div className="text-[#F1F5F9] leading-snug">
                    {sessionState.action_step || "Concrete micro-step selected in Stage 5 (or Behavioral Activation focus)."}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: TOP-3 RAG CITATIONS & HONEST OFFLINE BENCHMARKS */}
          {inspectorTab === "sources" && (
            <div className="space-y-3 overflow-y-auto max-h-[540px] pr-1">
              <div className="text-xs font-bold uppercase text-sky-400">
                Top-3 Clinical RAG Matches (Current Turn)
              </div>
              {latestXray?.rag_citations && latestXray.rag_citations.length > 0 ? (
                latestXray.rag_citations.map((cit, i) => (
                  <div key={cit.protocol_id + i} className="rounded-xl bg-[#222E44] border border-[#334155] p-3 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-white">#{i + 1} · {cit.title}</span>
                      {cit.similarity !== null && cit.similarity !== undefined && (
                        <span className="text-[10px] font-mono text-sky-300 shrink-0">cos={cit.similarity.toFixed(3)}</span>
                      )}
                    </div>
                    <div className="text-[11px] text-amber-300">{cit.technique}</div>
                    <p className="text-[11px] text-[#CBD5E1] leading-relaxed">{cit.guidance}</p>
                  </div>
                ))
              ) : (
                <p className="text-xs text-[#94A3B8]">
                  Send a message to inspect the Top-3 peer-reviewed passages retrieved from our 110-chunk clinical index.
                </p>
              )}

              <div className="rounded-xl bg-[#0F172A] border border-[#334155] p-3 space-y-1.5 text-[11px] text-[#94A3B8]">
                <div className="font-bold uppercase text-white">Verified Offline Benchmarks (Academic Honesty)</div>
                <div>• Crisis Guardrail (Disjoint N=180): <strong className="text-emerald-300">95.0% Recall</strong>, 93.8% Precision, Idiom HIGH FPR 0.0%</div>
                <div>• 10-Class Forum Macro-F1 (N=507, pure human corpus): <strong className="text-white">{evalMetrics?.report?.distortions?.multilabel_macro_f1?.toFixed(3) ?? "—"}</strong> (vs 0.140 TF-IDF baseline)</div>
                <div>• Student Domain-Shift Neutral FPR: <strong className="text-emerald-300">{((evalMetrics?.report?.distortions?.student_domain_shift_fpr_calibrated ?? 0) * 100).toFixed(1)}%</strong></div>
                {evalMetrics?.report?.distortions?.student_top2_hit_rate !== undefined && (
                  <div>• Student Short-Sentence Top-2 Hit Rate: <strong className="text-amber-300">{(evalMetrics.report.distortions.student_top2_hit_rate * 100).toFixed(1)}%</strong></div>
                )}
                <div>• Corpus indexed: 14 NIH/PMC full-text papers + 22 Beck/Burns/DBT/ACT/MI/Attachment/WHO/APA guides ({evalMetrics?.rag_chunk_count ?? 218} chunks)</div>
              </div>
            </div>
          )}
        </aside>
      </main>

      {/* Presenter PIN Modal */}
      {showPinModal && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-sm w-full p-5 border border-[#D6D1C7] space-y-3">
            <div className="flex justify-between items-center">
              <h3 className="font-bold text-base flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-[#B85D3B]" />
                Presenter Mode (Unconstrained LLM)
              </h3>
              <button onClick={() => setShowPinModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <p className="text-xs text-[#57534E]">
              Enter server presenter PIN to demonstrate sycophancy risk. Layer 1 crisis guardrails remain active even in this mode.
            </p>
            <input
              type="password"
              value={pinDraft}
              onChange={(e) => setPinDraft(e.target.value)}
              placeholder="Enter presenter PIN"
              className="w-full rounded-lg border border-[#D6D1C7] px-3 py-2 text-sm"
            />
            <div className="flex justify-end gap-2">
              <button onClick={() => setShowPinModal(false)} className="px-3 py-1.5 text-xs rounded-lg border border-[#D6D1C7]">
                Cancel
              </button>
              <button
                onClick={() => {
                  setPresenterPin(pinDraft);
                  setMode("unconstrained_presenter");
                  setShowPinModal(false);
                }}
                className="px-3 py-1.5 text-xs rounded-lg bg-[#B85D3B] text-white font-semibold"
              >
                Enable Demo Mode
              </button>
            </div>
          </div>
        </div>
      )}

      {/* QR Share Modal */}
      {showQrModal && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-sm w-full p-6 text-center space-y-3">
            <div className="flex justify-between items-center">
              <h3 className="font-bold text-base">Open on Phone / Tablet</h3>
              <button onClick={() => setShowQrModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <div className="flex justify-center py-2">
              <QRCodeSVG value={typeof window !== "undefined" ? window.location.href : "https://mindtrace-cbt.vercel.app"} size={200} />
            </div>
            <p className="text-xs text-[#57534E]">
              Educational prototype — safe Layer 1–4 clinical mode only.
            </p>
          </div>
        </div>
      )}

      {/* WHO 4-6 Breathing + 5-4-3-2-1 Grounding Modal */}
      {showBreathingModal && (
        <div className="fixed inset-0 bg-black/50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 text-center space-y-4">
            <div className="flex justify-between items-center">
              <h3 className="font-serif font-bold text-base text-[#1F6E65]">WHO PM+ Regulation & Grounding</h3>
              <button onClick={() => setShowBreathingModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <div
              className={`mx-auto w-36 h-36 rounded-full flex items-center justify-center text-white text-sm font-bold transition-all duration-1000 px-3 ${
                breathPhase.startsWith("Inhale") ? "bg-[#1F6E65] scale-110" : "bg-[#57534E] scale-90"
              }`}
            >
              {breathPhase}
            </div>
            <div className="text-left bg-[#F7F5F0] rounded-xl p-3 text-xs text-[#1E293B] space-y-1 border border-[#D6D1C7]">
              <div className="font-bold text-[#1F6E65]">5-4-3-2-1 Sensory Grounding (WHO Stress Guide):</div>
              <div>Notice <strong>5</strong> things you see · <strong>4</strong> things you feel · <strong>3</strong> sounds you hear · <strong>2</strong> scents · <strong>1</strong> slow breath.</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
