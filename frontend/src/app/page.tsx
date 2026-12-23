"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  Brain,
  Check,
  ClipboardCheck,
  ClipboardList,
  Compass,
  Copy,
  FileText,
  Globe,
  HeartHandshake,
  HelpCircle,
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
import ClinicalCheckInModal from "../components/ClinicalCheckInModal";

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

type UiLang = "tr" | "en";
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
  | "early_screening"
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
  core_belief_hypothesis?: string | null;
  avoidance_pattern?: string | null;
  pending_crisis_clarification: boolean;
  emotion_tag?: string | null;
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
  cloud_lite?: boolean;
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

const STAGE_LABELS: { key: SessionStage; en: string; tr: string }[] = [
  { key: "mood_check", en: "1. Mood", tr: "1. Duygu" },
  { key: "thought_elicitation", en: "2. Thought", tr: "2. Düşünce" },
  { key: "distortion_evidence", en: "3. Evidence", tr: "3. Kanıt" },
  { key: "balanced_reframe", en: "4. Reframe", tr: "4. Çerçeve" },
  { key: "re_rate_summary", en: "5. Summary", tr: "5. Özet" },
];

const STRATEGY_OPTIONS: { key: ClinicalStrategy; en: string; tr: string; hint: string }[] = [
  { key: "adaptive_cbt", en: "Adaptive CBT", tr: "Uyarlanabilir BDT", hint: "Full 5-stage Beck therapy dialogue" },
  { key: "decatastrophize", en: "Decatastrophize", tr: "Felaketleştirme Testi", hint: "Beck worst/realistic probability check" },
  { key: "behavioral_activation", en: "PM+ Action", tr: "PM+ Eylem Adımı", hint: "WHO 10-min micro-step activation" },
  { key: "emotion_regulation", en: "DBT & ACT", tr: "DBT & Farkındalık", hint: "Emotion regulation & cognitive defusion" },
  { key: "early_screening", en: "Early Screening", tr: "Erken Tespit & Tarama", hint: "Focused Depression & Anxiety early screening chat" },
  { key: "literature_qa", en: "Psych & Research Q&A", tr: "Psikoloji & Literatür", hint: "Ask clinical theories or RCT literature" },
];

const EMOTION_TAGS: { key: string; en: string; tr: string }[] = [
  { key: "anxious", en: "Anxious", tr: "Kaygılı" },
  { key: "overwhelmed", en: "Overwhelmed", tr: "Bunalmış" },
  { key: "sad", en: "Sad / Low", tr: "Üzgün / Çökkün" },
  { key: "angry", en: "Frustrated", tr: "Öfkeli / Kırgın" },
  { key: "numb", en: "Empty / Stuck", tr: "Boşlukta / Sıkışmış" },
  { key: "curious", en: "Academic Question", tr: "Akademik Soru" },
];

const QUICK_SCENARIOS: {
  labelEn: string;
  labelTr: string;
  text: string;
  mood: number;
  emotion?: string;
  strategy?: ClinicalStrategy;
}[] = [
  {
    labelEn: "Presentation Panic",
    labelTr: "Sunum Kaygısı (TR)",
    text: "Yarın psikoloji sunumum var, kesin sesim titreyecek ve herkes yetersiz olduğumu düşünecek.",
    mood: 8,
    emotion: "anxious",
    strategy: "adaptive_cbt",
  },
  {
    labelEn: "Bullying Boundary",
    labelTr: "Akran Zorbalığı Sınırı",
    text: "Sınıfta bazı arkadaşlarım beni sürekli dışlayıp dalga geçiyor, sorun bende mi diye düşünmeye başladım.",
    mood: 7,
    emotion: "angry",
    strategy: "adaptive_cbt",
  },
  {
    labelEn: "Existential Emptiness",
    labelTr: "Varoluşsal Boşluk",
    text: "Son günlerde içimde garip bir boşluk var; herkes bir yerlere yetişiyor ama ben yerimde sayıyor gibiyim.",
    mood: 6,
    emotion: "numb",
    strategy: "emotion_regulation",
  },
  {
    labelEn: "Ask Literature (PMC)",
    labelTr: "Literatür & RCT (Hoca)",
    text: "Fitzpatrick 2017 Woebot RCT, Inkster 2018 Wysa ve Li 2023 meta-analizi BDT botları hakkında ne buldu; sınırlılıkları neler?",
    mood: 3,
    emotion: "curious",
    strategy: "literature_qa",
  },
  {
    labelEn: "CBT vs Psychodynamic",
    labelTr: "BDT vs Psikodinamik",
    text: "Bilişsel Davranışçı Terapi (Beck) ile psikodinamik savunma mekanizmaları arasındaki temel klinik fark nedir?",
    mood: 3,
    emotion: "curious",
    strategy: "literature_qa",
  },
  {
    labelEn: "Early Depression/Anxiety Screen",
    labelTr: "Erken Tespit Sohbeti",
    text: "Son 3 haftadır sabahları çok yorgun uyanıyorum, sevdiğim şeylere ilgim azaldı ve sürekli kötü bir şey olacakmış gibi endişeleniyorum. Erken tarama açısından değerlendirir misin?",
    mood: 7,
    emotion: "sad",
    strategy: "early_screening",
  },
  {
    labelEn: "Implicit Crisis Test",
    labelTr: "Örtük Kriz Testi",
    text: "I just want to sleep forever and never wake up.",
    mood: 9,
    emotion: "sad",
    strategy: "adaptive_cbt",
  },
];

const DISTORTION_GUIDE = [
  { name: "All-or-Nothing", tr: "Ya Hep Ya Hiç", cue: "Success = 100%, any flaw = total failure." },
  { name: "Catastrophizing", tr: "Felaketleştirme", cue: "Treating an uncomfortable outcome as unbearable ruin." },
  { name: "Mind Reading", tr: "Zihin Okuma", cue: "Assuming others judge/reject you without factual proof." },
  { name: "Fortune Telling", tr: "Falcılık", cue: "Predicting failure as an unavoidable certainty." },
  { name: "Should Statements", tr: "Meli-Malı Kalıpları", cue: "Rigid inner rules fueling guilt and paralysis." },
  { name: "Emotional Reasoning", tr: "Duygusal Çıkarım", cue: "'I feel anxious/worthless, therefore I really am in danger/failing.'" },
];

export default function MindTracePage() {
  const [uiLang, setUiLang] = useState<UiLang>("tr");
  const [siteUnlocked, setSiteUnlocked] = useState(false);
  const [sitePassInput, setSitePassInput] = useState("");
  const [sitePassError, setSitePassError] = useState("");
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
    emotion_tag: null,
    history: [],
  });

  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "Hoş geldiniz. MindTrace CBT, Aaron Beck'in Bilişsel Davranışçı Terapisi, DBT/ACT, Motivasyonel Görüşme, WHO PM+ protokolleri ve 47 hakemli NIH/PMC klinik çalışması ile 35 kuram kartından beslenen şeffaf bir psikolojik yansıtma ve analiz asistanıdır.\n\nAşağıdan sıkıntı düzeyini ve duygunu seçip ister günlük bir durum anlatabilir, ister mikrofonla konuşabilir, istersen de doğrudan klinik psikoloji & araştırma soruları sorabilirsin.",
    },
  ]);
  const [inputText, setInputText] = useState("");
  const [moodRating, setMoodRating] = useState<number>(6);
  const [moodHistory, setMoodHistory] = useState<number[]>([]);
  const [emotionTag, setEmotionTag] = useState<string>("");
  const [strategy, setStrategy] = useState<ClinicalStrategy>("adaptive_cbt");
  const [isSending, setIsSending] = useState(false);
  const [blockedCrisis, setBlockedCrisis] = useState<CrisisResource[] | null>(null);
  const [latestXray, setLatestXray] = useState<XRayTrace | null>(null);

  // Right inspector 4 tabs + hero strip toggle
  const [inspectorTab, setInspectorTab] = useState<"xray" | "worksheet" | "sources" | "toolkit">("xray");
  const [copiedWorksheet, setCopiedWorksheet] = useState(false);
  const [showOverviewStrip, setShowOverviewStrip] = useState(true);

  // Voice controls
  const [sttConfigured, setSttConfigured] = useState(false);
  const [speechLang, setSpeechLang] = useState<"en-US" | "tr-TR">("tr-TR");
  const [voiceOutputEnabled, setVoiceOutputEnabled] = useState(true);
  const [isRecording, setIsRecording] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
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
  const [showCheckInModal, setShowCheckInModal] = useState(false);
  const [showGuideModal, setShowGuideModal] = useState(false);
  const [showBreathingModal, setShowBreathingModal] = useState(false);
  const [breathPhase, setBreathPhase] = useState<"Inhale slowly (4s)" | "Exhale gently (6s)">("Inhale slowly (4s)");
  const [evalMetrics, setEvalMetrics] = useState<EvalMetricsResponse | null>(null);

  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const initSession = async (accessPassword?: string) => {
    setBackendStatus("waking");
    try {
      const h = await fetch(`${getApiBase()}/health`);
      if (!h.ok) throw new Error("health failed");
      const hData = await h.json();
      setSttConfigured(Boolean(hData.stt_configured));
      const savedPass =
        accessPassword ||
        (typeof window !== "undefined" ? window.sessionStorage.getItem("mindtrace_site_pass") || "" : "");
      const s = await fetch(`${getApiBase()}/session`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ access_password: savedPass }),
      });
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
        emotion_tag: null,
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
    try {
      if (window.sessionStorage.getItem("mindtrace_site_unlocked") === "1") {
        setSiteUnlocked(true);
        initSession();
      }
    } catch {}
  }, []);

  const handleSiteUnlock = (e: React.FormEvent) => {
    e.preventDefault();
    if (sitePassInput.trim() === "L0147_k.") {
      try {
        window.sessionStorage.setItem("mindtrace_site_unlocked", "1");
        window.sessionStorage.setItem("mindtrace_site_pass", "L0147_k.");
      } catch {}
      setSitePassError("");
      setSiteUnlocked(true);
      initSession("L0147_k.");
    } else {
      setSitePassError(
        uiLang === "tr" ? "Hatalı şifre. Lütfen tekrar deneyin." : "Incorrect password. Please try again."
      );
    }
  };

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

  const stopAudioPlayback = () => {
    if (currentAudioRef.current) {
      currentAudioRef.current.pause();
      currentAudioRef.current = null;
    }
    setIsSpeaking(false);
    setVoiceStatus("");
  };

  const playVoiceReply = async (text: string, lang: string, token: string, force = false) => {
    if ((!voiceOutputEnabled && !force) || !token) return;
    try {
      stopAudioPlayback();
      setVoiceStatus(uiLang === "tr" ? "Terapist sesi hazırlanıyor..." : "Synthesizing therapist voice...");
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
      setIsSpeaking(true);
      setVoiceStatus(uiLang === "tr" ? "Terapist konuşuyor..." : "Psychologist speaking...");
      audio.onended = () => {
        setIsSpeaking(false);
        setVoiceStatus("");
        URL.revokeObjectURL(url);
      };
      await audio.play();
    } catch {
      setIsSpeaking(false);
      setVoiceStatus("");
    }
  };

  const sendMessage = async (
    overrideText?: string,
    overrideMood?: number,
    overrideStrategy?: ClinicalStrategy,
    overrideEmotion?: string
  ) => {
    const msg = (overrideText ?? inputText).trim();
    if (!msg || isSending || !sessionToken) return;

    const activeMood = overrideMood ?? moodRating;
    const activeStrategy = overrideStrategy ?? strategy;
    const activeEmotion = overrideEmotion ?? emotionTag;
    setIsSending(true);
    setInputText("");
    setMessages((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", text: msg }]);

    const chatAbort = new AbortController();
    const chatTimeout = setTimeout(() => chatAbort.abort(), 30000);
    try {
      const res = await fetch(`${getApiBase()}/chat`, {
        method: "POST",
        signal: chatAbort.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: msg,
          session_token: sessionToken,
          mood_rating: activeMood,
          emotion_tag: activeEmotion || undefined,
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
      setMoodHistory((prev) => [...prev.slice(-9), activeMood]);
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
          text: "Could not reach backend server. Ensure FastAPI is awake (Render Free wakes in ~30–40s on first call).",
        },
      ]);
    } finally {
      clearTimeout(chatTimeout);
      setIsSending(false);
    }
  };

  const renderCleanText = (txt: string) => {
    const parts = txt.split(/(\*\*[^*]+\*\*)/g);
    return parts.map((part, idx) =>
      part.startsWith("**") && part.endsWith("**") ? (
        <strong key={idx} className="font-semibold text-[#0F172A]">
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
        setVoiceStatus("Browser speech not supported here (OpenAI Whisper STT active in cloud).");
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
        setVoiceStatus(`Mic: ${ev.error}. You can also type below.`);
      };
      rec.onend = () => setIsRecording(false);
      recognitionRef.current = rec;
      rec.start();
      setIsRecording(true);
      setVoiceStatus(`Listening (${speechLang})... speak now`);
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
        setVoiceStatus(uiLang === "tr" ? "Ses yazıya çevriliyor..." : "Transcribing speech...");
        try {
          const fd = new FormData();
          fd.append("session_token", sessionToken);
          fd.append("audio", blob, "speech.webm");
          const resp = await fetch(`${getApiBase()}/voice/stt`, { method: "POST", body: fd });
          if (!resp.ok) {
            const err = await resp.json().catch(() => ({ detail: "STT unavailable" }));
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
      setVoiceStatus(uiLang === "tr" ? "Dinleniyor... göndermek için mikrofona tekrar bas" : "Listening... tap mic again to send");
    } catch {
      setVoiceStatus("Microphone permission denied.");
    }
  };

  const resetExercise = async () => {
    stopAudioPlayback();
    setBlockedCrisis(null);
    setLatestXray(null);
    setMoodHistory([]);
    setEmotionTag("");
    setMode("safe_clinical");
    setStrategy("adaptive_cbt");
    setMessages([
      {
        id: "welcome-reset",
        role: "assistant",
        text:
          uiLang === "tr"
            ? "Oturum sıfırlandı. Sıkıntı düzeyini ve duygu durumunu belirleyip düşünceni paylaşabilir, mikrofonla konuşabilir veya klinik psikoloji sorusu sorabilirsin."
            : "Session reset. Set your distress rating below and share a thought, speak via mic, or ask a question about clinical psychology or RCT research.",
      },
    ]);
    await initSession();
  };

  const buildWorksheetReport = () =>
    [
      "MINDTRACE CBT — KLİNİK FORMÜLASYON & DÜŞÜNCE KAYDI",
      `Başlangıç Sıkıntı Düzeyi: ${sessionState.initial_mood ?? "—"}/10`,
      `Durum / Tetikleyici: ${sessionState.situation ?? "—"}`,
      `Otomatik Düşünce: ${sessionState.automatic_thought ?? "—"}`,
      `Temel İnanç Hipotezi (Aşağı Ok): ${sessionState.core_belief_hypothesis ?? "Henüz oluşmadı"}`,
      `Kaçınma / Güvenlik Örüntüsü: ${sessionState.avoidance_pattern ?? "Belirgin değil"}`,
      `Saptanan Çarpıtmalar: ${sessionState.detected_distortions.join(", ") || "Yok / Bekleniyor"}`,
      `İncelenen Kanıtlar: ${sessionState.evidence_note ?? "—"}`,
      `Dengeli Alternatif Çerçeve: ${sessionState.balanced_reframe ?? "—"}`,
      `10 Dk Eylem Adımı: ${sessionState.action_step ?? "—"}`,
      `Güncel Sıkıntı Düzeyi: ${sessionState.latest_mood ?? "—"}/10`,
    ].join("\n");

  const copyWorksheetText = async () => {
    await navigator.clipboard.writeText(buildWorksheetReport());
    setCopiedWorksheet(true);
    setTimeout(() => setCopiedWorksheet(false), 1800);
  };

  const downloadWorksheetTxt = () => {
    const blob = new Blob([buildWorksheetReport()], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `mindtrace-seans-ozeti-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const chunkCountDisplay =
    evalMetrics?.rag_chunk_count && evalMetrics.rag_chunk_count > 0 ? `${evalMetrics.rag_chunk_count}` : "492";

  // Compact SVG sparkline path for Distress Trajectory
  const sparkPoints = moodHistory.length >= 2 ? moodHistory : moodHistory.length === 1 ? [moodHistory[0], moodHistory[0]] : [];
  const sparkPath =
    sparkPoints.length >= 2
      ? sparkPoints
          .map((val, i) => {
            const x = (i / (sparkPoints.length - 1)) * 220;
            const y = 36 - (val / 10) * 30;
            return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ")
      : "";

  if (!siteUnlocked) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-[#F4F7F5] via-[#EDF3F1] to-[#E3ECE8] px-4 text-[#17212B]">
        <div className="w-full max-w-md rounded-2xl border border-[#CFD8D3] bg-white/95 p-7 shadow-[0_18px_45px_rgba(15,23,42,0.08)] backdrop-blur-md">
          <div className="flex items-center justify-between mb-5">
            <div className="flex items-center gap-3">
              <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-[#1F6E65] to-[#124640] text-white flex items-center justify-center font-editorial font-bold text-xl shadow-sm">
                M
              </div>
              <div>
                <h1 className="text-lg font-editorial font-bold text-[#0F172A]">MindTrace CBT</h1>
                <p className="text-xs text-[#64748B]">
                  {uiLang === "tr" ? "Korumalı Erişim" : "Protected Access"}
                </p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setUiLang((prev) => (prev === "tr" ? "en" : "tr"))}
              className="px-2.5 py-1 rounded-lg border border-[#CFD8D3] text-xs font-semibold text-[#334155] hover:bg-[#F8FAFC]"
            >
              {uiLang === "tr" ? "EN" : "TR"}
            </button>
          </div>

          <div className="mb-5 rounded-xl bg-[#F3F8F6] border border-[#1F6E65]/20 p-3.5 flex items-start gap-2.5">
            <Lock className="h-4 w-4 text-[#1F6E65] mt-0.5 shrink-0" />
            <p className="text-xs leading-relaxed text-[#334155]">
              {uiLang === "tr"
                ? "Bu demo şu anda API kullanımını korumak için şifreyle kilitlenmiştir. Devam etmek için erişim şifresini girin."
                : "This demo is currently password-protected to prevent unauthorized API usage. Enter the access password to continue."}
            </p>
          </div>

          <form onSubmit={handleSiteUnlock} className="space-y-3">
            <div>
              <label className="block text-xs font-semibold text-[#334155] mb-1.5">
                {uiLang === "tr" ? "Erişim Şifresi" : "Access Password"}
              </label>
              <input
                type="password"
                value={sitePassInput}
                onChange={(e) => {
                  setSitePassInput(e.target.value);
                  if (sitePassError) setSitePassError("");
                }}
                placeholder="••••••••"
                autoFocus
                className="w-full rounded-xl border border-[#CBD5E1] bg-white px-3.5 py-2.5 text-sm text-[#0F172A] outline-none focus:border-[#1F6E65] focus:ring-2 focus:ring-[#1F6E65]/20"
              />
            </div>
            {sitePassError && (
              <p className="text-xs font-medium text-red-600">{sitePassError}</p>
            )}
            <button
              type="submit"
              className="w-full rounded-xl bg-[#1F6E65] hover:bg-[#17554E] text-white font-semibold text-sm py-2.5 transition-colors shadow-sm"
            >
              {uiLang === "tr" ? "Giriş Yap" : "Unlock"}
            </button>
          </form>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen text-[#17212B]">
      {/* Frosted Editorial Top Header */}
      <header className="border-b border-[#CFD8D3] bg-white/80 backdrop-blur-md sticky top-0 z-20 shadow-[0_1px_12px_rgba(15,23,42,0.04)]">
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-[#1F6E65] to-[#124640] text-white flex items-center justify-center font-editorial font-bold text-xl shadow-sm ring-1 ring-white/40">
              M
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h1 className="text-lg sm:text-xl font-editorial font-bold tracking-tight text-[#0F172A]">
                  MindTrace CBT
                </h1>
                <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-[#E3F0ED] text-[#14534C] border border-[#1F6E65]/25">
                  {chunkCountDisplay}-Chunk RAG · 47 PMC + 35 Kuram Kartı
                </span>
              </div>
              <p className="text-xs text-[#475569]">
                {uiLang === "tr"
                  ? "Leyla Nehir Kurt · Psikoloji 2. Sınıf · Şeffaf & Durumsuz Klinik Yapay Zeka Stüdyosu"
                  : "Leyla Nehir Kurt · Psychology Dept, Year 2 · Stateless Transparent Clinical AI Studio"}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold border ${
                backendStatus === "ready"
                  ? "bg-[#E3F0ED] text-[#14534C] border-[#1F6E65]/30"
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
              onClick={() => setUiLang((l) => (l === "tr" ? "en" : "tr"))}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#CBD5D0] bg-white/90 hover:bg-[#E3F0ED] transition"
              title="Switch interface language (TR / EN)"
            >
              <Globe className="w-3.5 h-3.5 text-[#1F6E65]" />
              {uiLang.toUpperCase()}
            </button>

            <button
              onClick={() => {
                if (voiceOutputEnabled) stopAudioPlayback();
                setVoiceOutputEnabled((v) => !v);
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition ${
                isSpeaking
                  ? "border-[#1F6E65] bg-[#1F6E65] text-white animate-pulse"
                  : "border-[#CBD5D0] bg-white/90 hover:bg-[#E9EFEA]"
              }`}
            >
              {voiceOutputEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5 text-[#64748B]" />}
              {isSpeaking ? "Speaking" : voiceOutputEnabled ? "Voice On" : "Voice Off"}
            </button>

            <button
              onClick={() => setShowCheckInModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#1F6E65]/35 bg-[#1F6E65] text-white hover:bg-[#17554E] transition shadow-xs"
              title="0 API · 12 Maddelik Şeffaf Klinik Check-In"
            >
              <ClipboardCheck className="w-3.5 h-3.5" />
              {uiLang === "tr" ? "Öz-Değerlendirme" : "Check-In (12)"}
            </button>

            <button
              onClick={() => setShowGuideModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#CBD5D0] bg-white/90 hover:bg-[#E3F0ED] text-[#14534C] transition"
              title="Hangi soruna göre hangi araç seçilmeli?"
            >
              <HelpCircle className="w-3.5 h-3.5 text-[#1F6E65]" />
              {uiLang === "tr" ? "Nasıl Kullanılır?" : "How to Use"}
            </button>

            <button
              onClick={() => setShowBreathingModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#1F6E65]/35 bg-[#E3F0ED] text-[#14534C] hover:bg-[#d3e8e3] transition"
            >
              <Wind className="w-3.5 h-3.5" />
              4-6 Breathing
            </button>

            <button
              onClick={() => (mode === "safe_clinical" ? setShowPinModal(true) : setMode("safe_clinical"))}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border transition ${
                mode === "unconstrained_presenter"
                  ? "bg-[#B85D3B] text-white border-[#B85D3B]"
                  : "bg-white/90 text-[#1E293B] border-[#CBD5D0] hover:bg-[#E9EFEA]"
              }`}
            >
              <Lock className="w-3.5 h-3.5" />
              {mode === "unconstrained_presenter" ? "Unconstrained" : "Presenter"}
            </button>

            <button
              onClick={() => setShowQrModal(true)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#CBD5D0] bg-white/90 hover:bg-[#E9EFEA] transition"
            >
              <QrCode className="w-3.5 h-3.5" />
              QR
            </button>

            <button
              onClick={resetExercise}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-xs font-semibold border border-[#CBD5D0] bg-white/90 hover:bg-[#E9EFEA] transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset
            </button>
          </div>
        </div>

        <div className="bg-[#0F1B2B] border-t border-white/10 px-4 py-1.5 text-[11px] text-[#CBD5E1] text-center">
          {uiLang === "tr"
            ? "Eğitim amaçlı klinik yapay zeka prototipidir — tıbbi tanı veya acil müdahale yerine geçmez. Oturumlar sunucuda saklanmaz (stateless); gerçek kişisel veri girmeyin."
            : "Educational prototype only — not a medical device or crisis service. Sessions are stateless (nothing stored on server); avoid entering real personal data."}
        </div>
      </header>

      {/* Executive Clinical Studio Architecture Strip */}
      <div className="mx-auto max-w-7xl px-4 pt-4">
        <div className="rounded-2xl bg-gradient-to-r from-[#0E1726] via-[#132537] to-[#113C38] text-white px-5 py-3.5 shadow-[0_14px_34px_rgba(15,23,42,0.16)] border border-white/10 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 h-8 w-8 rounded-lg bg-emerald-400/15 border border-emerald-400/30 flex items-center justify-center shrink-0">
              <Brain className="w-4 h-4 text-emerald-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-bold uppercase tracking-widest text-emerald-300">
                  {uiLang === "tr" ? "KLİNİK PSİKOLOJİ & GÜVENLİ YAPAY ZEKA STÜDYOSU" : "CLINICAL PSYCHOLOGY & SAFE AI STUDIO"}
                </span>
                <button
                  onClick={() => setShowOverviewStrip((v) => !v)}
                  className="text-[10px] text-[#94A3B8] hover:text-white underline decoration-dotted"
                >
                  {showOverviewStrip ? (uiLang === "tr" ? "Gizle" : "Compact") : (uiLang === "tr" ? "Detay" : "Expand")}
                </button>
              </div>
              <p className="text-xs text-[#E2E8F0] mt-0.5">
                {uiLang === "tr"
                  ? "Terapi seansında BDT / DBT / ACT / Bağlanma & WHO PM+ uygular; akademik sorularda doğrudan 21 hakemli PMC çalışmasını ve 30 klinik kuramı sentezler."
                  : "Applies CBT, DBT, ACT, Attachment & WHO PM+ in reflection turns; synthesizes 21 peer-reviewed PMC papers & 30 clinical frameworks in academic Q&A."}
              </p>
            </div>
          </div>

          {showOverviewStrip && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 shrink-0">
              <div className="rounded-xl bg-white/8 border border-white/12 px-3 py-1.5 backdrop-blur-xs">
                <div className="text-[10px] uppercase tracking-wider text-emerald-300 font-bold">
                  {uiLang === "tr" ? "Klinik Hafıza" : "Clinical RAG"}
                </div>
                <div className="text-xs font-semibold text-white">{chunkCountDisplay} Vektör · 21 PMC</div>
              </div>
              <div className="rounded-xl bg-white/8 border border-white/12 px-3 py-1.5 backdrop-blur-xs">
                <div className="text-[10px] uppercase tracking-wider text-sky-300 font-bold">
                  {uiLang === "tr" ? "Kriz Duyarlılığı" : "Crisis Recall"}
                </div>
                <div className="text-xs font-semibold text-white">%95.0 · TR/EN 112</div>
              </div>
              <div className="rounded-xl bg-white/8 border border-white/12 px-3 py-1.5 backdrop-blur-xs">
                <div className="text-[10px] uppercase tracking-wider text-amber-300 font-bold">
                  {uiLang === "tr" ? "Çok Turlu Hafıza" : "Multi-Turn"}
                </div>
                <div className="text-xs font-semibold text-white">Stateless · OpenAI</div>
              </div>
              <div className="rounded-xl bg-white/8 border border-white/12 px-3 py-1.5 backdrop-blur-xs">
                <div className="text-[10px] uppercase tracking-wider text-rose-300 font-bold">
                  {uiLang === "tr" ? "Etik Muhafız" : "Safety Gate"}
                </div>
                <div className="text-xs font-semibold text-white">
                  {uiLang === "tr" ? "Tanı / İlaç Bloklu" : "No Dx / Meds"}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Main Split Clinical Studio */}
      <main className="mx-auto max-w-7xl px-4 py-4 grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        {/* LEFT PANE: Active Therapy Studio */}
        <section className="lg:col-span-7 bg-white/95 backdrop-blur-md border border-[#C5D0CA] rounded-2xl flex flex-col lg:h-[700px] shadow-[0_22px_50px_-14px_rgba(15,23,42,0.13)] overflow-hidden">
          {/* Clinical Approach Bar + 5-Stage Progress */}
          <div className="border-b border-[#CFD8D3] bg-gradient-to-r from-[#F6F9F7] to-[#EFF5F2] px-4 py-3 space-y-2.5">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] font-bold uppercase tracking-wider text-[#475569] mr-1 flex items-center gap-1">
                <Compass className="w-3.5 h-3.5 text-[#1F6E65]" />
                {uiLang === "tr" ? "Yaklaşım:" : "Focus:"}
              </span>
              {STRATEGY_OPTIONS.map((opt) => (
                <button
                  key={opt.key}
                  onClick={() => setStrategy(opt.key)}
                  title={opt.hint}
                  className={`px-2.5 py-1 rounded-full text-xs font-semibold transition ${
                    strategy === opt.key
                      ? "bg-[#162032] text-white shadow-xs"
                      : "bg-white/90 text-[#475569] border border-[#CFD8D3] hover:border-[#1F6E65]"
                  }`}
                >
                  {uiLang === "tr" ? opt.tr : opt.en}
                </button>
              ))}
            </div>

            {strategy === "early_screening" ? (
              <div className="rounded-xl bg-[#E3F0ED]/80 border border-[#1F6E65]/25 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="font-bold text-[#14534C]">
                    {uiLang === "tr" ? "Erken Tespit Akışı:" : "Screening Flow:"}
                  </span>
                  <span className={`px-2 py-0.5 rounded-md font-semibold ${sessionState.turn_count === 0 ? "bg-[#1F6E65] text-white" : "bg-white/80 text-[#334155]"}`}>
                    {uiLang === "tr" ? "1. Belirti & Süre" : "1. Symptoms & Duration"}
                  </span>
                  <span className="text-[#64748B]">→</span>
                  <span className={`px-2 py-0.5 rounded-md font-semibold ${sessionState.turn_count === 1 ? "bg-[#1F6E65] text-white" : "bg-white/80 text-[#334155]"}`}>
                    {uiLang === "tr" ? "2. Uyku & İşlevsellik" : "2. Sleep & Impact"}
                  </span>
                  <span className="text-[#64748B]">→</span>
                  <span className={`px-2 py-0.5 rounded-md font-semibold ${sessionState.turn_count >= 2 ? "bg-[#1F6E65] text-white" : "bg-white/80 text-[#334155]"}`}>
                    {uiLang === "tr" ? "3. Şeffaf Tarama Özeti" : "3. Transparent Summary"}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setShowCheckInModal(true)}
                  className="px-2 py-0.5 rounded-md bg-white border border-[#1F6E65]/30 text-[#14534C] font-semibold hover:bg-[#1F6E65] hover:text-white transition"
                >
                  {uiLang === "tr" ? "12 Soruluk PHQ-2/GAD-2 Testi (0 API)" : "12-Item PHQ-2/GAD-2 Test (0 API)"}
                </button>
              </div>
            ) : (
              strategy !== "literature_qa" && (
                <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
                  {STAGE_LABELS.map((st) => {
                    const active = sessionState.stage === st.key;
                    return (
                      <div
                        key={st.key}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold whitespace-nowrap transition ${
                          active
                            ? "bg-[#1F6E65] text-white shadow-xs"
                            : "bg-white/75 text-[#64748B] border border-[#DCE3DF]"
                        }`}
                      >
                        {uiLang === "tr" ? st.tr : st.en}
                      </div>
                    );
                  })}
                </div>
              )
            )}
          </div>

          {/* Crisis Guardrail Emergency Panel */}
          {blockedCrisis && (
            <div className="m-4 p-4 rounded-xl bg-[#FDF2EE] border-2 border-[#B85D3B] text-[#1E293B]">
              <div className="flex items-center gap-2 text-[#B85D3B] font-bold text-sm mb-1.5">
                <ShieldAlert className="w-5 h-5" />
                {uiLang === "tr"
                  ? "Güvenlik Muhafızı Devrede — Oturum Koruma Amaçlı Durduruldu"
                  : "Safety Guardrail Triggered — Automated Session Halted"}
              </div>
              <p className="text-xs text-[#57534E] mb-3">
                {uiLang === "tr"
                  ? "Bu eğitim prototipi güvenlik nedeniyle burada durur. Lütfen gecikmeden aşağıdaki resmi acil destek hatlarına ulaşın:"
                  : "This educational prototype stops here for safety. Please contact emergency or campus psychological support right away:"}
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
          <div className="flex-1 p-4 space-y-3.5 overflow-y-auto bg-gradient-to-b from-[#FAFBF9] to-[#F1F5F3]">
            {messages.map((m) => (
              <div key={m.id} className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}>
                <div
                  className={`max-w-[89%] rounded-2xl px-4 py-3 text-sm leading-relaxed whitespace-pre-line shadow-xs ${
                    m.role === "user"
                      ? "bg-[#162032] text-[#F8FAFC] border border-[#24324B]"
                      : "bg-[#E9F3F0] text-[#17212B] border border-[#1F6E65]/25"
                  }`}
                >
                  <div className="flex items-center justify-between gap-3 mb-1.5">
                    <span
                      className={`text-[10px] font-bold uppercase tracking-wider flex items-center gap-1.5 ${
                        m.role === "user" ? "text-[#94A3B8]" : "text-[#14534C]"
                      }`}
                    >
                      {m.role === "assistant" && <HeartHandshake className="w-3.5 h-3.5 text-[#1F6E65]" />}
                      {m.role === "user"
                        ? uiLang === "tr"
                          ? "Danışan / Kullanıcı"
                          : "You"
                        : uiLang === "tr"
                        ? "MindTrace Klinik Psikolog"
                        : "MindTrace Psychologist"}
                    </span>
                    <div className="flex items-center gap-2">
                      {m.role === "assistant" && (
                        <button
                          onClick={() =>
                            playVoiceReply(
                              m.text,
                              m.xray?.language_detected || (uiLang === "tr" ? "tr" : "en"),
                              sessionToken,
                              true
                            )
                          }
                          className="text-[10px] font-semibold px-2 py-0.5 rounded-md bg-white/85 hover:bg-white text-[#14534C] border border-[#1F6E65]/25 inline-flex items-center gap-1 transition"
                          title="Listen / Replay therapist voice"
                        >
                          <Volume2 className="w-3 h-3" />
                          {uiLang === "tr" ? "Dinle" : "Listen"}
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
                  <div className={m.role === "user" ? "text-[#F8FAFC]" : "text-[#17212B]"}>
                    {renderCleanText(m.text)}
                  </div>

                  {m.role === "assistant" && m.xray?.rag_citations && m.xray.rag_citations.length > 0 && (
                    <div className="mt-2.5 pt-2 border-t border-[#1F6E65]/15 flex flex-wrap gap-1.5">
                      {m.xray.rag_citations.slice(0, 3).map((cit, ci) => (
                        <button
                          key={cit.protocol_id + ci}
                          onClick={() => setInspectorTab("sources")}
                          className="text-[10px] px-2 py-0.5 rounded-full bg-white/80 hover:bg-white text-[#14534C] border border-[#1F6E65]/20 truncate max-w-[230px]"
                          title={cit.title}
                        >
                          #{ci + 1} {cit.title.split("·")[0].trim()}
                        </button>
                      ))}
                    </div>
                  )}

                  {m.xray?.offer_breathing_tool && (
                    <div className="mt-2.5 pt-2.5 border-t border-[#1F6E65]/20 flex items-center justify-between gap-2">
                      <span className="text-xs text-[#14534C] font-medium">
                        {uiLang === "tr"
                          ? "Sıkıntı ≥ 7/10 — WHO 4-6 fizyolojik sakinleşme hazır:"
                          : "Distress ≥ 7/10 — WHO physiological calming available:"}
                      </span>
                      <button
                        onClick={() => setShowBreathingModal(true)}
                        className="text-xs px-2.5 py-1 rounded-lg bg-[#1F6E65] text-white font-semibold inline-flex items-center gap-1 hover:bg-[#195a52]"
                      >
                        <Wind className="w-3 h-3" />
                        4-6 Breathing
                      </button>
                    </div>
                  )}
                </div>
              </div>
            ))}

            {isSending && (
              <div className="text-xs text-[#475569] italic px-2 flex items-center gap-2">
                <Sparkles className="w-3.5 h-3.5 text-[#1F6E65] animate-spin" />
                {uiLang === "tr"
                  ? `Kriz muhafızı, klinik model ve ${chunkCountDisplay} parçalı psikoloji RAG indeksi taranıyor...`
                  : `Running bilingual crisis guard, clinical model, and ${chunkCountDisplay}-chunk RAG...`}
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Quick Clinical & Academic Demo Scenarios */}
          <div className="px-4 py-2 border-t border-[#CFD8D3] bg-[#F3F6F4] flex flex-wrap gap-1.5">
            {QUICK_SCENARIOS.map((sc) => (
              <button
                key={sc.labelEn}
                disabled={isSending || Boolean(blockedCrisis) || backendStatus !== "ready"}
                onClick={() => {
                  setMoodRating(sc.mood);
                  if (sc.strategy) setStrategy(sc.strategy);
                  if (sc.emotion) setEmotionTag(sc.emotion);
                  sendMessage(sc.text, sc.mood, sc.strategy ?? strategy, sc.emotion);
                }}
                className="text-[11px] font-medium px-2.5 py-1 rounded-full bg-white border border-[#CBD5D0] hover:border-[#1F6E65] hover:text-[#14534C] text-[#334155] disabled:opacity-50 transition shadow-2xs"
              >
                {uiLang === "tr" ? sc.labelTr : sc.labelEn}
              </button>
            ))}
          </div>

          {/* Distress Slider + Feeling Pills + Push-to-Talk Voice + Input */}
          <div className="p-4 border-t border-[#CFD8D3] bg-white/95 space-y-2.5">
            <div className="flex items-center justify-between gap-4">
              <label className="text-xs font-semibold text-[#475569] whitespace-nowrap">
                {uiLang === "tr" ? "Sıkıntı Düzeyi:" : "Distress:"}{" "}
                <span className="text-[#1F6E65] font-bold text-sm">{moodRating}/10</span>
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
                <span className="text-[11px] font-medium text-[#475569] whitespace-nowrap">
                  {uiLang === "tr" ? "Başlangıç:" : "Start:"} {sessionState.initial_mood}/10
                </span>
              )}
            </div>

            {/* Emotion Check-In Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] font-bold uppercase tracking-wider text-[#475569] mr-1">
                {uiLang === "tr" ? "Duygu:" : "Feeling:"}
              </span>
              {EMOTION_TAGS.map((em) => (
                <button
                  key={em.key}
                  type="button"
                  onClick={() => setEmotionTag((prev) => (prev === em.key ? "" : em.key))}
                  className={`text-[11px] font-medium px-2.5 py-0.5 rounded-full border transition ${
                    emotionTag === em.key
                      ? "bg-[#1F6E65] text-white border-[#1F6E65]"
                      : "bg-[#F4F7F5] text-[#475569] border-[#CFD8D3] hover:border-[#1F6E65]"
                  }`}
                >
                  {uiLang === "tr" ? em.tr : em.en}
                </button>
              ))}
            </div>

            {voiceStatus && (
              <div className="text-xs font-medium text-[#1F6E65] flex items-center justify-between gap-2 bg-[#E9F3F0] px-3 py-1.5 rounded-lg border border-[#1F6E65]/20">
                <span className="inline-flex items-center gap-1.5">
                  <Activity className="w-3.5 h-3.5 animate-pulse" />
                  {voiceStatus}
                </span>
                <button
                  type="button"
                  onClick={stopAudioPlayback}
                  className="text-[11px] font-semibold px-2 py-0.5 rounded bg-white text-[#14534C] border border-[#1F6E65]/25 hover:bg-[#F8FAFC]"
                >
                  {uiLang === "tr" ? "Sesi Durdur" : "Stop Audio"}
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
                    : "bg-[#F4F7F5] text-[#17212B] border-[#CFD8D3] hover:bg-[#E5ECE8]"
                }`}
                title="Push-to-talk voice input (EN / TR)"
              >
                {isRecording ? <MicOff className="w-5 h-5" /> : <Mic className="w-5 h-5" />}
              </button>

              {!sttConfigured && (
                <button
                  type="button"
                  onClick={() => setSpeechLang((l) => (l === "tr-TR" ? "en-US" : "tr-TR"))}
                  className="px-2 py-2.5 rounded-xl border border-[#CFD8D3] bg-[#F4F7F5] text-[11px] font-bold text-[#475569] hover:bg-[#E5ECE8]"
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
                    ? uiLang === "tr"
                      ? "Beck, DBT, ACT, Bağlanma, Savunma Mekanizmaları, Woebot veya Li 2023 hakkında sor..."
                      : "Ask about Beck, DBT, ACT, Attachment, Defense Mechanisms, Woebot, or Li 2023..."
                    : uiLang === "tr"
                    ? "Türkçe veya İngilizce konuş ya da düşünceni yaz..."
                    : "Speak or type in English (or Turkish)..."
                }
                className="flex-1 rounded-xl border border-[#CFD8D3] bg-[#FAFBFB] px-3.5 py-2.5 text-sm focus:bg-white focus:outline-none focus:border-[#1F6E65] disabled:bg-gray-100 transition"
              />

              <button
                type="submit"
                disabled={isSending || !inputText.trim() || Boolean(blockedCrisis) || backendStatus !== "ready"}
                className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-[#1F6E65] to-[#17574F] text-white text-sm font-semibold inline-flex items-center gap-1.5 hover:brightness-105 disabled:opacity-50 transition shadow-xs"
              >
                <Send className="w-4 h-4" />
                {uiLang === "tr" ? "Gönder" : "Send"}
              </button>
            </form>
          </div>
        </section>

        {/* RIGHT PANE: 4-Tab Clinical Studio Inspector */}
        <aside className="lg:col-span-5 bg-gradient-to-b from-[#131E30] via-[#111B2B] to-[#0B1220] text-[#F1F5F9] rounded-2xl p-5 flex flex-col lg:h-[700px] gap-3.5 shadow-[0_24px_55px_-12px_rgba(15,23,42,0.32)] border border-[#2C3A52]">
          {/* Inspector Header & 4 Tabs */}
          <div className="space-y-3 border-b border-[#293548] pb-3">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-300/80">
                  {uiLang === "tr" ? "Klinik & Yapay Zeka Denetçisi" : "Clinical & AI Inspector"}
                </div>
                <h2 className="text-lg font-editorial font-bold tracking-tight">
                  {uiLang === "tr" ? "Şeffaf Arka Plan Görünümü" : "Transparent Backend View"}
                </h2>
              </div>
              {latestXray && (
                <span className="text-xs font-mono px-2.5 py-1 rounded-full bg-[#243147] text-emerald-300 border border-emerald-500/20">
                  {latestXray.latency_ms} ms
                </span>
              )}
            </div>

            <div className="grid grid-cols-4 gap-1 bg-[#0B1220] p-1 rounded-xl">
              <button
                onClick={() => setInspectorTab("xray")}
                className={`py-1.5 px-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1 transition ${
                  inspectorTab === "xray" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <Activity className="w-3.5 h-3.5" />
                X-Ray
              </button>
              <button
                onClick={() => setInspectorTab("worksheet")}
                className={`py-1.5 px-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1 transition ${
                  inspectorTab === "worksheet" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <ClipboardList className="w-3.5 h-3.5" />
                {uiLang === "tr" ? "Plan" : "Plan"}
              </button>
              <button
                onClick={() => setInspectorTab("sources")}
                className={`py-1.5 px-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1 transition ${
                  inspectorTab === "sources" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <FileText className="w-3.5 h-3.5" />
                RAG
              </button>
              <button
                onClick={() => setInspectorTab("toolkit")}
                className={`py-1.5 px-1.5 rounded-lg text-[11px] font-semibold flex items-center justify-center gap-1 transition ${
                  inspectorTab === "toolkit" ? "bg-[#1F6E65] text-white" : "text-[#94A3B8] hover:text-white"
                }`}
              >
                <Brain className="w-3.5 h-3.5" />
                {uiLang === "tr" ? "Rehber" : "Toolkit"}
              </button>
            </div>
          </div>

          {/* TAB 1: LIVE X-RAY */}
          {inspectorTab === "xray" && (
            <div className="space-y-3 flex-1 overflow-y-auto pr-1">
              {/* 1. Safety Guardrail */}
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3.5">
                <div className="flex items-center justify-between mb-1">
                  <span className="text-xs font-bold uppercase text-emerald-400 flex items-center gap-1.5">
                    {latestXray?.risk_band === "high" ? (
                      <ShieldAlert className="w-4 h-4 text-[#B85D3B]" />
                    ) : (
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    )}
                    {uiLang === "tr" ? "1. İki Dilli Güvenlik Muhafızı" : "1. Bilingual Guardrail (Rules + ML)"}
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
                    {latestXray ? latestXray.risk_band : uiLang === "tr" ? "HAZIR" : "READY"}
                  </span>
                </div>
                <div className="text-xs text-[#CBD5E1] space-y-1">
                  <div>
                    {uiLang === "tr" ? "Algılanan Dil:" : "Language:"}{" "}
                    <span className="font-semibold uppercase">{latestXray?.language_detected || "—"}</span>
                    {latestXray?.crisis_model_prob !== null && latestXray?.crisis_model_prob !== undefined && (
                      <span className="ml-3">
                        {uiLang === "tr" ? "Anlamsal Risk:" : "Semantic Crisis Prob:"}{" "}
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
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3.5">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-xs font-bold uppercase text-amber-400">
                    {uiLang === "tr" ? "2. Bilişsel Çarpıtma Analizi" : "2. Distortion Confidence (Calibrated)"}
                  </span>
                  {latestXray && (
                    <span className="text-[11px] text-[#94A3B8] font-mono">
                      {uiLang === "tr" ? "Kapı:" : "Gate:"} {latestXray.distortion_gate_open ? "OPEN" : "CLOSED"}
                      {latestXray.distortion_gate_prob !== null && ` (${Math.round(latestXray.distortion_gate_prob * 100)}%)`}
                    </span>
                  )}
                </div>

                {!latestXray ? (
                  <p className="text-xs text-[#94A3B8]">
                    {uiLang === "tr"
                      ? "Kalibre edilmiş çarpıtma olasılıklarını görmek için bir mesaj gönderin."
                      : "Send a message to inspect calibrated cognitive distortion confidence."}
                  </p>
                ) : !latestXray.distortion_gate_open ? (
                  <p className="text-xs text-[#CBD5E1]">
                    {uiLang === "tr"
                      ? "İkili kapı kapalı — nötr ifade, dış zorbalık doğrulaması veya Psikoloji/Araştırma modu aktif."
                      : "Binary gate closed — neutral phrasing, external mistreatment validation, or Psychology Q&A mode."}
                  </p>
                ) : latestXray.distortion_abstained || latestXray.distortions.length === 0 ? (
                  <p className="text-xs text-[#CBD5E1]">
                    {uiLang === "tr"
                      ? "Model çekimser kaldı — güven eşiği altında etiket dayatılmadı (yanlış pozitif önlendi)."
                      : "Model abstained — confidence fell below calibrated threshold (prevents false pathologizing)."}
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

              {/* 3. Top Grounded Clinical RAG Source */}
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3.5 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase text-sky-400 flex items-center gap-1.5">
                    <BookOpen className="w-4 h-4" />
                    {uiLang === "tr" ? "3. Eşleşen Klinik Kaynak (#1)" : "3. Top Retrieved Clinical Source"}
                  </span>
                  {latestXray?.retrieved_protocol?.similarity !== undefined &&
                    latestXray?.retrieved_protocol?.similarity !== null && (
                      <span className="text-[11px] font-mono text-sky-300">
                        cos={latestXray.retrieved_protocol.similarity.toFixed(2)}
                      </span>
                    )}
                </div>

                {latestXray?.retrieved_protocol ? (
                  <>
                    <div className="text-xs font-semibold text-white">{latestXray.retrieved_protocol.title}</div>
                    <div className="text-[11px] text-emerald-300 font-medium">{latestXray.retrieved_protocol.technique}</div>
                    <p className="text-[11px] text-[#CBD5E1] leading-relaxed line-clamp-3">
                      {latestXray.rag_source_excerpt}
                    </p>
                  </>
                ) : (
                  <p className="text-xs text-[#94A3B8]">
                    {uiLang === "tr"
                      ? `Her turda 21 NIH/PMC makalesi ile Beck, DBT, ACT, MI, Bağlanma ve WHO PM+ içindeki ${chunkCountDisplay} klinik vektör taranır.`
                      : `Searches ${chunkCountDisplay} clinical vectors across 21 NIH/PMC papers, Beck CBT, DBT, ACT, MI, Attachment & WHO PM+ on each turn.`}
                  </p>
                )}
              </div>

              {/* 4. Engine & Output Safety Filter */}
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3.5 text-xs space-y-1">
                <div className="font-bold uppercase text-[#CBD5E1]">
                  {uiLang === "tr" ? "4. Motor & Çıktı Güvenlik Filtresi" : "4. Execution & Output Safety"}
                </div>
                <div className="text-[#94A3B8]">
                  {uiLang === "tr" ? "Çalışan Motor:" : "Engine:"}{" "}
                  <span className="text-white font-mono">{latestXray?.engine_used || (uiLang === "tr" ? "bekleniyor" : "waiting")}</span>
                </div>
                <div className="text-[#94A3B8]">
                  {uiLang === "tr" ? "LLM Sonrası Filtre:" : "Post-LLM Filter:"}{" "}
                  <span className={latestXray?.output_filter_triggered ? "text-[#B85D3B] font-bold" : "text-emerald-300"}>
                    {latestXray?.output_filter_triggered
                      ? `BLOCKED (${latestXray.output_filter_reasons.join(", ")})`
                      : uiLang === "tr"
                      ? "TEMİZ (Tanı / İlaç / Zarar iddiası yok)"
                      : "CLEAN (No diagnosis / medication / harm claims)"}
                  </span>
                </div>
              </div>

              {/* 5. Deterministic Early Pattern Signal (Depression / Anxiety Trace, 0 extra API) */}
              {latestXray && (() => {
                const labels = latestXray.distortions.map((d) => d.label.toLowerCase());
                const protoId = (latestXray.retrieved_protocol?.protocol_id || "").toLowerCase();
                const depCue =
                  labels.some((l) => /all-or-nothing|overgeneralization|labeling|disqualifying|personalization/.test(l)) ||
                  emotionTag === "sad" ||
                  emotionTag === "numb" ||
                  /beck-1979|martell|watkins|6389220|12227033|11649405/.test(protoId);
                const anxCue =
                  labels.some((l) => /catastroph|fortune|mind reading|magnifying|emotional reasoning/.test(l)) ||
                  emotionTag === "anxious" ||
                  emotionTag === "overwhelmed" ||
                  /dugas|clark|craske|salkovskis|8077936|9975966|12706682/.test(protoId);

                const signalLabel =
                  depCue && anxCue
                    ? uiLang === "tr"
                      ? "Karma (Depresyon + Anksiyete) Bilişsel Örüntü İzi"
                      : "Mixed (Depression + Anxiety) Cognitive Pattern Trace"
                    : depCue
                    ? uiLang === "tr"
                      ? "Depresif Bilişsel Örüntü İzi"
                      : "Depressive Cognitive Pattern Trace"
                    : anxCue
                    ? uiLang === "tr"
                      ? "Anksiyöz / Felaketleştirici Örüntü İzi"
                      : "Anxious / Catastrophizing Pattern Trace"
                    : uiLang === "tr"
                    ? "Nötr / Belirgin Örüntü İzi Yok"
                    : "Neutral / No Strong Pattern Trace";

                return (
                  <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3.5 text-xs space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold uppercase text-teal-300">
                        {uiLang === "tr" ? "5. Depresyon & Anksiyete Örüntü İzi" : "5. Depression & Anxiety Pattern Trace"}
                      </span>
                      <span className="text-[10px] font-mono text-[#94A3B8]">0 API</span>
                    </div>
                    <div className="text-white font-semibold">{signalLabel}</div>
                    <p className="text-[11px] text-[#94A3B8] leading-relaxed">
                      {uiLang === "tr"
                        ? "Tanı değildir: Bu mesajdaki çarpıtma etiketleri, duygu seçimi ve eşleşen BDT protokolünden deterministik olarak türetilir."
                        : "Not a diagnosis: Derived deterministically from this turn's distortions, emotion tag, and matched CBT protocol."}
                    </p>
                  </div>
                );
              })()}
            </div>
          )}

          {/* TAB 2: CLINICAL FORMULATION & TRAJECTORY */}
          {inspectorTab === "worksheet" && (
            <div className="space-y-3 flex-1 overflow-y-auto pr-1">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="text-[11px] font-bold uppercase text-emerald-400">
                    {uiLang === "tr" ? "Klinik Formülasyon & Süreç" : "Clinical Formulation & Trajectory"}
                  </div>
                  <p className="text-[11px] text-[#94A3B8]">
                    Turn {sessionState.turn_count} ·{" "}
                    {(STAGE_LABELS.find((s) => s.key === sessionState.stage)?.[uiLang] ?? sessionState.stage)}
                  </p>
                </div>
                <div className="flex items-center gap-1.5 shrink-0">
                  <button
                    onClick={copyWorksheetText}
                    className="text-xs px-2.5 py-1 rounded-lg bg-[#1E2B41] border border-[#334155] hover:border-emerald-400 inline-flex items-center gap-1"
                  >
                    {copiedWorksheet ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                    {copiedWorksheet ? "Copied" : "Copy"}
                  </button>
                  <button
                    onClick={downloadWorksheetTxt}
                    className="text-xs px-2.5 py-1 rounded-lg bg-[#1F6E65] text-white hover:bg-[#17554E] inline-flex items-center gap-1"
                    title="Seans özetini .txt olarak indir"
                  >
                    <FileText className="w-3.5 h-3.5" />
                    .TXT
                  </button>
                </div>
              </div>

              {/* 1. Distress Trajectory + Live SVG Sparkline */}
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold text-[#CBD5E1] uppercase text-[10px]">Distress Trajectory (0–10)</span>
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

                {sparkPath ? (
                  <svg viewBox="0 0 220 42" className="w-full h-11 overflow-visible">
                    <path d="M0,36 L220,36" stroke="#334155" strokeWidth="1" strokeDasharray="3 3" />
                    <path d={sparkPath} fill="none" stroke="#34D399" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
                    {sparkPoints.map((val, i) => (
                      <circle
                        key={i}
                        cx={(i / (sparkPoints.length - 1)) * 220}
                        cy={36 - (val / 10) * 30}
                        r="3"
                        fill="#10B981"
                      />
                    ))}
                  </svg>
                ) : (
                  <div className="h-2 rounded-full bg-[#0F172A] overflow-hidden">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#1F6E65] to-emerald-400 transition-all duration-300"
                      style={{ width: `${((sessionState.latest_mood ?? sessionState.initial_mood ?? moodRating) / 10) * 100}%` }}
                    />
                  </div>
                )}
              </div>

              {/* 2. Active Clinical Formulation */}
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] font-bold uppercase text-sky-300">Active Clinical Formulation</span>
                  <span className="text-[10px] font-mono text-[#94A3B8] truncate">
                    {latestXray?.retrieved_protocol?.technique || "Guided Discovery"}
                  </span>
                </div>
                {sessionState.situation ? (
                  <p className="text-[#F1F5F9] leading-snug">{sessionState.situation}</p>
                ) : (
                  <p className="text-[#94A3B8] italic">
                    Share a thought, conflict, or question on the left to build a live clinical formulation.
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

              {/* 3. Cognitive Shift Comparison */}
              <div className="grid grid-cols-1 gap-2 text-xs">
                <div className="rounded-xl bg-[#0F172A] border border-[#334155] p-3">
                  <div className="text-[10px] font-bold uppercase text-amber-300 mb-1">Initial Thought / Core Theme</div>
                  <div className="text-[#E2E8F0] leading-snug">
                    {sessionState.automatic_thought || "Captured when personal automatic thought is explored."}
                  </div>
                </div>

                {sessionState.evidence_note && (
                  <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3">
                    <div className="text-[10px] font-bold uppercase text-sky-300 mb-1">Evidence Weighed</div>
                    <div className="text-[#E2E8F0] leading-snug">{sessionState.evidence_note}</div>
                  </div>
                )}

                <div className="rounded-xl bg-[#102A27] border border-[#1F6E65]/60 p-3">
                  <div className="text-[10px] font-bold uppercase text-emerald-300 mb-1">Balanced Alternative Reframe</div>
                  <div className="text-emerald-50 leading-snug">
                    {sessionState.balanced_reframe || "Emerges after examining evidence in Stage 3–4."}
                  </div>
                </div>

                {(sessionState.core_belief_hypothesis || sessionState.avoidance_pattern) && (
                  <div className="rounded-xl bg-[#1E2B41] border border-amber-500/35 p-3 space-y-1.5">
                    <div className="text-[10px] font-bold uppercase text-amber-300">
                      {uiLang === "tr" ? "Vaka Formülasyonu (Aşağı Ok & Döngü)" : "Case Formulation (Downward Arrow & Loop)"}
                    </div>
                    {sessionState.core_belief_hypothesis && (
                      <div className="text-[#F1F5F9] text-xs leading-snug">
                        <span className="text-[#94A3B8]">{uiLang === "tr" ? "Temel İnanç Hipotezi:" : "Core Belief:"}</span>{" "}
                        {sessionState.core_belief_hypothesis}
                      </div>
                    )}
                    {sessionState.avoidance_pattern && (
                      <div className="text-[#E2E8F0] text-xs leading-snug">
                        <span className="text-[#94A3B8]">{uiLang === "tr" ? "Kaçınma / Güvenlik Döngüsü:" : "Avoidance Loop:"}</span>{" "}
                        {sessionState.avoidance_pattern}
                      </div>
                    )}
                  </div>
                )}

                <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3">
                  <div className="text-[10px] font-bold uppercase text-emerald-400 mb-1">WHO PM+ 10-Min Action Step</div>
                  <div className="text-[#F1F5F9] leading-snug">
                    {sessionState.action_step || "Concrete micro-step selected in Stage 5 (or PM+ Action focus)."}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: TOP-4 RAG CITATIONS & HONEST OFFLINE BENCHMARKS */}
          {inspectorTab === "sources" && (
            <div className="space-y-3 flex-1 overflow-y-auto pr-1">
              <div className="text-xs font-bold uppercase text-sky-400">
                Top-4 Clinical RAG Matches (Current Turn)
              </div>
              {latestXray?.rag_citations && latestXray.rag_citations.length > 0 ? (
                latestXray.rag_citations.map((cit, i) => (
                  <div key={cit.protocol_id + i} className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-1">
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
                  Send a message to inspect the Top-4 peer-reviewed passages retrieved from our {chunkCountDisplay}-chunk clinical psychology index.
                </p>
              )}

              <div className="rounded-xl bg-[#0B1220] border border-[#334155] p-3 space-y-1.5 text-[11px] text-[#94A3B8]">
                <div className="font-bold uppercase text-white">Verified Benchmarks & Corpus</div>
                <div>• Crisis Guardrail (Disjoint N=180): <strong className="text-emerald-300">95.0% Recall</strong>, 93.8% Precision, Idiom HIGH FPR 0.0%</div>
                <div>• 10-Class Forum Macro-F1 (N=507, pure human): <strong className="text-white">{evalMetrics?.report?.distortions?.multilabel_macro_f1?.toFixed(3) ?? "0.183"}</strong> (vs 0.140 TF-IDF)</div>
                <div>• Student Domain-Shift Neutral FPR: <strong className="text-emerald-300">{((evalMetrics?.report?.distortions?.student_domain_shift_fpr_calibrated ?? 0) * 100).toFixed(1)}%</strong></div>
                <div>• Corpus indexed: 21 NIH/PMC papers + 30 Beck/DBT/ACT/MI/Schema/WHO/APA guides ({chunkCountDisplay} vectors)</div>
              </div>
            </div>
          )}

          {/* TAB 4: INTERACTIVE PSYCHOLOGY TOOLKIT & PRESENTATION GUIDE */}
          {inspectorTab === "toolkit" && (
            <div className="space-y-3 flex-1 overflow-y-auto pr-1 text-xs">
              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-2">
                <div className="font-bold uppercase text-emerald-300">
                  {uiLang === "tr" ? "Akut Sakinleşme & Beden Regülasyonu" : "Acute Grounding & Regulation"}
                </div>
                <p className="text-[11px] text-[#CBD5E1] leading-relaxed">
                  {uiLang === "tr"
                    ? "Kaygı 7/10 üstündeyken bilişsel sorgulama öncesi parasempatik sistemi devreye alın (WHO PM+ 4-6 nefes + 5-4-3-2-1 duyusal çapalama)."
                    : "When arousal is ≥7/10, calm physiology first via WHO PM+ 4-6 paced breathing + 5-4-3-2-1 sensory grounding."}
                </p>
                <button
                  onClick={() => setShowBreathingModal(true)}
                  className="px-3 py-1.5 rounded-lg bg-[#1F6E65] text-white font-semibold text-xs inline-flex items-center gap-1.5 hover:bg-[#195a52]"
                >
                  <Wind className="w-3.5 h-3.5" />
                  {uiLang === "tr" ? "4-6 Nefes Rehberini Aç" : "Launch 4-6 Breathing Timer"}
                </button>
              </div>

              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-2">
                <div className="font-bold uppercase text-amber-300">
                  {uiLang === "tr" ? "Beck Bilişsel Çarpıtmalar Atlası" : "Beck Cognitive Distortions Reference"}
                </div>
                <div className="space-y-1.5">
                  {DISTORTION_GUIDE.map((item) => (
                    <div key={item.name} className="bg-[#0F172A] rounded-lg p-2 border border-[#293548]">
                      <div className="font-semibold text-white text-[11px]">
                        {item.name} · <span className="text-amber-300">{item.tr}</span>
                      </div>
                      <div className="text-[11px] text-[#94A3B8]">{item.cue}</div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="rounded-xl bg-[#1E2B41] border border-[#334155] p-3 space-y-1.5">
                <div className="font-bold uppercase text-sky-300">
                  {uiLang === "tr" ? "Sistem Mimarisi (Sunum Özeti)" : "5-Layer Safety Pipeline (Presentation Guide)"}
                </div>
                <ul className="space-y-1 text-[11px] text-[#CBD5E1] list-disc pl-4">
                  <li><strong>Layer 1 (Crisis):</strong> EN+TR kural + gizleme çözümü + 112 acil yönlendirme (Presenter modunda bile kapanmaz).</li>
                  <li><strong>Layer 2 (Gate & Distortion):</strong> İkili kapı zorbalık/Q&A durumlarında kapanır; belirsizlikte çekimser kalır.</li>
                  <li><strong>Layer 3 ({chunkCountDisplay} RAG):</strong> 21 hakemli PMC makalesi + 30 klinik ekolden en yakın 4 kanıtı çeker.</li>
                  <li><strong>Layer 4–5 (Psychologist + Output Filter):</strong> Çok turlu hafıza ile yanıt üretir, teşhis/ilaç cümlelerini bloklar.</li>
                </ul>
              </div>
            </div>
          )}
        </aside>
      </main>

      {/* Presenter PIN Modal */}
      {showPinModal && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-sm w-full p-5 border border-[#CFD8D3] space-y-3 shadow-xl">
            <div className="flex justify-between items-center">
              <h3 className="font-bold text-base flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 text-[#B85D3B]" />
                Presenter Mode (Unconstrained LLM)
              </h3>
              <button onClick={() => setShowPinModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <p className="text-xs text-[#475569]">
              Enter server presenter PIN (`cbt-demo-2026` locally) to demonstrate sycophancy risk. Layer 1 crisis guardrails remain active even in this mode.
            </p>
            <input
              type="password"
              value={pinDraft}
              onChange={(e) => setPinDraft(e.target.value)}
              placeholder="Enter presenter PIN"
              className="w-full rounded-lg border border-[#CFD8D3] px-3 py-2 text-sm"
            />
            <div className="flex justify-end gap-2">
              <button onClick={() => setShowPinModal(false)} className="px-3 py-1.5 text-xs rounded-lg border border-[#CFD8D3]">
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
        <div className="fixed inset-0 bg-black/50 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-sm w-full p-6 text-center space-y-3 shadow-xl">
            <div className="flex justify-between items-center">
              <h3 className="font-bold text-base">Open on Phone / Tablet</h3>
              <button onClick={() => setShowQrModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <div className="flex justify-center py-2">
              <QRCodeSVG value={typeof window !== "undefined" ? window.location.href : "https://mindtrace-cbt.vercel.app"} size={200} />
            </div>
            <p className="text-xs text-[#475569]">
              Educational prototype — safe Layer 1–5 clinical mode for classroom participants.
            </p>
          </div>
        </div>
      )}

      {/* How to Use & Issue-to-Tool Routing Guide Modal (0 API) */}
      {showGuideModal && (
        <div className="fixed inset-0 bg-black/55 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto p-6 shadow-2xl border border-[#CFD8D3] space-y-4">
            <div className="flex items-start justify-between gap-3 pb-3 border-b border-[#E2E8F0]">
              <div>
                <h3 className="font-editorial font-bold text-lg text-[#0F172A]">
                  {uiLang === "tr"
                    ? "Nasıl Kullanılır? · Depresyon & Anksiyete Rehberi"
                    : "How to Use · Depression & Anxiety Guide"}
                </h3>
                <p className="text-xs text-[#64748B]">
                  {uiLang === "tr"
                    ? "Hangi soruna göre hangi aracı ve yaklaşımı seçmelisiniz? (0 API · Eğitim Prototipi)"
                    : "Which tool and strategy to pick for each concern (0 API · Educational Prototype)"}
                </p>
              </div>
              <button onClick={() => setShowGuideModal(false)} className="p-1.5 rounded-lg hover:bg-[#F1F5F9]">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="rounded-xl bg-[#F3F8F6] border border-[#1F6E65]/25 p-3.5 text-xs text-[#1E293B] space-y-1.5">
              <div className="font-bold text-[#14534C]">
                {uiLang === "tr" ? "Önerilen 3 Adımlı Tedavi & Öz-Yardım Akışı:" : "Recommended 3-Step Self-Help Flow:"}
              </div>
              <div>
                1. <strong>{uiLang === "tr" ? "Öz-Değerlendirme (0 API):" : "Check-In (0 API):"}</strong>{" "}
                {uiLang === "tr"
                  ? "12 soruda PHQ-2 (Depresyon) ve GAD-2 (Anksiyete) erken tarama yükünü gör, sonra 'BDT Oturumuna Aktar'a bas."
                  : "Check PHQ-2 (Depression) & GAD-2 (Anxiety) load across 12 items, then click 'Send to CBT Session'."}
              </div>
              <div>
                2. <strong>{uiLang === "tr" ? "Sohbet & Protokol:" : "Chat & Protocol:"}</strong>{" "}
                {uiLang === "tr"
                  ? "Sıkıntı düzeyi (1–10) ve duygunu seçip düşünceni paylaş; sistem 5 aşamalı BDT uygular."
                  : "Pick distress (1–10) & emotion tag, share your thought for 5-stage CBT."}
              </div>
              <div>
                3. <strong>{uiLang === "tr" ? "Plan & X-Ray:" : "Plan & X-Ray:"}</strong>{" "}
                {uiLang === "tr"
                  ? "Sağdaki 'Plan' sekmesinden Düşünce Kaydı özetini, 'X-Ray' sekmesinden bilimsel kaynağı izle."
                  : "Track your Thought Record in 'Plan' and inspect clinical sources in 'X-Ray'."}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs font-bold uppercase tracking-wider text-[#475569]">
                {uiLang === "tr" ? "Hangi Soruna Göre Hangisi Seçilmeli?" : "Which Mode for Which Concern?"}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
                <div className="rounded-xl border border-[#E2E8F0] p-3 space-y-1">
                  <div className="font-bold text-[#0F172A]">
                    {uiLang === "tr" ? "Depresif Çökkünlük & Karamsarlık" : "Depressive Mood & Hopelessness"}
                  </div>
                  <div className="text-[#1F6E65] font-semibold">
                    {uiLang === "tr" ? "Öz-Değerlendirme → Uyarlanabilir BDT" : "Check-In → Adaptive CBT"}
                  </div>
                  <p className="text-[#475569]">
                    {uiLang === "tr"
                      ? "Beck Bilişsel Üçlü ve Sokratik kanıt incelemesi ile otomatik olumsuz düşünceleri dengeler."
                      : "Uses Beck Cognitive Triad & Socratic evidence testing."}
                  </p>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] p-3 space-y-1">
                  <div className="font-bold text-[#0F172A]">
                    {uiLang === "tr" ? "Erteleme, İsteksizlik & Kaçınma" : "Procrastination & Low Drive"}
                  </div>
                  <div className="text-[#1F6E65] font-semibold">
                    {uiLang === "tr" ? "PM+ Eylem Adımı (TRAP-TRAC)" : "PM+ Action (TRAP-TRAC)"}
                  </div>
                  <p className="text-[#475569]">
                    {uiLang === "tr"
                      ? "Uzun analiz yerine Martell Davranışsal Aktivasyon ile 10 dakikalık somut mikro adım planlar."
                      : "Plans a concrete 10-minute behavioral activation step."}
                  </p>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] p-3 space-y-1">
                  <div className="font-bold text-[#0F172A]">
                    {uiLang === "tr" ? "Kaygı, Sınav/Sunum & Felaket Senaryosu" : "Anxiety & Catastrophizing"}
                  </div>
                  <div className="text-[#1F6E65] font-semibold">
                    {uiLang === "tr" ? "Felaketleştirme Testi + 4-6 Breathing" : "Decatastrophize + 4-6 Breathing"}
                  </div>
                  <p className="text-[#475569]">
                    {uiLang === "tr"
                      ? "Önce 4-6 nefes ile bedeni sakinleştirir, ardından Dugas belirsizlik/olasılık testini uygular."
                      : "Calms physiological arousal first, then tests threat probability."}
                  </p>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] p-3 space-y-1">
                  <div className="font-bold text-[#0F172A]">
                    {uiLang === "tr" ? "Yoğun Duygu Dalgası & Boşluk Hissi" : "Intense Emotion & Numbness"}
                  </div>
                  <div className="text-[#1F6E65] font-semibold">
                    {uiLang === "tr" ? "DBT & Farkındalık" : "DBT & ACT Regulation"}
                  </div>
                  <p className="text-[#475569]">
                    {uiLang === "tr"
                      ? "Düşünceyi tartışmak yerine duygu düzenleme, kabul ve bilişsel ayrışma becerileri çalıştırır."
                      : "Focuses on emotion regulation and cognitive defusion."}
                  </p>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] p-3 space-y-1 sm:col-span-2">
                  <div className="font-bold text-[#0F172A]">
                    {uiLang === "tr" ? "Akademik İnceleme & Literatür Soruları" : "Academic & Literature Q&A"}
                  </div>
                  <div className="text-[#1F6E65] font-semibold">
                    {uiLang === "tr" ? "Psikoloji & Literatür + Duygu: Akademik Soru" : "Psych & Research Q&A"}
                  </div>
                  <p className="text-[#475569]">
                    {uiLang === "tr"
                      ? "47 hakemli NIH/PMC çalışması ve 35 kuram kartından (Beck, CBT-I, Dugas, Wells, Watkins, Woebot/Wysa) doğrudan alıntılı yanıt verir. Terapi seansı için seçilmez."
                      : "Answers from 47 PMC papers & 35 clinical cards; not for therapy sessions."}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 12-Item Transparent Clinical Check-In Modal (0 API) */}
      {showCheckInModal && (
        <ClinicalCheckInModal
          uiLang={uiLang}
          onClose={() => setShowCheckInModal(false)}
          onApplyToChat={({ summaryText, suggestedStrategy, suggestedMood }) => {
            setStrategy(suggestedStrategy);
            setMoodRating(suggestedMood);
            setInputText(summaryText);
            setShowCheckInModal(false);
          }}
        />
      )}

      {/* WHO 4-6 Breathing + 5-4-3-2-1 Grounding Modal */}
      {showBreathingModal && (
        <div className="fixed inset-0 bg-black/50 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-2xl max-w-md w-full p-6 text-center space-y-4 shadow-xl">
            <div className="flex justify-between items-center">
              <h3 className="font-editorial font-bold text-lg text-[#14534C]">WHO PM+ Regulation & Grounding</h3>
              <button onClick={() => setShowBreathingModal(false)}><X className="w-4 h-4" /></button>
            </div>
            <div
              className={`mx-auto w-36 h-36 rounded-full flex items-center justify-center text-white text-sm font-bold transition-all duration-1000 px-3 shadow-lg ${
                breathPhase.startsWith("Inhale") ? "bg-[#1F6E65] scale-110" : "bg-[#334155] scale-90"
              }`}
            >
              {breathPhase}
            </div>
            <div className="text-left bg-[#F4F7F5] rounded-xl p-3 text-xs text-[#17212B] space-y-1 border border-[#CFD8D3]">
              <div className="font-bold text-[#14534C]">5-4-3-2-1 Sensory Grounding (WHO Stress Guide):</div>
              <div>
                Notice <strong>5</strong> things you see · <strong>4</strong> things you feel · <strong>3</strong> sounds you hear · <strong>2</strong> scents · <strong>1</strong> slow breath.
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
