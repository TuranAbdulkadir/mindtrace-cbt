"use client";

import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ClipboardCheck,
  Copy,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";

export type CheckInStrategy =
  | "adaptive_cbt"
  | "decatastrophize"
  | "behavioral_activation"
  | "emotion_regulation"
  | "early_screening"
  | "literature_qa";

interface DomainDef {
  id: "mood" | "anxiety" | "sleep" | "rumination" | "avoidance" | "safety";
  labelTr: string;
  labelEn: string;
  protocolTr: string;
  protocolEn: string;
  strategy: CheckInStrategy;
}

interface QuestionDef {
  id: string;
  domain: DomainDef["id"];
  textTr: string;
  textEn: string;
}

const DOMAINS: DomainDef[] = [
  {
    id: "mood",
    labelTr: "Duygudurum & İlgi Kaybı",
    labelEn: "Mood & Loss of Interest",
    protocolTr: "Beck Bilişsel Üçlü & WHO PM+ Küçük Adım Planı",
    protocolEn: "Beck Cognitive Triad & WHO PM+ Action Plan",
    strategy: "adaptive_cbt",
  },
  {
    id: "anxiety",
    labelTr: "Kaygı & Kontrol Edilemeyen Endişe",
    labelEn: "Anxiety & Uncontrollable Worry",
    protocolTr: "Dugas Belirsizliğe Tahammülsüzlük Deneyi & 4-6 Nefes",
    protocolEn: "Dugas Intolerance of Uncertainty & 4-6 Breathing",
    strategy: "decatastrophize",
  },
  {
    id: "sleep",
    labelTr: "Uyku Kalitesi & Gece Uyanıklığı",
    labelEn: "Sleep Quality & Conditioned Arousal",
    protocolTr: "CBT-I: Spielman 3P & Bootzin 20-Dk Uyaran Kontrolü",
    protocolEn: "CBT-I: Spielman 3P & Bootzin 20-Min Stimulus Control",
    strategy: "adaptive_cbt",
  },
  {
    id: "rumination",
    labelTr: "Ruminasyon & Aşırı Öz-Eleştiri",
    labelEn: "Rumination & Self-Criticism",
    protocolTr: "Watkins RF-CBT (Soyut 'Neden' -> Somut 'Nasıl') & Sokratik Çerçeve",
    protocolEn: "Watkins RF-CBT (Abstract 'Why' -> Concrete 'How') & Socratic Reframe",
    strategy: "adaptive_cbt",
  },
  {
    id: "avoidance",
    labelTr: "Kaçınma & Aktivasyon Kaybı",
    labelEn: "Avoidance & Behavioral Withdrawal",
    protocolTr: "Martell TRAP-TRAC Davranışsal Aktivasyon (10 Dk Mikro Adım)",
    protocolEn: "Martell TRAP-TRAC Behavioral Activation (10-Min Micro-Step)",
    strategy: "behavioral_activation",
  },
  {
    id: "safety",
    labelTr: "Bunalmışlık & Güvenlik Taraması",
    labelEn: "Overwhelm & Safety Screening",
    protocolTr: "Stanley & Brown Güvenlik Planı & 4-6 Duygu Düzenleme",
    protocolEn: "Stanley & Brown Safety Plan & 4-6 Regulation",
    strategy: "emotion_regulation",
  },
];

const QUESTIONS: QuestionDef[] = [
  {
    id: "q1_interest",
    domain: "mood",
    textTr: "Son 2 haftada, yaptığınız işlere veya aktivitelere karşı ilgi ya da zevk duymakta ne sıklıkla azalma yaşadınız?",
    textEn: "Over the last 2 weeks, how often have you had little interest or pleasure in doing things?",
  },
  {
    id: "q2_down",
    domain: "mood",
    textTr: "Son 2 haftada kendinizi ne sıklıkla üzgün, çökkün veya umutsuz hissettiniz?",
    textEn: "Over the last 2 weeks, how often have you felt down, depressed, or hopeless?",
  },
  {
    id: "q3_nervous",
    domain: "anxiety",
    textTr: "Son 2 haftada ne sıklıkla sinirli, kaygılı veya diken üstünde hissettiniz?",
    textEn: "Over the last 2 weeks, how often have you felt nervous, anxious, or on edge?",
  },
  {
    id: "q4_worry",
    domain: "anxiety",
    textTr: "Son 2 haftada endişelenmeyi durdurmakta veya kontrol etmekte ne sıklıkla zorlandınız?",
    textEn: "Over the last 2 weeks, how often have you been unable to stop or control worrying?",
  },
  {
    id: "q5_sleep_onset",
    domain: "sleep",
    textTr: "Son 2 haftada uykuya dalmakta, uykuyu sürdürmekte veya sabah dinlenmiş uyanmakta ne sıklıkla zorlandınız?",
    textEn: "Over the last 2 weeks, how often have you had trouble falling asleep, staying asleep, or waking unrested?",
  },
  {
    id: "q6_sleep_day",
    domain: "sleep",
    textTr: "Yetersiz uyku nedeniyle gün içinde yorgunluk, odaklanma güçlüğü veya uyuklama ne sıklıkla yaşadınız?",
    textEn: "How often has poor sleep caused daytime fatigue or trouble concentrating?",
  },
  {
    id: "q7_rumination",
    domain: "rumination",
    textTr: "Olumsuz bir olayı veya 'Neden böyle oldu?' sorusunu zihninizde tekrar tekrar döndürme ne sıklıkla oldu?",
    textEn: "How often did you replay a negative event or 'Why did this happen?' thoughts repeatedly in your mind?",
  },
  {
    id: "q8_perfection",
    domain: "rumination",
    textTr: "Küçük bir aksilikte bile kendinize karşı aşırı sert, 'ya hep ya hiç' biçiminde yargılayıcı olma ne sıklıkla yaşandı?",
    textEn: "How often were you overly harsh or all-or-nothing self-critical over minor setbacks?",
  },
  {
    id: "q9_avoidance",
    domain: "avoidance",
    textTr: "Kaygı veya isteksizlik yüzünden önemli işleri, dersleri veya sosyal ortamları erteleme/kaçınma ne sıklıkla oldu?",
    textEn: "How often did you procrastinate or avoid important tasks, classes, or social situations due to anxiety or low drive?",
  },
  {
    id: "q10_withdrawal",
    domain: "avoidance",
    textTr: "Günlük rutinden, fiziksel hareketten veya normalde iyi gelen küçük aktivitelerden geri çekilme ne sıklıkla oldu?",
    textEn: "How often did you withdraw from daily routines, movement, or small rewarding activities?",
  },
  {
    id: "q11_overwhelm",
    domain: "safety",
    textTr: "Son 2 haftada günlük stresle baş etmekte tamamen bunalmış veya çaresiz hissetme ne sıklıkla yaşandı?",
    textEn: "How often did you feel completely overwhelmed or unable to cope with daily stress?",
  },
  {
    id: "q12_safety",
    domain: "safety",
    textTr: "Kendinize zarar verme veya 'olmasam daha iyi' gibi düşünceler aklınızdan ne sıklıkla geçti?",
    textEn: "How often have you had thoughts that you would be better off dead or of hurting yourself?",
  },
];

const SCALE_OPTIONS = [
  { value: 0, tr: "Hiçbir zaman", en: "Not at all" },
  { value: 1, tr: "Birkaç gün", en: "Several days" },
  { value: 2, tr: "Günlerin yarısından fazlası", en: "More than half the days" },
  { value: 3, tr: "Neredeyse her gün", en: "Nearly every day" },
];

interface Props {
  uiLang: "tr" | "en";
  onClose: () => void;
  onApplyToChat: (payload: { summaryText: string; suggestedStrategy: CheckInStrategy; suggestedMood: number }) => void;
}

export default function ClinicalCheckInModal({ uiLang, onClose, onApplyToChat }: Props) {
  const [step, setStep] = useState(0); // 0..11 = questions, 12 = results
  const [answers, setAnswers] = useState<Record<string, number>>({});
  const [copied, setCopied] = useState(false);

  const isTr = uiLang === "tr";
  const currentQ = QUESTIONS[step];
  const isDone = step >= QUESTIONS.length;

  const selectAnswer = (val: number) => {
    const updated = { ...answers, [currentQ.id]: val };
    setAnswers(updated);
    setStep((s) => s + 1);
  };

  const resetAll = () => {
    setAnswers({});
    setStep(0);
    setCopied(false);
  };

  // Compute deterministic scores strictly from given answers
  const domainResults = DOMAINS.map((dom) => {
    const qs = QUESTIONS.filter((q) => q.domain === dom.id);
    const items = qs.map((q) => {
      const val = answers[q.id] ?? 0;
      const opt = SCALE_OPTIONS.find((o) => o.value === val) || SCALE_OPTIONS[0];
      return { q, val, label: isTr ? opt.tr : opt.en };
    });
    const score = items.reduce((acc, it) => acc + it.val, 0);
    const band: "low" | "mild" | "elevated" = score >= 4 ? "elevated" : score >= 2 ? "mild" : "low";
    return { dom, score, max: qs.length * 3, band, items };
  });

  const totalScore = domainResults.reduce((acc, d) => acc + d.score, 0);
  const maxTotal = QUESTIONS.length * 3; // 36
  const safetyItemScore = answers["q12_safety"] ?? 0;
  const phq2Score = (answers["q1_interest"] ?? 0) + (answers["q2_down"] ?? 0);
  const gad2Score = (answers["q3_nervous"] ?? 0) + (answers["q4_worry"] ?? 0);
  const phq2Positive = phq2Score >= 3;
  const gad2Positive = gad2Score >= 3;

  const sortedActive = [...domainResults].sort((a, b) => b.score - a.score);
  const topDomain = sortedActive[0];
  const suggestedMood = Math.min(10, Math.max(2, Math.round((totalScore / maxTotal) * 8) + 2));

  const buildPlainSummary = () => {
    const lines = [
      isTr
        ? `MindTrace 12 Maddelik Şeffaf Check-In Özeti (Toplam: ${totalScore}/${maxTotal}, 0 API)`
        : `MindTrace 12-Item Transparent Check-In Summary (Total: ${totalScore}/${maxTotal}, 0 API)`,
      "",
    ];
    for (const r of sortedActive) {
      if (r.score > 0) {
        const bandTxt =
          r.band === "elevated"
            ? isTr ? "Belirgin" : "Elevated"
            : r.band === "mild"
            ? isTr ? "Hafif-Orta" : "Mild-Moderate"
            : isTr ? "Düşük" : "Low";
        lines.push(`- ${isTr ? r.dom.labelTr : r.dom.labelEn}: ${r.score}/${r.max} (${bandTxt})`);
        for (const it of r.items) {
          if (it.val > 0) {
            lines.push(`   • "${isTr ? it.q.textTr : it.q.textEn}" -> ${it.label} (${it.val}/3)`);
          }
        }
      }
    }
    if (safetyItemScore >= 1) {
      lines.push("");
      lines.push(
        isTr
          ? "! Güvenlik Notu: Q12 maddesinde ≥1 yanıtı verildi. Lütfen 112 Acil veya Kampüs Psikolojik Danışma Birimi ile iletişime geçin."
          : "! Safety Note: Q12 >= 1 endorsed. Please reach out to 112 / emergency or campus counseling services."
      );
    }
    return lines.join("\n");
  };

  const handleCopy = () => {
    navigator.clipboard?.writeText(buildPlainSummary());
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleTransferToChat = () => {
    const activeLines = sortedActive
      .filter((r) => r.score >= 2)
      .slice(0, 3)
      .map((r) => `${isTr ? r.dom.labelTr : r.dom.labelEn} (${r.score}/${r.max})`)
      .join(", ");

    const screenTags: string[] = [];
    if (phq2Positive) screenTags.push(`PHQ-2=${phq2Score}/6`);
    if (gad2Positive) screenTags.push(`GAD-2=${gad2Score}/6`);
    const screenNote = screenTags.length ? ` [${screenTags.join(", ")}]` : "";

    const prompt = isTr
      ? `12 maddelik öz-değerlendirme sonuçlarım${screenNote} (Toplam ${totalScore}/${maxTotal}): ${
          activeLines || "genel yük düşük"
        }. En yüksek alanım "${topDomain.dom.labelTr}" için ${topDomain.dom.protocolTr} çerçevesinde nereden başlamalıyız?`
      : `My 12-item check-in results${screenNote} (Total ${totalScore}/${maxTotal}): ${
          activeLines || "low overall load"
        }. How should we start on "${topDomain.dom.labelEn}" using ${topDomain.dom.protocolEn}?`;

    const autoStrategy: CheckInStrategy =
      gad2Positive && !phq2Positive ? "decatastrophize" : topDomain.dom.strategy;

    onApplyToChat({
      summaryText: prompt,
      suggestedStrategy: autoStrategy,
      suggestedMood,
    });
  };

  return (
    <div className="fixed inset-0 bg-black/55 backdrop-blur-xs flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl max-w-2xl w-full max-h-[90vh] overflow-y-auto p-6 shadow-2xl border border-[#CFD8D3]">
        <div className="flex items-start justify-between gap-3 pb-3 border-b border-[#E2E8F0]">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-xl bg-[#E3F0ED] text-[#14534C] flex items-center justify-center">
              <ClipboardCheck className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-editorial font-bold text-lg text-[#0F172A]">
                {isTr ? "12 Maddelik Şeffaf Klinik Check-In" : "12-Item Transparent Clinical Check-In"}
              </h3>
              <p className="text-[11px] text-[#64748B]">
                {isTr
                  ? "0 API maliyeti · Sadece verdiğiniz yanıtlara dayalı deterministik özet (Tanı koymaz)"
                  : "0 API cost · Deterministic summary strictly from your answers (Not a diagnosis)"}
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg text-[#64748B] hover:bg-[#F1F5F9]"
            aria-label="Close"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {!isDone ? (
          <div className="pt-5 space-y-5">
            <div>
              <div className="flex items-center justify-between text-xs font-semibold text-[#475569] mb-1.5">
                <span>
                  {isTr ? `Soru ${step + 1} / ${QUESTIONS.length}` : `Question ${step + 1} / ${QUESTIONS.length}`}
                </span>
                <span className="text-[#1F6E65]">
                  {isTr
                    ? DOMAINS.find((d) => d.id === currentQ.domain)?.labelTr
                    : DOMAINS.find((d) => d.id === currentQ.domain)?.labelEn}
                </span>
              </div>
              <div className="w-full h-2 bg-[#E2E8F0] rounded-full overflow-hidden">
                <div
                  className="h-full bg-[#1F6E65] transition-all duration-300"
                  style={{ width: `${((step + 1) / QUESTIONS.length) * 100}%` }}
                />
              </div>
            </div>

            <div className="bg-[#F8FAFC] border border-[#E2E8F0] rounded-xl p-4">
              <p className="text-sm sm:text-base font-medium text-[#0F172A] leading-relaxed">
                {isTr ? currentQ.textTr : currentQ.textEn}
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {SCALE_OPTIONS.map((opt) => {
                const selected = answers[currentQ.id] === opt.value;
                return (
                  <button
                    key={opt.value}
                    onClick={() => selectAnswer(opt.value)}
                    className={`text-left px-4 py-3 rounded-xl border text-sm font-medium transition flex items-center justify-between ${
                      selected
                        ? "border-[#1F6E65] bg-[#E3F0ED] text-[#14534C]"
                        : "border-[#CBD5E1] bg-white hover:border-[#1F6E65] hover:bg-[#F4F8F7] text-[#1E293B]"
                    }`}
                  >
                    <span>{isTr ? opt.tr : opt.en}</span>
                    <span className="text-xs font-bold px-2 py-0.5 rounded-full bg-[#F1F5F9] text-[#475569]">
                      {opt.value}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="flex items-center justify-between pt-2">
              <button
                onClick={() => setStep((s) => Math.max(0, s - 1))}
                disabled={step === 0}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold border border-[#CBD5E1] text-[#334155] disabled:opacity-40 hover:bg-[#F8FAFC]"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                {isTr ? "Önceki" : "Back"}
              </button>
              <span className="text-[11px] text-[#64748B]">
                {isTr ? "Seçeneklerden birine tıklayın" : "Click an option to continue"}
              </span>
            </div>
          </div>
        ) : (
          <div className="pt-5 space-y-4">
            {safetyItemScore >= 1 && (
              <div className="rounded-xl border-2 border-red-400 bg-red-50 p-4 space-y-1.5">
                <div className="flex items-center gap-2 text-red-800 font-bold text-sm">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  {isTr ? "Öncelikli Güvenlik & Destek Bildirimi" : "Priority Safety & Support Notice"}
                </div>
                <p className="text-xs text-red-900 leading-relaxed">
                  {isTr
                    ? "12. maddede kendine zarar verme / 'olmasam daha iyi' düşüncesi bildirdiniz. Bu araç acil müdahale sunamaz; lütfen hemen 112 Acil Çağrı Merkezi'ni arayın veya güvendiğiniz bir yakınınızla / Kampüs Psikolojik Danışma Birimi ile iletişime geçin."
                    : "You endorsed thoughts of self-harm on item 12. This tool cannot provide crisis care; please call 112 / emergency services or contact a trusted person or campus counseling immediately."}
                </p>
              </div>
            )}

            <div className="rounded-xl bg-[#F4F7F5] border border-[#CFD8D3] p-3.5 flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs font-semibold text-[#475569]">
                  {isTr ? "Toplam Öz-Bildirim Yükü" : "Total Self-Reported Load"}
                </div>
                <div className="text-xl font-bold text-[#0F172A]">
                  {totalScore} <span className="text-xs font-normal text-[#64748B]">/ {maxTotal}</span>
                </div>
              </div>
              <div className="text-[11px] text-[#475569] max-w-sm">
                <AlertTriangle className="w-3.5 h-3.5 inline mr-1 text-amber-600" />
                {isTr
                  ? "Şeffaflık Notu: Bu skor tıbbi tanı değildir; yalnızca son 2 haftaya dair 12 yanıtınızın matematiksel toplamıdır."
                  : "Transparency Note: Not a medical diagnosis; strictly the mathematical sum of your 12 responses."}
              </div>
            </div>

            {/* PHQ-2 & GAD-2 Early Screening Summary */}
            <div className="rounded-xl border border-[#1F6E65]/25 bg-[#F3F8F6] p-3.5 space-y-2.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-[#14534C]">
                  {isTr
                    ? "Depresyon & Anksiyete Erken Tarama Eşikleri (PHQ-2 & GAD-2)"
                    : "Depression & Anxiety Early Screening Cutoffs (PHQ-2 & GAD-2)"}
                </span>
                <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-white text-[#475569] border border-[#CBD5E1]">
                  {isTr ? "Tanı Değildir · Eşik ≥ 3/6" : "Not a Diagnosis · Cutoff ≥ 3/6"}
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <div
                  className={`rounded-lg p-2.5 border ${
                    phq2Positive ? "bg-amber-50/90 border-amber-300" : "bg-white border-[#E2E8F0]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-[#0F172A]">
                      {isTr ? "Depresyon Taraması (PHQ-2)" : "Depression Screen (PHQ-2)"}
                    </span>
                    <span
                      className={`text-[11px] font-bold px-2 py-0.5 rounded-full ${
                        phq2Positive ? "bg-amber-200 text-amber-950" : "bg-emerald-100 text-emerald-800"
                      }`}
                    >
                      {phq2Score}/6 · {phq2Positive ? (isTr ? "Eşik Aşıldı" : "Cutoff ≥ 3") : isTr ? "Düşük" : "Low"}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#475569] mt-1">
                    {phq2Positive
                      ? isTr
                        ? "Q1–Q2 toplamı ≥ 3: Erken depresif yük sinyali. Önerilen: Uyarlanabilir BDT (Beck) + PM+ Eylem Adımı ve uzman görüşü."
                        : "Q1–Q2 sum ≥ 3: Early depressive load signal. Suggested: Adaptive CBT (Beck) + PM+ Action and clinician evaluation."
                      : isTr
                        ? "Q1–Q2 toplamı < 3: Şu an belirgin depresyon tarama eşiği aşılmadı."
                        : "Q1–Q2 sum < 3: Below the standard PHQ-2 screening cutoff."}
                  </p>
                </div>

                <div
                  className={`rounded-lg p-2.5 border ${
                    gad2Positive ? "bg-amber-50/90 border-amber-300" : "bg-white border-[#E2E8F0]"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold text-[#0F172A]">
                      {isTr ? "Anksiyete Taraması (GAD-2)" : "Anxiety Screen (GAD-2)"}
                    </span>
                    <span
                      className={`text-[11px] font-bold px-2 py-0.5 rounded-full ${
                        gad2Positive ? "bg-amber-200 text-amber-950" : "bg-emerald-100 text-emerald-800"
                      }`}
                    >
                      {gad2Score}/6 · {gad2Positive ? (isTr ? "Eşik Aşıldı" : "Cutoff ≥ 3") : isTr ? "Düşük" : "Low"}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#475569] mt-1">
                    {gad2Positive
                      ? isTr
                        ? "Q3–Q4 toplamı ≥ 3: Erken kaygı yükü sinyali. Önerilen: Felaketleştirme Testi (Dugas) + 4-6 Nefes ve uzman görüşü."
                        : "Q3–Q4 sum ≥ 3: Early anxiety load signal. Suggested: Decatastrophize (Dugas) + 4-6 Breathing and clinician evaluation."
                      : isTr
                        ? "Q3–Q4 toplamı < 3: Şu an belirgin anksiyete tarama eşiği aşılmadı."
                        : "Q3–Q4 sum < 3: Below the standard GAD-2 screening cutoff."}
                  </p>
                </div>
              </div>
              {phq2Positive && gad2Positive && (
                <div className="text-[11px] font-semibold text-[#7C2D12] bg-orange-50 border border-orange-200 rounded-lg px-2.5 py-1.5">
                  {isTr
                    ? "Eşzamanlı Yük Notu: Hem PHQ-2 hem GAD-2 eşiği (≥ 3) aşıldı. BDT oturumuna aktarıp adım adım ilerlemeniz ve bir ruh sağlığı uzmanıyla görüşmeniz önerilir."
                    : "Comorbid Load Note: Both PHQ-2 and GAD-2 cutoffs (≥ 3) met. Transfer to CBT session for stepped support and seek professional evaluation."}
                </div>
              )}
            </div>

            <div className="space-y-2.5">
              <div className="text-xs font-bold uppercase tracking-wider text-[#475569]">
                {isTr ? "6 Boyut Profili & Birebir Yanıt İzi" : "6-Domain Profile & Exact Answer Trace"}
              </div>
              {sortedActive.map(({ dom, score, max, band, items }) => (
                <div key={dom.id} className="rounded-xl border border-[#E2E8F0] p-3 bg-white space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs sm:text-sm font-bold text-[#0F172A]">
                      {isTr ? dom.labelTr : dom.labelEn}
                    </span>
                    <span
                      className={`text-[11px] font-bold px-2 py-0.5 rounded-full ${
                        band === "elevated"
                          ? "bg-red-100 text-red-800"
                          : band === "mild"
                          ? "bg-amber-100 text-amber-800"
                          : "bg-emerald-100 text-emerald-800"
                      }`}
                    >
                      {score}/{max} ·{" "}
                      {band === "elevated"
                        ? isTr ? "Belirgin" : "Elevated"
                        : band === "mild"
                        ? isTr ? "Hafif-Orta" : "Mild-Moderate"
                        : isTr ? "Düşük" : "Low"}
                    </span>
                  </div>
                  <div className="w-full h-1.5 bg-[#F1F5F9] rounded-full overflow-hidden">
                    <div
                      className={`h-full ${
                        band === "elevated" ? "bg-red-500" : band === "mild" ? "bg-amber-500" : "bg-emerald-600"
                      }`}
                      style={{ width: `${(score / max) * 100}%` }}
                    />
                  </div>
                  {score > 0 && (
                    <ul className="text-[11px] text-[#475569] space-y-1 pl-1">
                      {items
                        .filter((it) => it.val > 0)
                        .map((it) => (
                          <li key={it.q.id}>
                            • <span className="text-[#334155]">{isTr ? it.q.textTr : it.q.textEn}</span>{" "}
                            <strong className="text-[#0F172A]">({it.label})</strong>
                          </li>
                        ))}
                    </ul>
                  )}
                  {score >= 2 && (
                    <div className="text-[11px] font-semibold text-[#14534C] bg-[#E3F0ED]/70 rounded-lg px-2.5 py-1.5">
                      {isTr ? "Önerilen Protokol: " : "Suggested Protocol: "}
                      {isTr ? dom.protocolTr : dom.protocolEn}
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[#E2E8F0]">
              <button
                onClick={resetAll}
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border border-[#CBD5E1] text-[#334155] hover:bg-[#F8FAFC]"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                {isTr ? "Testi Tekrarla" : "Retake"}
              </button>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  onClick={handleCopy}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border border-[#CBD5E1] bg-white hover:bg-[#F8FAFC] text-[#1E293B]"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? (isTr ? "Kopyalandı" : "Copied") : isTr ? "Özeti Kopyala" : "Copy Summary"}
                </button>
                <button
                  onClick={handleTransferToChat}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl text-xs font-semibold bg-[#1F6E65] hover:bg-[#17554E] text-white shadow-sm"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {isTr ? "BDT Oturumuna Aktar" : "Send to CBT Session"}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
