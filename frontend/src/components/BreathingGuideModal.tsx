"use client";

import React, { useEffect, useState } from "react";
import { Pause, Play, RotateCcw, Wind, X } from "lucide-react";

type PaceKey = "who_426" | "gentle_35" | "box_4444";

interface PhaseStep {
  key: "inhale" | "hold" | "exhale" | "rest";
  seconds: number;
  labelTr: string;
  labelEn: string;
  hintTr: string;
  hintEn: string;
}

const PACES: Record<
  PaceKey,
  {
    nameTr: string;
    nameEn: string;
    descTr: string;
    descEn: string;
    steps: PhaseStep[];
  }
> = {
  who_426: {
    nameTr: "WHO PM+ Sakin (4-2-6)",
    nameEn: "WHO PM+ Calm (4-2-6)",
    descTr: "Baş dönmesi yapmayan, vagus sinirini yatıştıran altın standart tempo",
    descEn: "Gentle pace that calms arousal without hyperventilation",
    steps: [
      {
        key: "inhale",
        seconds: 4,
        labelTr: "Nefes Al",
        labelEn: "Inhale",
        hintTr: "Burnundan yavaşça ve zorlamadan nefes al",
        hintEn: "Breathe in gently through your nose",
      },
      {
        key: "hold",
        seconds: 2,
        labelTr: "Nazikçe Tut",
        labelEn: "Hold Gently",
        hintTr: "Göğsünü sıkmadan kısa bir an durakla",
        hintEn: "Pause softly without tensing your chest",
      },
      {
        key: "exhale",
        seconds: 6,
        labelTr: "Yavaşça Ver",
        labelEn: "Exhale Slowly",
        hintTr: "Ağzından sıcak bir mumu üfler gibi uzunca ver",
        hintEn: "Breathe out slowly like blowing on warm tea",
      },
    ],
  },
  gentle_35: {
    nameTr: "Hafif Tempo (3-5)",
    nameEn: "Gentle Pace (3-5)",
    descTr: "Nefes darlığı veya baş dönmesi hissedenler için en yumuşak tempo",
    descEn: "Softest rhythm if you feel breathless or lightheaded",
    steps: [
      {
        key: "inhale",
        seconds: 3,
        labelTr: "Nefes Al",
        labelEn: "Inhale",
        hintTr: "Burnundan hafif ve doğal bir nefes al",
        hintEn: "Take a light, natural breath in",
      },
      {
        key: "exhale",
        seconds: 5,
        labelTr: "Yavaşça Ver",
        labelEn: "Exhale",
        hintTr: "Omuzlarını aşağı bırakarak yavaşça nefes ver",
        hintEn: "Drop your shoulders and breathe out slowly",
      },
    ],
  },
  box_4444: {
    nameTr: "Kutu Nefesi (4-4-4-4)",
    nameEn: "Box Breathing (4-4-4-4)",
    descTr: "Panik ve odak dağınıklığında dengeleyici 4 eşit faz",
    descEn: "Balanced 4-phase rhythm for acute panic or focus",
    steps: [
      {
        key: "inhale",
        seconds: 4,
        labelTr: "Nefes Al",
        labelEn: "Inhale",
        hintTr: "Burnundan sakin ve eşit hızda al",
        hintEn: "Breathe in steadily through your nose",
      },
      {
        key: "hold",
        seconds: 4,
        labelTr: "Tut",
        labelEn: "Hold",
        hintTr: "Omuzlarını serbest bırakarak tut",
        hintEn: "Hold comfortably with relaxed shoulders",
      },
      {
        key: "exhale",
        seconds: 4,
        labelTr: "Ver",
        labelEn: "Exhale",
        hintTr: "Ağzından kontrollü ve yumuşakça ver",
        hintEn: "Exhale smoothly and steadily",
      },
      {
        key: "rest",
        seconds: 4,
        labelTr: "Dinlen",
        labelEn: "Rest",
        hintTr: "Yeni nefese geçmeden önce sakince bekle",
        hintEn: "Rest quietly before the next inhale",
      },
    ],
  },
};

const GROUNDING_STEPS = [
  { num: 5, tr: "Gördüğün 5 nesne", en: "5 things you see" },
  { num: 4, tr: "Dokunduğun 4 doku", en: "4 things you feel" },
  { num: 3, tr: "Duyduğun 3 ses", en: "3 sounds you hear" },
  { num: 2, tr: "Aldığın 2 koku", en: "2 scents you notice" },
  { num: 1, tr: "1 sakin nefes", en: "1 calm breath" },
];

interface Props {
  uiLang: "tr" | "en";
  onClose: () => void;
}

export default function BreathingGuideModal({ uiLang, onClose }: Props) {
  const isTr = uiLang === "tr";
  const [pace, setPace] = useState<PaceKey>("who_426");
  const [isRunning, setIsRunning] = useState(false);
  const [stepIdx, setStepIdx] = useState(0);
  const [secondsLeft, setSecondsLeft] = useState<number>(PACES.who_426.steps[0].seconds);
  const [cycle, setCycle] = useState(1);
  const [completed, setCompleted] = useState(false);
  const [groundingDone, setGroundingDone] = useState<number[]>([]);
  const totalCycles = 4;

  const activePace = PACES[pace];
  const currentStep = activePace.steps[stepIdx] ?? activePace.steps[0];

  const resetSession = (newPace: PaceKey = pace) => {
    setIsRunning(false);
    setCompleted(false);
    setCycle(1);
    setStepIdx(0);
    setSecondsLeft(PACES[newPace].steps[0].seconds);
  };

  const handlePaceChange = (nextPace: PaceKey) => {
    setPace(nextPace);
    resetSession(nextPace);
  };

  useEffect(() => {
    if (!isRunning || completed) return;
    const timer = setInterval(() => {
      setSecondsLeft((prev) => {
        if (prev > 1) return prev - 1;

        // Advance to next phase
        const nextIdx = stepIdx + 1;
        if (nextIdx < activePace.steps.length) {
          setStepIdx(nextIdx);
          return activePace.steps[nextIdx].seconds;
        }

        // End of one cycle
        if (cycle >= totalCycles) {
          setIsRunning(false);
          setCompleted(true);
          return 0;
        }

        setCycle((c) => c + 1);
        setStepIdx(0);
        return activePace.steps[0].seconds;
      });
    }, 1000);

    return () => clearInterval(timer);
  }, [isRunning, completed, stepIdx, cycle, activePace]);

  const toggleGround = (num: number) => {
    setGroundingDone((prev) => (prev.includes(num) ? prev.filter((n) => n !== num) : [...prev, num]));
  };

  // Visual circle scale & color matched to current phase
  const circleScale =
    !isRunning && !completed
      ? "scale-95"
      : currentStep.key === "inhale"
      ? "scale-110"
      : currentStep.key === "hold"
      ? "scale-110"
      : "scale-75";

  const circleColor =
    currentStep.key === "inhale"
      ? "bg-[#1F6E65] ring-8 ring-[#1F6E65]/20"
      : currentStep.key === "hold"
      ? "bg-[#0F766E] ring-8 ring-amber-400/30"
      : currentStep.key === "exhale"
      ? "bg-[#334155] ring-8 ring-sky-400/20"
      : "bg-[#475569] ring-4 ring-slate-300/25";

  return (
    <div className="fixed inset-0 bg-black/55 backdrop-blur-xs flex items-center justify-center p-4 z-50">
      <div className="bg-white rounded-2xl max-w-lg w-full max-h-[92vh] overflow-y-auto p-6 space-y-4 shadow-2xl border border-[#CFD8D3]">
        <div className="flex items-start justify-between gap-3 pb-3 border-b border-[#E2E8F0]">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-xl bg-[#E3F0ED] text-[#14534C] flex items-center justify-center">
              <Wind className="w-5 h-5" />
            </div>
            <div>
              <h3 className="font-editorial font-bold text-lg text-[#0F172A]">
                {isTr ? "WHO PM+ Nefes & Duyusal Topraklanma" : "WHO PM+ Paced Breathing & Grounding"}
              </h3>
              <p className="text-[11px] text-[#64748B]">
                {isTr
                  ? "0 API · Baş dönmesini önleyen kontrollü tempo ve canlı geri sayım"
                  : "0 API · Controlled anti-hyperventilation pace with live countdown"}
              </p>
            </div>
          </div>
          <button onClick={onClose} className="p-1.5 rounded-lg text-[#64748B] hover:bg-[#F1F5F9]" aria-label="Close">
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Pace Selector */}
        <div className="grid grid-cols-3 gap-2">
          {(Object.keys(PACES) as PaceKey[]).map((k) => (
            <button
              key={k}
              onClick={() => handlePaceChange(k)}
              className={`px-2.5 py-2 rounded-xl text-[11px] font-semibold border transition text-center ${
                pace === k
                  ? "bg-[#14534C] text-white border-[#14534C]"
                  : "bg-[#F8FAFC] text-[#334155] border-[#CBD5E1] hover:border-[#1F6E65]"
              }`}
            >
              {isTr ? PACES[k].nameTr : PACES[k].nameEn}
            </button>
          ))}
        </div>
        <p className="text-[11px] text-center text-[#475569]">{isTr ? activePace.descTr : activePace.descEn}</p>

        {/* Breathing Circle with Exact Phase Transition */}
        <div className="py-3 flex flex-col items-center space-y-4">
          <div className="relative h-44 w-44 flex items-center justify-center">
            <div
              className={`w-36 h-36 rounded-full flex flex-col items-center justify-center text-white shadow-xl transition-transform ease-in-out ${circleScale} ${circleColor}`}
              style={{ transitionDuration: isRunning ? `${currentStep.seconds}s` : "400ms" }}
            >
              {completed ? (
                <span className="text-sm font-bold px-3 text-center">
                  {isTr ? "Tamamlandı ✓" : "Completed ✓"}
                </span>
              ) : (
                <>
                  <span className="text-xs uppercase tracking-wider opacity-90 font-semibold">
                    {isTr ? currentStep.labelTr : currentStep.labelEn}
                  </span>
                  <span className="text-4xl font-bold font-mono leading-tight">{secondsLeft}</span>
                  <span className="text-[10px] opacity-85">
                    {isTr ? `Tur ${cycle}/${totalCycles}` : `Cycle ${cycle}/${totalCycles}`}
                  </span>
                </>
              )}
            </div>
          </div>

          <div className="text-center min-h-[2.25rem] px-2">
            {completed ? (
              <p className="text-xs font-medium text-[#14534C] bg-[#E3F0ED] rounded-xl px-3 py-2">
                {isTr
                  ? "Harika — 4 döngüyü tamamladın. Normal nefesine dön; baş dönmesi varsa oturup bir yudum su iç."
                  : "Great — 4 cycles completed. Return to natural breathing and sip water if needed."}
              </p>
            ) : (
              <p className="text-xs sm:text-sm font-medium text-[#0F172A]">
                {isRunning
                  ? isTr
                    ? currentStep.hintTr
                    : currentStep.hintEn
                  : isTr
                  ? "Hazır olduğunda 'Başlat'a bas; nefesini asla zorlama."
                  : "Press Start when ready; never force your breath."}
              </p>
            )}
          </div>

          <div className="flex items-center gap-2">
            {!completed && (
              <button
                onClick={() => setIsRunning((r) => !r)}
                className="inline-flex items-center gap-1.5 px-5 py-2 rounded-xl bg-[#1F6E65] hover:bg-[#17554E] text-white text-xs font-semibold shadow-sm"
              >
                {isRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                {isRunning ? (isTr ? "Duraklat" : "Pause") : isTr ? "Başlat" : "Start"}
              </button>
            )}
            <button
              onClick={() => resetSession()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-[#CBD5E1] text-[#334155] hover:bg-[#F8FAFC] text-xs font-semibold"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              {isTr ? "Sıfırla" : "Reset"}
            </button>
          </div>
        </div>

        {/* Safety Note */}
        <div className="rounded-xl bg-amber-50/90 border border-amber-200 px-3 py-2 text-[11px] text-amber-900">
          <strong>{isTr ? "Güvenlik Notu:" : "Safety Note:"}</strong>{" "}
          {isTr
            ? "Çok derin veya hızlı nefes almak baş dönmesine yol açabilir. Rahatsızlık hissedersen dur ve doğal nefesine dön."
            : "Never over-breathe or force lung capacity. Stop and breathe naturally if you feel lightheaded."}
        </div>

        {/* Interactive 5-4-3-2-1 Sensory Grounding */}
        <div className="text-left bg-[#F4F7F5] rounded-xl p-3 text-xs text-[#17212B] space-y-2 border border-[#CFD8D3]">
          <div className="font-bold text-[#14534C]">
            {isTr ? "5-4-3-2-1 Duyusal Topraklanma (Tıklayarak İşaretle):" : "5-4-3-2-1 Sensory Grounding (Tap to Check):"}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {GROUNDING_STEPS.map((g) => {
              const checked = groundingDone.includes(g.num);
              return (
                <button
                  key={g.num}
                  type="button"
                  onClick={() => toggleGround(g.num)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition ${
                    checked
                      ? "bg-[#1F6E65] text-white border-[#1F6E65]"
                      : "bg-white text-[#334155] border-[#CBD5E1] hover:border-[#1F6E65]"
                  }`}
                >
                  {checked ? "✓ " : ""}
                  {isTr ? g.tr : g.en}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
