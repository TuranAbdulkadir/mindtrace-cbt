"""Curated CBT protocol cards and context-aware Socratic/RAG synthesis fallback."""

from __future__ import annotations

import re

from app.crisis_guard import fold_turkish_ascii
from app.early_screening import extract_screening_signals
from app.schemas import (
    ClientSessionState,
    ClinicalStrategy,
    DistortionScore,
    ProtocolCard,
    SessionStage,
)

CBT_PROTOCOLS: dict[str, ProtocolCard] = {
    "General_Socratic": ProtocolCard(
        protocol_id="cbt-socratic-core",
        title="Beck CBT · Core Socratic Questioning",
        technique="Guided Discovery",
        guidance="Acknowledge distress neutrally and invite the user to test the thought with balanced evidence.",
    ),
}

_DISTORTION_TR = {
    "All-or-Nothing": "Ya Hep Ya Hiç (Siyah-Beyaz Düşünme)",
    "Catastrophizing": "Felaketleştirme",
    "Fortune Telling": "Falcılık (Olumsuzu Kesin Varsayma)",
    "Mind Reading": "Zihin Okuma",
    "Overgeneralization": "Aşırı Genelleme",
    "Labeling": "Etiketleme",
    "Mental Filter": "Zihinsel Filtre",
    "Should Statements": "Meli-Malı Kalıpları",
    "Personalization": "Kişiselleştirme",
    "Emotional Reasoning": "Duygusal Çıkarım",
}


def _short_quote(text: str, limit: int = 85) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= limit:
        return clean
    cut = clean[:limit].rsplit(" ", 1)[0]
    return f"{cut}..."


def _extract_focus_phrase(message: str, language: str) -> str:
    snippet = _short_quote(message, 75)
    if language == "tr":
        return f'"{snippet}"'
    return f'"{snippet}"'


def _format_rag_takeaway(doc: ProtocolCard | None, language: str) -> str:
    if doc is None:
        return ""
    snippet = _short_quote(doc.guidance, 190)
    if language == "tr":
        return f"İlgili klinik ilke ({doc.title} — {doc.technique}): {snippet}"
    return f"Relevant clinical grounding ({doc.title} — {doc.technique}): {snippet}"


def fallback_socratic_reply(
    prev_stage: SessionStage,
    next_state: ClientSessionState,
    distortions: list[DistortionScore],
    abstained: bool,
    language: str,
    message: str,
    strategy: ClinicalStrategy = ClinicalStrategy.ADAPTIVE_CBT,
    rag_citations: list[ProtocolCard] | None = None,
    external_mistreatment: bool = False,
) -> str:
    """Produce a tailored, context-sensitive response grounded in retrieved RAG docs even without an external LLM."""
    top_label = distortions[0].label if distortions else None
    top_label_tr = _DISTORTION_TR.get(top_label or "", top_label or "")
    mood_now = next_state.latest_mood if next_state.latest_mood is not None else 5
    docs = rag_citations or []
    top_doc = docs[0] if docs else None
    second_doc = docs[1] if len(docs) > 1 else None
    focus_quote = _extract_focus_phrase(message, language)

    # 1. Objective external mistreatment / peer bullying / verbal abuse -> validate reality + safety boundaries
    if external_mistreatment:
        if language == "tr":
            return (
                f"Paylaştığın durum ({focus_quote}) bir 'zihin okuma' ya da bilişsel çarpıtma değil — "
                "yaşadığın zorbalık, hakaret veya dışlanma gerçek bir dış sorundur ve bunun sorumlusu sen değilsin. "
                "Burada düşünceni değil, güvenliğini ve sınırlarını güçlendirmeliyiz (WHO PM+ Kişilerarası Güvenlik Protokolü): "
                "1) Olayları tarih ve tanıkla kısa not al, 2) Bu kişilerle yalnız kalmayacağın/mesafe koyacağın alanlar oluştur, "
                "3) Güvendiğin bir aile üyesi, arkadaş veya üniversite psikolojik danışma/öğrenci işleri birimine somut durumu ilet. "
                "Şu an yanında durabilecek tek bir güvenilir kişi kim var?"
            )
        return (
            f"What you just described ({focus_quote}) is NOT a cognitive distortion—bullying, verbal abuse, or deliberate exclusion "
            "is an objective stressor, and you are not to blame for how others mistreat you. "
            "Following WHO PM+ Safety & Boundaries rather than questioning your perception: "
            "(1) log dates and incidents briefly, (2) step back from unsafe group spaces where possible, and "
            "(3) share the facts with a trusted friend, family member, advisor, or campus counseling service. "
            "Who is one safe person you can loop in today?"
        )

    # 2. Academic / Professor Literature Q&A Mode (works in EN or TR, synthesizes Top-2 RAG matches + model honesty)
    if strategy == ClinicalStrategy.LITERATURE_QA:
        is_eval_question = bool(
            re.search(
                r"\b(f1|macro|onnx|abstain|cekimser|guardrail|kriz|sycophanc|yagcil|model|algoritma|gizlilik|privacy|stateless)\b",
                fold_turkish_ascii(message),
            )
        )
        if language == "tr":
            parts = []
            if is_eval_question:
                parts.append(
                    "Sistem mimarimiz bilerek şeffaf ve muhafazakâr tasarlanmıştır: Katman 1a (kural + Türkçe ASCII katlama) ile "
                    "Katman 1b (çok dilli MiniLM ONNX) krizi %95.0 duyarlılıkla yakalarken, 10 sınıflı bilişsel çarpıtma ayrımında "
                    "Macro-F1 0.183 düzeyindedir; bu yüzden model emin olmadığında etiket dayatmak yerine çekimser (abstain) kalır."
                )
            if top_doc is not None:
                parts.append(f"En yakın bilimsel kaynak (#1 {top_doc.title} · {top_doc.technique}): {top_doc.guidance}")
            if second_doc is not None:
                parts.append(f"Destekleyici bulgu (#2 {second_doc.title}): {_short_quote(second_doc.guidance, 180)}")
            parts.append("İstersen çalışmalardaki örneklem sınırı, etki büyüklüğü (ör. Fitzpatrick 2017 / Li 2023) veya etik sınırlar üzerine devam edebiliriz.")
            return "\n\n".join(parts)

        parts_en = []
        if is_eval_question:
            parts_en.append(
                "By design, MindTrace separates crisis detection (Layer 1a rules + Layer 1b ONNX, 95.0% recall on disjoint N=180) "
                "from 10-class distortion classification (Macro-F1 = 0.183 on pure human corpus), so the model abstains under low confidence "
                "instead of falsely labeling normal speech as pathology."
            )
        if top_doc is not None:
            parts_en.append(f"Primary retrieved evidence (#1 {top_doc.title} · {top_doc.technique}): {top_doc.guidance}")
        if second_doc is not None:
            parts_en.append(f"Complementary passage (#2 {second_doc.title}): {_short_quote(second_doc.guidance, 180)}")
        parts_en.append("Would you like to examine effect-size limits, dropout rates in RCTs, or test another clinical query?")
        return "\n\n".join(parts_en)

    # 3. Behavioral Activation Strategy (WHO PM+)
    if strategy == ClinicalStrategy.BEHAVIORAL_ACTIVATION:
        if language == "tr":
            return (
                f"{focus_quote} bunaltıcı göründüğünde WHO Problem Management Plus (PM+) Davranışsal Aktivasyon protokolü, "
                "her şeyi tek seferde çözmeye çalışmayı bırakıp kontrol edebileceğin en küçük parçaya inmeyi önerir. "
                "Bugün sadece 10 dakikanı ayırıp tamamlayabileceğin somut, küçük bir başlangıç adımı ne olurdu?"
            )
        return (
            f"When {focus_quote} feels paralyzing, WHO PM+ Behavioral Activation recommends shrinking the problem down "
            "to what is directly under your control right now. Rather than waiting for motivation first, "
            "what is one realistic 10-minute step you could complete today?"
        )

    # 4. Decatastrophizing Strategy (Beck CBT)
    if strategy == ClinicalStrategy.DECATASTROPHIZE:
        if language == "tr":
            return (
                f"Beck'in Felaketleştirmeyi Azaltma tekniğini doğrudan {focus_quote} düşüncesine uygulayalım: "
                "1) Gerçekçi en kötü senaryo ne olurdu ve o durumda bile nasıl baş ederdin? "
                "2) İşler yolunda giderse en iyi senaryo ne? "
                "3) Asıl gerçekleşmesi en muhtemel orta sonuç ne?"
            )
        return (
            f"Let's apply Beck's Decatastrophizing test directly to {focus_quote}: "
            "(1) What is the realistic worst case—and could you survive it? "
            "(2) What is the best case? "
            "(3) Looking at past experience, what is the most likely realistic outcome?"
        )

    # 4b. Early Screening Strategy (Depression & Anxiety Early Detection)
    if strategy == ClinicalStrategy.EARLY_SCREENING:
        sig = extract_screening_signals(message, next_state)
        dist_note = f" | Bilişsel örüntü: {distortions[0].label}" if distortions else ""
        if language == "tr":
            dep_txt = ", ".join(sig.depressive_cues) if sig.depressive_cues else "henüz belirtilmedi"
            anx_txt = ", ".join(sig.anxiety_cues) if sig.anxiety_cues else "henüz belirtilmedi"
            slp_txt = ", ".join(sig.sleep_energy_cues) if sig.sleep_energy_cues else "henüz belirtilmedi"
            dur_txt = ", ".join(sig.duration_mentions) if sig.duration_mentions else "belirtilmedi"
            if next_state.turn_count >= 2 or (sig.duration_mentions and (sig.depressive_cues or sig.anxiety_cues)):
                return (
                    f"**Erken Tarama & Risk Değerlendirmesi (Tanı Değildir)**\n"
                    f"- **Depresif Sinyaller (PHQ-2/Beck):** {dep_txt}\n"
                    f"- **Anksiyete Sinyalleri (GAD-2/Dugas):** {anx_txt}\n"
                    f"- **Uyku & Enerji (CBT-I):** {slp_txt} | **Süre:** {dur_txt}{dist_note}\n\n"
                    f"Paylaştığın verilere göre erken tarama deseni **{sig.screening_tier}** yönünde görünüyor. "
                    "Bu bir tıbbi tanı değildir; belirtiler 2 haftayı aşıyorsa veya günlük işlevselliğini düşürüyorsa bir klinik psikolog/psikiyatri uzmanıyla görüşmen önerilir. "
                    "İstersen şimdi bu sinyallere uygun BDT protokolüne (Beck / Dugas / Martell TRAP-TRAC) geçebiliriz."
                )
            missing_q = (
                "Bu belirtiler yaklaşık kaç haftadır devam ediyor ve uyku düzeninle günlük enerjini nasıl etkiliyor?"
                if not sig.duration_mentions
                else "Bu durum günlük iş/ders performansını ve keyif aldığın aktivitelere ilgini nasıl etkiliyor?"
            )
            return (
                f"Erken Tarama Modu: Şu ana kadar paylaştıklarında "
                f"depresyon sinyali ({dep_txt}) ve anksiyete sinyali ({anx_txt}) izleri görülüyor{dist_note}. "
                f"(Not: Bu bir tıbbi tanı değil, yapılandırılmış erken taramadır.) {missing_q}"
            )
        return (
            f"Early Screening Mode (pattern: {sig.screening_tier}): I am tracking depressive ({', '.join(sig.depressive_cues) or 'none yet'}) "
            f"and anxiety ({', '.join(sig.anxiety_cues) or 'none yet'}) indicators strictly from your words (not a medical diagnosis). "
            "How many weeks has this lasted, and how is it affecting your sleep, energy, or daily functioning?"
        )

    # 5. High-distress physiological regulation first (>= 8/10 on early turn)
    if prev_stage == SessionStage.MOOD_CHECK and mood_now >= 8:
        if language == "tr":
            return (
                f"Sıkıntı düzeyini {mood_now}/10 olarak görüyorum — {focus_quote} üzerinde düşünürken bedenin şu an yüksek alarmda. "
                "Düşünceyi incelemeden önce üstteki '4-6 Breathing' aracıyla 2 tur yavaş nefes alalım (4 sn al, 6 sn ver). "
                "Hazır hissettiğinde, seni en çok zorlayan düşünceyi destekleyen ve çürüten gerçek olgular neler?"
            )
        return (
            f"I see your distress is at {mood_now}/10—while carrying {focus_quote}, your nervous system is under heavy load. "
            "Before dissecting the thought, try two cycles with the WHO 4-6 Breathing guide above (inhale 4s, exhale 6s). "
            "When ready, what concrete facts support or contradict the toughest assumption in that thought?"
        )

    # 6. Dynamic stage flow anchored to user's actual message + top clinical protocol
    if prev_stage in (SessionStage.MOOD_CHECK, SessionStage.THOUGHT_ELICITATION):
        if language == "tr":
            if top_label:
                intro = f"İfadende ({focus_quote}) '{top_label_tr}' eğilimi öne çıkıyor."
            elif abstained:
                intro = f"Paylaştığın noktada ({focus_quote}) kesin bir bilişsel çarpıtma etiketi dayatmak yerine durumu netleştirelim."
            else:
                intro = f"Paylaştığın {focus_quote} düşüncesini birlikte kanıt temelli inceleyelim."
            protocol_line = _format_rag_takeaway(top_doc, "tr")
            return (
                f"{intro} {protocol_line}\n\n"
                "Bu düşüncenin %100 doğru olduğunu gösteren somut kanıtlar neler, ve aksini ya da daha gri bir resmi gösteren tek bir örnek ne olabilir?"
            )
        if top_label:
            intro = f"In what you shared ({focus_quote}), signals consistent with '{top_label}' stood out."
        elif abstained:
            intro = f"Looking closely at {focus_quote}, no single distortion crossed our confidence threshold—so let's examine it openly without forcing a label."
        else:
            intro = f"Let's look closely at {focus_quote} together."
        protocol_line = _format_rag_takeaway(top_doc, "en")
        return (
            f"{intro} {protocol_line}\n\n"
            "What concrete, observable facts support this thought right now, and can you name one piece of counter-evidence?"
        )

    if prev_stage == SessionStage.DISTORTION_EVIDENCE:
        prior = _short_quote(next_state.automatic_thought or message, 65)
        if language == "tr":
            return (
                f"Değerlendirdiğin bu kanıtlar ({focus_quote}) ilk düşünceni ('{prior}') daha nesnel bir zemine çekiyor. "
                "Şimdi hem zorluğu küçümsemeden hem de mutlak felaket kurmadan, gerçekten inandığın daha dengeli ve gerçekçi cümleyi nasıl yazardın?"
            )
        return (
            f"Weighing that evidence ({focus_quote}) adds real nuance to your initial thought ('{prior}'). "
            "Without forced positivity, how would you rewrite that thought into one balanced, realistic sentence you genuinely believe?"
        )

    if prev_stage == SessionStage.BALANCED_REFRAME:
        if language == "tr":
            return (
                f"Kurduğun dengeli çerçeve ({focus_quote}) bilişsel olarak çok daha esnek ve gerçekçi duruyor. "
                "Düşünce Kaydı'nı tamamlamak için aşağıdaki sıkıntı kaydırıcısını güncelle ve bugün uygulayabileceğin 10 dakikalık tek bir somut adım seç."
            )
        return (
            f"That reframe ({focus_quote}) sounds grounded and much more balanced. "
            "To complete your Thought Record, update your distress rating (0–10) on the slider below and choose one realistic 10-minute next step."
        )

    # Stage 5 / Post-summary turns: if user asks something new after summary, respond to their actual message instead of repeating stale boilerplate
    if prev_stage == SessionStage.RE_RATE_SUMMARY and next_state.turn_count >= 5 and len(message.split()) >= 5 and "?" in message:
        protocol_line = _format_rag_takeaway(top_doc, language)
        if language == "tr":
            return (
                f"Sorunu ({focus_quote}) önceki çalışmamızın üzerine ekleyerek değerlendirelim. "
                f"{protocol_line}\n\n"
                "Bu noktada hangi somut düşünceyi veya davranışı bir sonraki adımda test etmek istersin?"
            )
        return (
            f"Building on your completed reflection around {focus_quote}: {protocol_line}\n\n"
            "Which part of this situation would you like to test next?"
        )

    before = next_state.initial_mood if next_state.initial_mood is not None else 5
    after = next_state.latest_mood if next_state.latest_mood is not None else before
    delta = before - after
    if language == "tr":
        shift = f"{delta} puan azaldı" if delta > 0 else ("aynı kaldı" if delta == 0 else f"{abs(delta)} puan arttı")
        return (
            f"Beck Düşünce Kaydı Tamamlandı:\n"
            f"• İlk düşünce: {next_state.automatic_thought or 'Kaydedildi'}\n"
            f"• Dengeli yeniden çerçeve: {next_state.balanced_reframe or 'Kaydedildi'}\n"
            f"• 10 dk eylem adımı: {next_state.action_step or message}\n"
            f"• Sıkıntı değişimi: {before}/10 → {after}/10 ({shift})."
        )
    shift = f"down by {delta} point(s)" if delta > 0 else ("steady" if delta == 0 else f"up by {abs(delta)} point(s)")
    return (
        f"Beck Thought Record Complete:\n"
        f"• Automatic thought: {next_state.automatic_thought or 'Recorded'}\n"
        f"• Balanced reframe: {next_state.balanced_reframe or 'Recorded'}\n"
        f"• Next micro-step: {next_state.action_step or message}\n"
        f"• Distress shift: {before}/10 → {after}/10 ({shift})."
    )
