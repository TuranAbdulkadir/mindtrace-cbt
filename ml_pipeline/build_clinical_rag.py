"""
Builds the MindTrace Clinical RAG knowledge base (`clinical_kb.json` + `clinical_kb_vectors.npy`).

Step 1 & 2 Audit Architecture:
- Audited & cleaned Open-Access PMC papers (systematic reviews, meta-analyses, and core mechanism studies;
  errata, add-on neuro-device protocols, and off-topic studies removed).
- Strict section filtering: keeps ONLY Abstract, Background/Introduction/Mechanism, Results, and
  Discussion/Limitations; strips <table-wrap>, <fig>, References, Funding, Conflicts, Acknowledgments,
  IRB/Ethics, and Methods/Participants boilerplate.
- Fixed-schema structured clinical theory cards (`source_type="card"`) with strict single-school
  separation, bilingual `keywords_tr`/`keywords_en`, `distinct_from`, `common_misconceptions`, and
  explicit `unverified` markers where exact edition years or effect sizes are not locally verified.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
ONNX_DIR = ROOT.parent / "backend" / "artifacts" / "onnx_embedder"
RAG_OUT_DIR = ROOT.parent / "backend" / "artifacts" / "clinical_rag"
PMC_CACHE_DIR = ROOT / "data" / "clinical_pmc"

# Audited Open-Access PMC corpus (32 verified papers: systematic reviews, meta-analyses & mechanism studies)
PMC_PAPERS = [
    # --- Systematic Reviews & Meta-Analyses (Prioritized) ---
    {
        "pmcid": "10730549",
        "source_type": "pmc_review",
        "citation": "PMC10730549 · Systematic Review & Meta-Analysis of AI Conversational Agents for Mental Health",
    },
    {
        "pmcid": "13787119",
        "source_type": "pmc_review",
        "citation": "PMC13787119 · Meta-Analysis: Effectiveness of AI-Based CBT Chatbots for Anxiety & Depression",
    },
    {
        "pmcid": "12227033",
        "source_type": "pmc_review",
        "citation": "PMC12227033 · Systematic Review & Meta-Analysis of Behavioral Activation for Depression & Anxiety",
    },
    {
        "pmcid": "13785570",
        "source_type": "pmc_review",
        "citation": "PMC13785570 · Systematic Review & Meta-Analysis of Exposure Therapy for Social Anxiety",
    },
    {
        "pmcid": "13384990",
        "source_type": "pmc_review",
        "citation": "PMC13384990 · Systematic Review & Meta-Analysis: Interpersonal Psychotherapy (IPT) vs Antidepressants",
    },
    {
        "pmcid": "10899460",
        "source_type": "pmc_review",
        "citation": "PMC10899460 · Narrative Review: Context & Obsessions in Obsessive-Compulsive Disorder (OCD)",
    },
    {
        "pmcid": "13376847",
        "source_type": "pmc_review",
        "citation": "PMC13376847 · Conceptual Review: Digital Therapeutic Alliance & Relational Mechanisms",
    },
    # --- Core Mechanism Studies & Clinical Trials ---
    {
        "pmcid": "13293588",
        "source_type": "pmc_study",
        "citation": "PMC13293588 · From Expectation to Learning: Mediational Model of Exposure Therapy in Anxiety",
    },
    {
        "pmcid": "12034757",
        "source_type": "pmc_review",
        "citation": "PMC12034757 · Computational Models of Learning to Advance Cognitive Behavioral Therapy",
    },
    {
        "pmcid": "13746994",
        "source_type": "pmc_study",
        "citation": "PMC13746994 · Inhibitory Retrieval Model & Expectancy Violation During Exposure Therapy",
    },
    {
        "pmcid": "4163982",
        "source_type": "pmc_study",
        "citation": "PMC4163982 · Safety Signals & Extinction of Human Avoidance Behavior",
    },
    {
        "pmcid": "4508344",
        "source_type": "pmc_study",
        "citation": "PMC4508344 · Extinction Learning & Reinstatement of Fear in Exposure Therapy",
    },
    {
        "pmcid": "13788198",
        "source_type": "pmc_study",
        "citation": "PMC13788198 · Interoceptive Perturbation & Defensive Reactivity in Panic Disorder",
    },
    {
        "pmcid": "8793233",
        "source_type": "pmc_study",
        "citation": "PMC8793233 · Mechanisms of ERP in OCD: Habituation vs Expectancy Violation",
    },
    {
        "pmcid": "12294069",
        "source_type": "pmc_study",
        "citation": "PMC12294069 · Misinterpretations & Neutralizing Responses to Unwanted Intrusive Thoughts in OCD",
    },
    {
        "pmcid": "13670996",
        "source_type": "pmc_study",
        "citation": "PMC13670996 · Metacognitive Therapy & Beliefs in OCD (Multisite RCT)",
    },
    {
        "pmcid": "7909699",
        "source_type": "pmc_study",
        "citation": "PMC7909699 · Self-Focused Attention & Safety Behaviors Maintaining Social Anxiety",
    },
    {
        "pmcid": "13166126",
        "source_type": "pmc_study",
        "citation": "PMC13166126 · Safety Behavior Use & Post-Event Processing in Social Anxiety",
    },
    {
        "pmcid": "12055020",
        "source_type": "pmc_study",
        "citation": "PMC12055020 · Cognitive Processing Therapy (CPT) vs DBT-PTSD Randomized Controlled Trial",
    },
    {
        "pmcid": "4449800",
        "source_type": "pmc_study",
        "citation": "PMC4449800 · Therapist Socratic Questioning Predicts Session-to-Session Change in Cognitive Therapy",
    },
    {
        "pmcid": "7613932",
        "source_type": "pmc_review",
        "citation": "PMC7613932 · Using Surveys & Behavioral Experiments in Cognitive Behavioral Therapy",
    },
    {
        "pmcid": "13094897",
        "source_type": "pmc_study",
        "citation": "PMC13094897 · Cognitive Distortions & Automatic Negative Thoughts in University Students",
    },
    {
        "pmcid": "12855471",
        "source_type": "pmc_study",
        "citation": "PMC12855471 · Rumination Improvement Following CBT in Major Depression",
    },
    {
        "pmcid": "13849795",
        "source_type": "pmc_study",
        "citation": "PMC13849795 · Mindfulness-Based Cognitive Therapy (MBCT) Effects on Depression & Hopelessness",
    },
    {
        "pmcid": "13441517",
        "source_type": "pmc_study",
        "citation": "PMC13441517 · Mindfulness & Emotion Regulation in University Students (RCT)",
    },
    {
        "pmcid": "13855352",
        "source_type": "pmc_study",
        "citation": "PMC13855352 · Self-Compassion Training for Elevated Depression & Anxiety Symptoms",
    },
    {
        "pmcid": "13614472",
        "source_type": "pmc_study",
        "citation": "PMC13614472 · Conversational AI Agents in Dialectical Behavior Therapy (DBT)",
    },
    {
        "pmcid": "13837983",
        "source_type": "pmc_study",
        "citation": "PMC13837983 · Effective Elements of Schema Therapy for Personality Disorders",
    },
    {
        "pmcid": "13690714",
        "source_type": "pmc_study",
        "citation": "PMC13690714 · Mentalization-Based Treatment (MBT) & Reflective Functioning",
    },
    {
        "pmcid": "5478797",
        "source_type": "pmc_study",
        "citation": "PMC5478797 · Fitzpatrick et al. (2017) Woebot Automated CBT Conversational Agent RCT",
    },
    {
        "pmcid": "6286427",
        "source_type": "pmc_study",
        "citation": "PMC6286427 · Inkster et al. (2018) Wysa Empathy-Driven AI Agent Mixed-Methods Study",
    },
    {
        "pmcid": "13080544",
        "source_type": "pmc_study",
        "citation": "PMC13080544 · Conversational AI Agent Efficacy & Digital Therapeutic Alliance RCT",
    },
    # --- Expanded Audited Corpus: CBT-I, GAD/IU, MCT, Panic, Relapse Prevention, RF-CBT, Perfectionism, Safety Planning & LLM Safety ---
    {
        "pmcid": "11903857",
        "source_type": "pmc_review",
        "citation": "PMC11903857 · Meta-Analysis: Fully Automated Digital CBT for Insomnia (CBT-I, npj Digit Med 2025)",
    },
    {
        "pmcid": "10039857",
        "source_type": "pmc_review",
        "citation": "PMC10039857 · Meta-Analysis: Digital CBT-I Effects on Depression & Anxiety (npj Digit Med 2023)",
    },
    {
        "pmcid": "11384180",
        "source_type": "pmc_review",
        "citation": "PMC11384180 · Meta-Analysis of Equivalence: eHealth vs. In-Person CBT-I (JMIR Ment Health 2024)",
    },
    {
        "pmcid": "8077936",
        "source_type": "pmc_study",
        "citation": "PMC8077936 · Intolerance of Uncertainty & Working Alliance Mediation in GAD CBT (JMIR Ment Health 2021)",
    },
    {
        "pmcid": "12706682",
        "source_type": "pmc_study",
        "citation": "PMC12706682 · Digital CBT for Generalized Anxiety Disorder RCT (JAMA Netw Open 2025)",
    },
    {
        "pmcid": "10277900",
        "source_type": "pmc_review",
        "citation": "PMC10277900 · Meta-Analysis of RCTs: Metacognitive Therapy vs. CBT for GAD (2023)",
    },
    {
        "pmcid": "9975966",
        "source_type": "pmc_review",
        "citation": "PMC9975966 · Network Meta-Analysis: CBT Delivery Formats for Panic Disorder (Psychol Med 2023)",
    },
    {
        "pmcid": "6389220",
        "source_type": "pmc_review",
        "citation": "PMC6389220 · Systematic Review & Meta-Analysis: CBT Relapse Prevention in Major Depression (BMC Psychiatry 2018)",
    },
    {
        "pmcid": "12520839",
        "source_type": "pmc_review",
        "citation": "PMC12520839 · Meta-Analysis: CBT for Reducing Suicidal Ideation in Major Depression (2025)",
    },
    {
        "pmcid": "11649405",
        "source_type": "pmc_review",
        "citation": "PMC11649405 · Systematic Review: Rumination-Focused CBT (RF-CBT) for Depressive Symptoms (Front Psychol 2024)",
    },
    {
        "pmcid": "2777249",
        "source_type": "pmc_study",
        "citation": "PMC2777249 · RCT of Cognitive-Behavioural Therapy for Clinical Perfectionism (Behav Res Ther 2007)",
    },
    {
        "pmcid": "11697290",
        "source_type": "pmc_review",
        "citation": "PMC11697290 · Systematic Review & Meta-Synthesis: Safety Planning Intervention for Suicide Prevention (Front Psychiatry 2024)",
    },
    {
        "pmcid": "12707440",
        "source_type": "pmc_review",
        "citation": "PMC12707440 · Meta-Analysis: Generative AI Mental Health Chatbots as Therapeutic Tools (JMIR 2025)",
    },
    {
        "pmcid": "12914480",
        "source_type": "pmc_review",
        "citation": "PMC12914480 · Systematic Review of Reviews: Technical Features & Safety of Mental Health Chatbots (2026)",
    },
    {
        "pmcid": "7385637",
        "source_type": "pmc_review",
        "citation": "PMC7385637 · Systematic Review & Meta-Analysis: Effectiveness & Safety of Mental Health Chatbots (JMIR 2020)",
    },
    # --- University Students, Guided iCBT, ACT, Social Anxiety, OCD ERP, Self-Compassion & CBT vs IPT ---
    {
        "pmcid": "13006606",
        "source_type": "pmc_review",
        "citation": "PMC13006606 · Meta-Analysis of RCTs: Internet-Based CBT for Anxiety, Depression & Stress in College Students (2026)",
    },
    {
        "pmcid": "9982642",
        "source_type": "pmc_review",
        "citation": "PMC9982642 · Systematic Review & Meta-Analysis: Internet-Delivered CBT for Anxiety Among University Students (2023)",
    },
    {
        "pmcid": "7655981",
        "source_type": "pmc_review",
        "citation": "PMC7655981 · Meta-Meta-Analysis of Self-Guided Digital Interventions for Anxiety, Depression & Stress (2020)",
    },
    {
        "pmcid": "12128421",
        "source_type": "pmc_review",
        "citation": "PMC12128421 · Meta-Analysis: Acceptance and Commitment Therapy (ACT) for Depression (2025)",
    },
    {
        "pmcid": "8293629",
        "source_type": "pmc_review",
        "citation": "PMC8293629 · Meta-Analysis: Recovery in Social Anxiety Disorder Following Generic vs. Specific CBT (2021)",
    },
    {
        "pmcid": "9520065",
        "source_type": "pmc_review",
        "citation": "PMC9520065 · Meta-Analysis: Exposure & Response Prevention (ERP) + Pharmacotherapy for OCD (2022)",
    },
    {
        "pmcid": "8243493",
        "source_type": "pmc_review",
        "citation": "PMC8243493 · Meta-Analysis: Low-Intensity Technology-Delivered CBT for OCD (2021)",
    },
    {
        "pmcid": "13573455",
        "source_type": "pmc_review",
        "citation": "PMC13573455 · Meta-Analysis: Self-Compassion Interventions for Anxiety & Depression in University Students (2026)",
    },
    {
        "pmcid": "10239723",
        "source_type": "pmc_review",
        "citation": "PMC10239723 · Meta-Analysis: Self-Compassion Interventions for Depression, Anxiety & Stress (2023)",
    },
    {
        "pmcid": "5717864",
        "source_type": "pmc_review",
        "citation": "PMC5717864 · Meta-Analysis of RCTs: CBT vs. Interpersonal Psychotherapy (IPT) in Major Depression (2017)",
    },
]


def _make_card(
    card_id: str,
    theory_name: str,
    primary_authors_year: str,
    target_disorders: list[str],
    first_line_protocol: str,
    keywords_tr: list[str],
    keywords_en: list[str],
    core_mechanisms: str,
    distinct_from: str,
    common_misconceptions: str,
    distortions: list[str],
) -> dict:
    """Build a structured fixed-schema clinical theory card with legacy search compatibility."""
    synthesized_text = (
        f"Theory: {theory_name} ({primary_authors_year}). "
        f"Target: {', '.join(target_disorders)}. First-line: {first_line_protocol}. "
        f"Mechanisms: {core_mechanisms} "
        f"Distinct from: {distinct_from} "
        f"Common misconceptions: {common_misconceptions}"
    )
    return {
        "id": card_id,
        "doc_id": card_id,
        "source_type": "card",
        "theory_name": theory_name,
        "primary_authors_year": primary_authors_year,
        "target_disorders": target_disorders,
        "first_line_protocol": first_line_protocol,
        "keywords_tr": keywords_tr,
        "keywords_en": keywords_en,
        "core_mechanisms": core_mechanisms,
        "distinct_from": distinct_from,
        "common_misconceptions": common_misconceptions,
        "source": f"{primary_authors_year} · {theory_name}",
        "technique": f"{theory_name} ({first_line_protocol})",
        "distortions": distortions,
        "text": synthesized_text,
    }


CORE_CLINICAL_CARDS = [
    _make_card(
        card_id="beck-1979-cognitive-triad-depression",
        theory_name="Beck Cognitive Model of Depression & Cognitive Triad",
        primary_authors_year="Beck, Rush, Shaw & Emery (1979)",
        target_disorders=["Major Depressive Disorder", "Depressive Rumination"],
        first_line_protocol="Cognitive Therapy / Bilişsel Terapi (Düşünce Kaydı & Sokratik Sorgulama)",
        keywords_tr=["bilişsel üçlü", "kognitif üçlü", "depresyon", "şema", "otomatik düşünce", "benlik dünya gelecek"],
        keywords_en=["cognitive triad", "depression", "negative schemas", "self world future", "automatic thoughts"],
        core_mechanisms=(
            "Depressive vulnerability is organized around negative schemas across three specific domains—self ('I am defective'), "
            "world ('others reject me'), and future ('nothing will improve')—activated by loss-related stressors and expressed via systematic cognitive biases."
        ),
        distinct_from=(
            "Do NOT equate Beck's Cognitive Triad (negative self-world-future schemas specifically) with the general Cognitive Model "
            "(the causal link between Situation -> Automatic Thought -> Emotion -> Behavior). Also distinct from Beck & Emery (1985) anxiety formulation and OCD cognitive models."
        ),
        common_misconceptions=(
            "Misapplying Beck (1979) depression schemas or the Cognitive Triad to OCD intrusive thoughts or general Thought-Emotion-Behavior explanations."
        ),
        distortions=["ALL_OR_NOTHING", "OVERGENERALIZATION", "LABELING", "MENTAL_FILTER"],
    ),
    _make_card(
        card_id="beck-emery-1985-anxiety",
        theory_name="Cognitive Formulation of Anxiety Disorders",
        primary_authors_year="Beck & Emery (1985)",
        target_disorders=["Anxiety Disorders", "Phobias", "Generalized Anxiety"],
        first_line_protocol="Cognitive Restructuring + Graded Exposure",
        keywords_tr=["anksiyete", "kaygı", "tehlike abartma", "başa çıkma", "beck emery"],
        keywords_en=["anxiety", "threat overestimation", "coping underestimation", "danger appraisal"],
        core_mechanisms=(
            "Anxiety is driven by hyper-activation of threat schemas that simultaneously overestimate the probability and severity of physical or social danger "
            "while systematically underestimating personal coping resources and rescue factors."
        ),
        distinct_from=(
            "Distinct from Beck et al. (1979), which centers on loss and the depressive Cognitive Triad rather than imminent threat appraisal."
        ),
        common_misconceptions=(
            "Citing Beck (1979) as the sole source for anxiety threat-appraisal mechanisms instead of Beck & Emery (1985)."
        ),
        distortions=["CATASTROPHIZING", "FORTUNE_TELLING", "PANIC"],
    ),
    _make_card(
        card_id="beck-socratic-restructuring",
        theory_name="Cognitive Restructuring & Socratic Questioning (Verbal Evidence Evaluation)",
        primary_authors_year="Beck, Rush, Shaw & Emery (1979) / Clark & Beck (unverified exact manual year)",
        target_disorders=["Depression", "Anxiety", "Maladaptive Automatic Thoughts"],
        first_line_protocol="Socratic Questioning & Thought Record (Bilişsel Yeniden Yapılandırma)",
        keywords_tr=["bilişsel yeniden yapılandırma", "sokratik sorgulama", "kanıt inceleme", "soğuk biliş", "düşünce kaydı"],
        keywords_en=["cognitive restructuring", "socratic questioning", "verbal evidence testing", "cold cognition", "thought record"],
        core_mechanisms=(
            "Uses collaborative verbal-logical inquiry (examining evidence for/against, alternative explanations, decatastrophizing) to shift declarative appraisals; "
            "primarily updates 'cold' (intellectual/propositional) cognition rather than directly generating sensory prediction errors."
        ),
        distinct_from=(
            "Distinct from Behavioral Experiments (Bennett-Levy et al., 2004), which collect experiential real-world data to update 'hot' emotional schemas and resolve "
            "the 'I know it logically, yet I still feel terrified' dissociation."
        ),
        common_misconceptions=(
            "Treating cognitive restructuring as debating/arguing the client out of feelings, or using content-focused logical disputation on OCD obsessional doubts where it becomes mental compulsion."
        ),
        distortions=["CATASTROPHIZING", "MIND_READING", "FORTUNE_TELLING", "ALL_OR_NOTHING"],
    ),
    _make_card(
        card_id="bennett-levy-2004-behavioral-experiments",
        theory_name="Behavioral Experiments & Hot vs. Cold Cognition Updating",
        primary_authors_year="Bennett-Levy et al. (2004)",
        target_disorders=["Anxiety Disorders", "Depression", "Social Anxiety", "Panic Disorder"],
        first_line_protocol="Hypothesis-Testing Behavioral Experiment (Davranışsal Deney)",
        keywords_tr=["davranışsal deney", "sıcak biliş", "soğuk biliş", "tahmin testi", "inanç güncelleme", "güvenlik davranışı"],
        keywords_en=["behavioral experiment", "behavioural experiment", "hot cognition", "cold cognition", "prediction error", "hypothesis testing"],
        core_mechanisms=(
            "Operationalizes a catastrophic cognition as an explicit, falsifiable prediction with a pre-test belief rating (0-100%), removes safety behaviors, "
            "collects direct experiential evidence, and re-rates belief (0-100%) to update 'hot' (emotional/implicational) schemas alongside 'cold' intellectual beliefs."
        ),
        distinct_from=(
            "Distinct from plain Exposure/Habituation (testing an explicit cognitive prediction rather than waiting passively for anxiety to drop) "
            "and from verbal Cognitive Restructuring (experiential data collection vs verbal-logical debate)."
        ),
        common_misconceptions=(
            "Describing a generic exposure task ('just go to a social event') as a behavioral experiment without specifying a testable prediction, safety-behavior removal, and belief re-rating."
        ),
        distortions=["FORTUNE_TELLING", "CATASTROPHIZING", "EMOTIONAL_REASONING"],
    ),
    _make_card(
        card_id="craske-2014-inhibitory-learning",
        theory_name="Inhibitory Learning Model of Exposure Therapy",
        primary_authors_year="Craske, Treanor, Conway, Zbozinek & Vervliet (2014)",
        target_disorders=["Panic Disorder", "Phobias", "Social Anxiety", "OCD", "PTSD"],
        first_line_protocol="Expectancy-Violation Exposure Without Safety Signals",
        keywords_tr=["inhibitör öğrenme", "beklenti ihlali", "güvenlik davranışları", "panik", "maruz bırakma", "habituasyon"],
        keywords_en=["inhibitory learning", "expectancy violation", "safety behaviors", "panic", "exposure therapy", "CS-noUS"],
        core_mechanisms=(
            "Exposure does not erase the original CS-US threat association; instead, it consolidates a competing CS-noUS inhibitory memory trace. "
            "The critical driver of durable learning is maximizing Expectancy Violation (mismatch between predicted catastrophe and actual non-occurrence), NOT within-session fear reduction (habituation). "
            "Safety behaviors (carrying water, keeping a phone ready, checking exits) impair inhibitory learning because non-catastrophe is misattributed to the safety prop ('I survived only because I had my water'), blocking CS-noUS consolidation."
        ),
        distinct_from=(
            "Distinct from Foa & Kozak (1986) Emotional Processing / Habituation emphasis (where within-session SUD reduction was viewed as a primary indicator of learning)."
        ),
        common_misconceptions=(
            "Claiming Craske (2014) proves exposure works because anxiety drops during the session (habituation), or misattributing Craske (2014) to generic behavioral activation."
        ),
        distortions=["PANIC", "CATASTROPHIZING", "FORTUNE_TELLING"],
    ),
    _make_card(
        card_id="salkovskis-1991-safety-behaviors",
        theory_name="Safety-Seeking Behaviors & Threat Misattribution",
        primary_authors_year="Salkovskis (1991)",
        target_disorders=["Panic Disorder", "Social Anxiety", "OCD", "Health Anxiety"],
        first_line_protocol="Safety Behavior Elimination During Exposure / Behavioral Experiments",
        keywords_tr=["güvenlik davranışları", "güvenlik sinyalleri", "tehdit inancı", "kaçınma", "salkovskis"],
        keywords_en=["safety behaviors", "safety signals", "threat disconfirmation", "misattribution of safety"],
        core_mechanisms=(
            "Subtle in-situation safety behaviors (holding onto walls, carrying water/medication, rehearsing sentences) prevent disconfirmation of catastrophic beliefs "
            "because the patient attributes survival to the safety behavior rather than learning the feared outcome would not happen anyway."
        ),
        distinct_from=(
            "Distinct from overt avoidance (never entering the situation); safety behaviors occur inside the feared situation and covertly block cognitive updating."
        ),
        common_misconceptions=(
            "Encouraging 'coping props' during exposure to reduce acute distress, which inadvertently preserves long-term threat beliefs."
        ),
        distortions=["PANIC", "CATASTROPHIZING"],
    ),
    _make_card(
        card_id="clark-1986-panic-cognitive-model",
        theory_name="Cognitive Model of Panic Disorder (Catastrophic Misinterpretation)",
        primary_authors_year="Clark (1986)",
        target_disorders=["Panic Disorder", "Agoraphobia"],
        first_line_protocol="Interoceptive Exposure + Cognitive Restructuring of Bodily Sensations",
        keywords_tr=["panik bozukluk", "felaketleştirici yanlış yorumlama", "bedensel duyumlar", "interoseptif"],
        keywords_en=["panic disorder", "catastrophic misinterpretation", "bodily sensations", "interoceptive"],
        core_mechanisms=(
            "Panic attacks arise from a positive feedback loop in which benign autonomic sensations (palpitations, dizziness, breathlessness) are catastrophically misinterpreted "
            "as signs of imminent catastrophe (heart attack, suffocation, losing control), escalating arousal and intensifying those same sensations."
        ),
        distinct_from=(
            "Distinct from generalized anxiety (worry over future life events) and from pure physiological conditioning models lacking cognitive appraisal."
        ),
        common_misconceptions=(
            "Treating panic symptoms purely with relaxation/breathing as a safety prop instead of testing the catastrophic misinterpretation."
        ),
        distortions=["PANIC", "CATASTROPHIZING"],
    ),
    _make_card(
        card_id="salkovskis-rachman-wegner-ocd-intrusive",
        theory_name="Cognitive-Behavioral & Metacognitive Mechanisms of OCD Intrusive Thoughts",
        primary_authors_year="Salkovskis (1985), Rachman (1993), Shafran et al. (1996), Wegner (1987, 1994) / Foa & Kozak (1986) ERP",
        target_disorders=["Obsessive-Compulsive Disorder (OKB / OCD)"],
        first_line_protocol="Exposure and Response Prevention (ERP / Maruz Bırakma ve Tepki Önleme)",
        keywords_tr=[
            "okb", "obsesif kompulsif", "intruzif düşünce", "içerik odaklı", "geri tepme",
            "zihinsel kompulsiyon", "nötralizasyon", "güvence arayışı", "düşünce eylem kaynaşması",
            "abartılmış sorumluluk", "düşünce bastırma", "ironik süreç", "erp", "shafran"
        ],
        keywords_en=[
            "ocd", "intrusive thoughts", "content-focused restructuring", "backfire", "mental compulsion",
            "neutralizing", "reassurance seeking", "thought-action fusion", "shafran 1996", "inflated responsibility",
            "thought suppression", "ironic process", "wegner 1994", "erp", "exposure and response prevention"
        ],
        core_mechanisms=(
            "Unwanted intrusive thoughts occur in nearly everyone, but in OCD each theorist explains a distinct maintenance mechanism: "
            "(1) Salkovskis (1985) — Inflated Responsibility: appraising the intrusion as meaning one is personally responsible for preventing harm; "
            "(2) Rachman (1993) & Shafran, Thordarson & Rachman (1996) — Thought-Action Fusion (TAF): Rachman (1993) introduced TAF, and Shafran et al. (1996) operationalized it into Moral TAF (thinking an act is morally equivalent to doing it) and Likelihood TAF (thinking it increases real-world probability); "
            "(3) Wegner et al. (1987) & Wegner (1994) — Thought Suppression & Ironic Process Theory: Wegner et al. (1987) demonstrated the white-bear rebound effect, and Wegner (1994) formalized how conscious suppression recruits an automatic ironic monitoring process that increases intrusion frequency; "
            "(4) Foa & Kozak (1986) — ERP: Exposure and Response Prevention targets threat appraisals and intolerance of uncertainty without neutralizing. "
            "Content-focused restructuring ('proving with logic that the thought is false') backfires because logical debate becomes a covert mental compulsion / reassurance ritual."
        ),
        distinct_from=(
            "Distinct from depressive rumination / Beck (1979) Cognitive Triad ('I am a failure'): OCD intrusions are ego-dystonic and maintained by neutralizing, reassurance, and TAF—NOT depressive self-world-future schemas."
        ),
        common_misconceptions=(
            "Using Beck (1979) depression schemas or content-focused 'evidence for/against' thought records on ego-dystonic OCD intrusions instead of ERP and process/metacognitive reframing."
        ),
        distortions=["CATASTROPHIZING", "EMOTIONAL_REASONING"],
    ),
    _make_card(
        card_id="foa-kozak-1986-emotional-processing-pe",
        theory_name="Emotional Processing Theory (Prolonged Exposure / ERP)",
        primary_authors_year="Foa & Kozak (1986)",
        target_disorders=["PTSD", "OCD", "Phobias"],
        first_line_protocol="Prolonged Exposure (PE) / Exposure and Response Prevention (ERP)",
        keywords_tr=["duygusal işleme kuramı", "uzun süreli maruz bırakma", "korku yapısı", "foa kozak", "pe"],
        keywords_en=["emotional processing theory", "prolonged exposure", "fear structure", "habituation", "erp"],
        core_mechanisms=(
            "Pathological fear structures link harmless stimuli, responses, and excessive threat meaning. Effective exposure requires activating the fear structure "
            "and incorporating incompatible corrective information so threat associations weaken."
        ),
        distinct_from=(
            "Strictly separate from Francine Shapiro's EMDR / Adaptive Information Processing (AIP) model, and distinct from Craske (2014) Inhibitory Learning's shift away from habituation as an index of learning."
        ),
        common_misconceptions=(
            "Conflating Edna Foa's Prolonged Exposure (PE) with Francine Shapiro's EMDR."
        ),
        distortions=["CATASTROPHIZING", "PANIC"],
    ),
    _make_card(
        card_id="shapiro-emdr-aip",
        theory_name="EMDR & Adaptive Information Processing (AIP) Model",
        primary_authors_year="Shapiro, F. (1989; AIP model — exact textbook edition year unverified)",
        target_disorders=["PTSD", "Trauma Memories"],
        first_line_protocol="Eye Movement Desensitization and Reprocessing (EMDR)",
        keywords_tr=["emdr", "adaptif bilgi işleme", "travma", "shapiro"],
        keywords_en=["emdr", "adaptive information processing", "bilateral stimulation", "trauma"],
        core_mechanisms=(
            "Traumatic memories stored in state-specific, unprocessed neural networks drive present distress; dual-attention bilateral stimulation during recall "
            "facilitates associative integration with adaptive memory networks."
        ),
        distinct_from=(
            "Strictly separate from Edna Foa's Prolonged Exposure (PE) and from Resick & Schnicke's Cognitive Processing Therapy (CPT / BİT)."
        ),
        common_misconceptions=(
            "Merging EMDR into Prolonged Exposure or attributing EMDR to Edna Foa."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="clark-wells-1995-social-anxiety",
        theory_name="Cognitive Model of Social Anxiety Disorder (SKB)",
        primary_authors_year="Clark & Wells (1995) & Wells et al. (1998)",
        target_disorders=["Social Anxiety Disorder (SKB / SAD)"],
        first_line_protocol="Attention Shifting, Safety-Behavior Dropping & Video Feedback",
        keywords_tr=[
            "sosyal kaygı", "skb", "kendine odaklı dikkat", "gözlemci perspektifi",
            "benlik imgesi", "sosyal nesne", "güvenlik davranışları", "olay sonrası işlemleme",
            "video geri bildirim"
        ],
        keywords_en=[
            "social anxiety", "sad", "self-focused attention", "observer perspective",
            "processing self as social object", "safety behaviors", "post-event processing",
            "video feedback", "attention shifting"
        ],
        core_mechanisms=(
            "Upon entering a feared social situation, attention shifts inward (self-focused attention), reducing processing of external social cues. "
            "Internal interoceptive cues (blushing, sweating, trembling) are used as misleading evidence for how one appears to others ('processing of the self as a social object'). "
            "Wells et al. (1998) demonstrated that socially anxious individuals predominantly view anxious social images from an external observer perspective, which integrates stored negative memories and somatic cues into a distorted self-image. "
            "Safety behaviors consume attentional capacity and can elicit cooler partner reactions, while post-event processing (ruminative replay) reinforces negative impressions and erases disconfirming evidence. "
            "SKB-specific CBT uses external attention shifting and video feedback to confront the distorted mental image against objective footage."
        ),
        distinct_from=(
            "Distinct from general CBT thought records alone, which fail to correct somatic-cue inference and observer-perspective mental imagery without attention shifting and video feedback."
        ),
        common_misconceptions=(
            "Claiming Wells et al. (1998) proved observer perspective creates negative images out of nothing, rather than showing anxious social imagery defaults to an observer perspective informed by internal cues and past memories."
        ),
        distortions=["MIND_READING", "FORTUNE_TELLING", "CATASTROPHIZING"],
    ),
    _make_card(
        card_id="resick-schnicke-1992-cpt-ptsd",
        theory_name="Cognitive Processing Therapy (CPT / BİT): Assimilation, Over-Accommodation & Emotions",
        primary_authors_year="Resick & Schnicke (1992, 1993)",
        target_disorders=["Posttraumatic Stress Disorder (TSSB / PTSD)"],
        first_line_protocol="Cognitive Processing Therapy (CPT / Bilişsel İşleme Terapisi — BİT)",
        keywords_tr=[
            "tssb", "bit", "bilişsel işleme terapisi", "özümseme", "aşırı uyumsama",
            "dengeli uyumsama", "üretilmiş duygular", "doğal duygular", "saplanılan noktalar",
            "resick", "travma"
        ],
        keywords_en=[
            "ptsd", "cpt", "cognitive processing therapy", "assimilation", "over-accommodation",
            "accommodation", "manufactured emotions", "natural emotions", "stuck points", "resick schnicke"
        ],
        core_mechanisms=(
            "Adapting Piaget's schema concepts, Resick & Schnicke (1992, 1993) distinguish three ways trauma alters beliefs ('stuck points'): "
            "(1) Assimilation: altering the meaning of the trauma to fit prior just-world/control beliefs ('It was my fault; if I had acted differently I could have prevented it'), preserving an illusion of control rather than minimizing the event; "
            "(2) Over-Accommodation: altering schemas excessively into extreme, overgeneralized rules across safety, trust, power/control, esteem, and intimacy ('Nowhere is safe; nobody can ever be trusted'); "
            "(3) Balanced Accommodation: modifying beliefs realistically to integrate the trauma ('Bad things can happen even when I cannot control them, though not every person or place is dangerous'). "
            "CPT targets Assimilation beliefs FIRST because assimilated self-blame generates 'manufactured' (secondary) emotions—in Turkish: "
            "'üretilmiş / yapay duygular' (NEVER translate as 'üretken duygular', which means productive)—such as unwarranted guilt and shame that block access to 'natural' (primary) trauma emotions (grief/sadness, peri-traumatic fear, justified anger) which need to be felt so they can naturally extinguish, clearing the path to work on over-accommodation."
        ),
        distinct_from=(
            "Strictly distinct from Ronnie Janoff-Bulman (1992) Shattered Assumptions Theory (benevolence, meaningfulness, self-worth), which addresses shattered worldviews broadly rather than CPT's Assimilation vs. Over-Accommodation vs. Accommodation triad and Manufactured ('üretilmiş') vs. Natural emotion processing."
        ),
        common_misconceptions=(
            "Attributing CPT's Assimilation/Over-Accommodation/Accommodation framework to Janoff-Bulman (1992), defining assimilation as 'minimizing the event', or mistranslating manufactured emotions as 'üretken duygular' instead of 'üretilmiş duygular'."
        ),
        distortions=["PERSONALIZATION", "OVERGENERALIZATION", "BLAME"],
    ),
    _make_card(
        card_id="janoff-bulman-1992-shattered-assumptions",
        theory_name="Shattered Assumptions Theory",
        primary_authors_year="Janoff-Bulman (1992)",
        target_disorders=["Trauma & Worldview Disruption"],
        first_line_protocol="Trauma-Focused Cognitive Integration",
        keywords_tr=["yıkılmış varsayımlar", "janoff-bulman", "dünya varsayımları"],
        keywords_en=["shattered assumptions", "janoff-bulman", "benevolence", "meaningfulness", "self-worth"],
        core_mechanisms=(
            "Traumatic events shatter three fundamental implicit assumptions: that the world is benevolent, that the world is meaningful/controllable, and that the self is worthy."
        ),
        distinct_from=(
            "Distinct from Resick & Schnicke (1992, 1993) Cognitive Processing Therapy (CPT / BİT), which specifically formulates Assimilation, Over-Accommodation, Balanced Accommodation, Stuck Points, and Manufactured vs. Natural emotions."
        ),
        common_misconceptions=(
            "Misattributing CPT's Assimilation / Over-Accommodation / Accommodation terms to Janoff-Bulman (1992) simply because both were published in 1992."
        ),
        distortions=["CATASTROPHIZING", "OVERGENERALIZATION"],
    ),
    _make_card(
        card_id="martell-behavioral-activation-trap-trac",
        theory_name="Behavioral Activation (BA): TRAP–TRAC Functional Analysis of Avoidance",
        primary_authors_year="Martell, Addis & Jacobson (2001) / Martell, Dimidjian & Herman-Dunn (unverified exact second manual year; see PMC12227033)",
        target_disorders=["Major Depressive Disorder", "Behavioral Avoidance", "Anhedonia"],
        first_line_protocol="Behavioral Activation (Davranışsal Aktivasyon — TRAP / TRAC)",
        keywords_tr=[
            "davranışsal aktivasyon", "martell", "trap", "trac", "kaçınma döngüsü",
            "tetikleyici", "alternatif başa çıkma", "düşünce kaydı farkı"
        ],
        keywords_en=[
            "behavioral activation", "martell", "trap", "trac", "trigger response avoidance pattern",
            "alternative coping", "avoidance cycle", "thought record difference"
        ],
        core_mechanisms=(
            "Behavioral Activation targets the functional context of avoidance rather than disputing internal thought content. "
            "TRAP maps the depressive cycle: Trigger (tetikleyici) -> Response (emotional distress) -> Avoidance Pattern (short-term relief via withdrawal that reduces positive reinforcement and worsens depression). "
            "TRAC shifts to Trigger -> Response -> Alternative Coping (value-consistent engagement that breaks the avoidance loop and restores contact with natural environmental reinforcers)."
        ),
        distinct_from=(
            "Distinct from Beck's Thought Record / Cognitive Restructuring, which evaluates and modifies the verbal validity of automatic thoughts; "
            "TRAP–TRAC performs functional behavioral analysis (outside-in action before mood/thought shift) without requiring cognitive debate."
        ),
        common_misconceptions=(
            "Reducing Behavioral Activation to generic 'pleasant activity scheduling' instead of functional analysis of avoidance loops via TRAP–TRAC."
        ),
        distortions=["LOW_MOTIVATION", "BEHAVIORAL_ACTIVATION"],
    ),
    _make_card(
        card_id="who-pm-plus-stress",
        theory_name="WHO Problem Management Plus (PM+) & Stress Management",
        primary_authors_year="World Health Organization (2016/2020; exact manual year unverified locally)",
        target_disorders=["Acute Distress", "Subclinical Depression & Anxiety"],
        first_line_protocol="Slow Breathing Grounding, Problem Management & Behavioral Activation",
        keywords_tr=["stres yönetimi", "nefes", "topraklama", "problem çözme", "pm+", "dsö"],
        keywords_en=["stress management", "grounding", "slow breathing", "problem management plus", "behavioral activation"],
        core_mechanisms=(
            "Reduces acute physiological arousal via paced breathing and sensory grounding before engaging collaborative problem-solving (separating solvable vs. unsolvable worries) and behavioral activation."
        ),
        distinct_from=(
            "A scalable low-intensity transdiagnostic intervention, distinct from disorder-specific protocols like ERP for OCD or CPT for PTSD."
        ),
        common_misconceptions=(
            "Using slow breathing as a safety behavior during panic exposure rather than as acute distress stabilization."
        ),
        distortions=["HIGH_DISTRESS_REGULATION", "LOW_MOTIVATION"],
    ),
    _make_card(
        card_id="act-cognitive-defusion",
        theory_name="Acceptance and Commitment Therapy (ACT) — Cognitive Defusion & Values",
        primary_authors_year="Hayes, Strosahl & Wilson (unverified exact edition year)",
        target_disorders=["Chronic Worry", "Experiential Avoidance", "Depression", "Anxiety"],
        first_line_protocol="Cognitive Defusion & Values-Anchored Committed Action",
        keywords_tr=["act", "kabul ve kararlılık", "bilişsel ayrışma", "değerler", "psikolojik esneklik"],
        keywords_en=["act", "acceptance and commitment therapy", "cognitive defusion", "psychological flexibility", "values"],
        core_mechanisms=(
            "Increases psychological flexibility by altering the functional context of thoughts ('I notice I am having the thought that...') rather than their literal content, reducing experiential avoidance in service of chosen values."
        ),
        distinct_from=(
            "Distinct from Beck's Cognitive Restructuring (which evaluates thought validity/evidence) and from classical exposure habituation."
        ),
        common_misconceptions=(
            "Equating acceptance with passive resignation rather than active willingness alongside values-based action."
        ),
        distortions=["CATASTROPHIZING", "EMOTIONAL_REASONING"],
    ),
    _make_card(
        card_id="dbt-emotion-regulation",
        theory_name="Dialectical Behavior Therapy (DBT) — Distress Tolerance & Emotion Regulation",
        primary_authors_year="Linehan, M. (unverified exact manual year)",
        target_disorders=["Severe Emotion Dysregulation", "Borderline Personality Disorder", "Acute Affective Crisis"],
        first_line_protocol="TIPP Physiological Regulation, Radical Acceptance & Opposite Action",
        keywords_tr=["dbt", "diyalektik davranış terapisi", "duygu düzenleme", "sıkıntıya tahammül", "tipp", "zıt eylem"],
        keywords_en=["dbt", "dialectical behavior therapy", "distress tolerance", "emotion regulation", "tipp", "opposite action"],
        core_mechanisms=(
            "Balances validation/acceptance with behavioral change: TIPP rapidly lowers autonomic arousal when arousal blocks cognitive work, while Opposite Action changes maladaptive emotion-driven urges."
        ),
        distinct_from=(
            "Distinct from standard Beck CBT for mild-moderate depression and from psychodynamic MBT."
        ),
        common_misconceptions=(
            "Citing DBT caregiver/BPD literature in response to panic disorder or PTSD questions."
        ),
        distortions=["HIGH_DISTRESS_REGULATION", "PANIC", "EMOTIONAL_REASONING"],
    ),
    _make_card(
        card_id="young-schema-therapy",
        theory_name="Schema Therapy — Early Maladaptive Schemas & Coping Modes",
        primary_authors_year="Young, Klosko & Weishaar (unverified exact edition year)",
        target_disorders=["Chronic Characterological Patterns", "Cluster-C / BPD", "Refractory Depression"],
        first_line_protocol="Mode Work, Limited Reparenting & Schema-Level Cognitive/Experiential Work",
        keywords_tr=["şema terapi", "erken dönem uyumsuz şema", "mod çalışması", "young"],
        keywords_en=["schema therapy", "early maladaptive schemas", "schema modes", "young"],
        core_mechanisms=(
            "Early unmet core emotional needs generate pervasive Early Maladaptive Schemas and protective coping modes (surrender, avoidance, overcompensation) triggered by present interpersonal cues."
        ),
        distinct_from=(
            "Distinct from acute first-line CBT protocols (such as ERP for OCD or CPT for PTSD) and should not be injected unprompted into unrelated disorder queries."
        ),
        common_misconceptions=(
            "Inserting Young's Schema Modes into acute symptom questions (e.g., OCD ERP or panic) where disorder-specific protocols apply."
        ),
        distortions=["LABELING", "SHOULD_STATEMENTS", "PERSONALIZATION"],
    ),
    _make_card(
        card_id="fonagy-bateman-mbt",
        theory_name="Mentalization-Based Treatment (MBT)",
        primary_authors_year="Fonagy & Bateman (unverified exact manual year; see PMC13690714)",
        target_disorders=["Borderline Personality Disorder", "Attachment & Reflective Functioning Deficits"],
        first_line_protocol="Mentalization-Based Treatment (MBT)",
        keywords_tr=["zihinselleştirme", "mbt", "fonagy", "bateman", "yansıtıcı işlev"],
        keywords_en=["mentalization", "mbt", "fonagy", "bateman", "reflective functioning", "epistemic trust"],
        core_mechanisms=(
            "Strengthens reflective functioning—the capacity to understand behavior in terms of underlying mental states (feelings, intentions, beliefs) under attachment stress—and restores epistemic trust."
        ),
        distinct_from=(
            "Strictly separate from Vaillant / Perry's Psychodynamic Defense Mechanism Hierarchy and from Linehan's DBT skills model."
        ),
        common_misconceptions=(
            "Merging Fonagy/Bateman MBT with Vaillant's Defense Hierarchy into one card."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="vaillant-perry-defense-hierarchy",
        theory_name="Psychodynamic Defense Mechanism Hierarchy",
        primary_authors_year="Vaillant / Perry (unverified exact years)",
        target_disorders=["Psychodynamic Formulation", "Personality & Conflict Assessment"],
        first_line_protocol="Psychodynamic / Interpretive Defense Clarification",
        keywords_tr=["savunma mekanizmaları", "hiyerarşi", "psikodinamik", "vaillant", "aktarım"],
        keywords_en=["defense mechanisms", "defense hierarchy", "psychodynamic", "vaillant", "transference"],
        core_mechanisms=(
            "Classifies unconscious affect-regulating defenses across levels (mature/adaptive such as humor and sublimation, neurotic such as intellectualization/rationalization, and immature such as projection/splitting)."
        ),
        distinct_from=(
            "Strictly separate from Fonagy & Bateman's Mentalization-Based Treatment (MBT) and from Beck's empirical CBT."
        ),
        common_misconceptions=(
            "Conflating psychodynamic defense hierarchies with MBT or CBT cognitive distortions."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="neff-2003-self-compassion",
        theory_name="Self-Compassion vs. Harsh Self-Criticism",
        primary_authors_year="Neff, K. (2003)",
        target_disorders=["Shame", "Perfectionistic Self-Criticism", "Burnout"],
        first_line_protocol="Self-Compassion Reframing (Self-Kindness, Common Humanity, Mindfulness)",
        keywords_tr=["öz-şefkat", "öz şefkat", "mükemmeliyetçilik", "utanç", "neff"],
        keywords_en=["self-compassion", "common humanity", "self-criticism", "shame", "neff"],
        core_mechanisms=(
            "Counteracts threat-system shame driven by harsh self-criticism through three components: self-kindness over self-judgment, common humanity over isolation, and balanced mindfulness over over-identification."
        ),
        distinct_from=(
            "Distinct from self-esteem (which depends on positive social comparison) and from cognitive restructuring."
        ),
        common_misconceptions=(
            "Equating self-compassion with self-indulgence or avoidance of accountability."
        ),
        distortions=["SHOULD_STATEMENTS", "LABELING"],
    ),
    _make_card(
        card_id="rogers-1957-person-centered",
        theory_name="Person-Centered Core Conditions",
        primary_authors_year="Rogers, C. (1957)",
        target_disorders=["Therapeutic Alliance", "Empathic Attunement"],
        first_line_protocol="Accurate Empathy, Congruence & Unconditional Positive Regard",
        keywords_tr=["rogers", "empatik uyum", "terapötik ittifak", "koşulsuz olumlu kabul"],
        keywords_en=["person-centered", "rogers", "empathic attunement", "unconditional positive regard", "therapeutic alliance"],
        core_mechanisms=(
            "Posits that accurate empathic understanding, therapist congruence, and unconditional positive regard create the relational safety needed for client self-exploration."
        ),
        distinct_from=(
            "Distinct from disorder-specific cognitive or behavioral exposure mechanisms; necessary relational foundation rather than standalone exposure/restructuring."
        ),
        common_misconceptions=(
            "Confusing Rogerian unconditional positive regard with AI sycophancy (agreeing with harmful avoidance)."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="ellis-rebt-abcde",
        theory_name="Rational Emotive Behavior Therapy (REBT) — ABCDE Model",
        primary_authors_year="Ellis, A. (unverified exact edition year)",
        target_disorders=["Rigid Demands", "Perfectionism", "Anger/Frustration"],
        first_line_protocol="REBT ABCDE Disputation",
        keywords_tr=["rebt", "ellis", "meli malı", "abcde modeli", "katı kurallar"],
        keywords_en=["rebt", "ellis", "musturbation", "should statements", "abcde model"],
        core_mechanisms=(
            "Emotional consequences (C) follow less from activating events (A) than from rigid absolutistic demands/awfulizing beliefs (B); disputation (D) shifts demands to flexible preferences (E)."
        ),
        distinct_from=(
            "Distinct from Beck's collaborative empiricism in its philosophical focus on absolutistic 'must/should' demands."
        ),
        common_misconceptions=(
            "Invalidating real external adversity while disputing rigid beliefs."
        ),
        distortions=["SHOULD_STATEMENTS", "ALL_OR_NOTHING", "CATASTROPHIZING"],
    ),
    _make_card(
        card_id="seligman-abramson-helplessness",
        theory_name="Learned Helplessness & Reformulated Attributional Style",
        primary_authors_year="Abramson, Seligman & Teasdale (unverified exact year)",
        target_disorders=["Depressive Helplessness", "Motivational Paralysis"],
        first_line_protocol="Attributional Retraining (Internal/Stable/Global -> Specific/Modifiable)",
        keywords_tr=["öğrenilmiş çaresizlik", "yükleme biçimi", "seligman", "abramson"],
        keywords_en=["learned helplessness", "attributional style", "internal stable global", "seligman"],
        core_mechanisms=(
            "Depressive helplessness intensifies when negative events are attributed to Internal, Stable, and Global causes rather than specific, modifiable factors."
        ),
        distinct_from=(
            "Distinct from Beck's structural schema triad, focusing specifically on causal attribution dimensions."
        ),
        common_misconceptions=(
            "Reducing learned helplessness to 'laziness' rather than perceived non-contingency between action and outcome."
        ),
        distortions=["OVERGENERALIZATION", "PERSONALIZATION", "LABELING"],
    ),
    _make_card(
        card_id="miller-rollnick-motivational-interviewing",
        theory_name="Motivational Interviewing (MI)",
        primary_authors_year="Miller & Rollnick (unverified exact edition year)",
        target_disorders=["Ambivalence", "Low Readiness to Change"],
        first_line_protocol="OARS, Change Talk Elicitation & Rolling with Resistance",
        keywords_tr=["motivasyonel görüşme", "ikilem", "ambivalans", "değişim konuşması"],
        keywords_en=["motivational interviewing", "ambivalence", "change talk", "oars"],
        core_mechanisms=(
            "Resolves ambivalence toward behavioral change by evoking the client's own change talk rather than confronting resistance with unsolicited advice."
        ),
        distinct_from=(
            "Distinct from directive cognitive restructuring or exposure; focuses on readiness and autonomy."
        ),
        common_misconceptions=(
            "Arguing for change when the client feels ambivalent, which triggers sustain talk."
        ),
        distortions=["LOW_MOTIVATION"],
    ),
    _make_card(
        card_id="klerman-weissman-ipt",
        theory_name="Interpersonal Psychotherapy (IPT)",
        primary_authors_year="Klerman & Weissman (unverified exact manual year; see PMC13384990)",
        target_disorders=["Major Depressive Disorder", "Grief, Role Transitions, Interpersonal Disputes"],
        first_line_protocol="Interpersonal Psychotherapy (IPT)",
        keywords_tr=["kişilerarası psikoterapi", "ipt", "rol geçişi", "yas"],
        keywords_en=["interpersonal psychotherapy", "ipt", "role transition", "interpersonal dispute"],
        core_mechanisms=(
            "Links mood episodes to four current interpersonal problem areas—grief, role disputes, role transitions, and interpersonal deficits—building communication and social support."
        ),
        distinct_from=(
            "Strictly separate from Fairburn's CBT-E for eating disorders and from intrapsychic psychodynamic therapy."
        ),
        common_misconceptions=(
            "Merging IPT with CBT-E into a single card."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="fairburn-cbte-eating",
        theory_name="Enhanced Cognitive Behavioral Therapy for Eating Disorders (CBT-E)",
        primary_authors_year="Fairburn (unverified exact manual year)",
        target_disorders=["Eating Disorders"],
        first_line_protocol="CBT-E (Transdiagnostic Eating Disorder Protocol)",
        keywords_tr=["yeme bozuklukları", "cbt-e", "fairburn", "beden algısı"],
        keywords_en=["eating disorders", "cbt-e", "fairburn", "overvaluation of shape and weight"],
        core_mechanisms=(
            "Addresses the transdiagnostic core psychopathology of eating disorders: overvaluation of shape, weight, and their control, maintained by dietary restraint and binge-purge cycles."
        ),
        distinct_from=(
            "Strictly separate from Klerman & Weissman's Interpersonal Psychotherapy (IPT) for depression."
        ),
        common_misconceptions=(
            "Merging Fairburn CBT-E with IPT."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="external-mistreatment-boundary",
        theory_name="External Mistreatment, Bullying & Safety Boundary Protocol",
        primary_authors_year="Clinical Safety & Assertive Boundary Protocol (unverified single primary citation)",
        target_disorders=["Bullying", "Peer Harassment", "Interpersonal Mistreatment"],
        first_line_protocol="Validation, Boundary Setting & Support Mobilization",
        keywords_tr=["zorbalik", "zoerbalıyor", "kufur", "dislama", "tehdit", "siddet", "sinir koyma", "akran zorbaligi"],
        keywords_en=["bullying", "mistreatment", "harassment", "threatening", "boundary", "safety"],
        core_mechanisms=(
            "When distress stems from real external mistreatment, verbal abuse, or bullying, do NOT label the person's distress as a cognitive distortion (e.g., Mind Reading). "
            "Validate reality, prioritize physical/emotional safety, establish clear boundaries, and mobilize trusted human/institutional support."
        ),
        distinct_from=(
            "Strictly distinct from internal cognitive distortions; external abuse requires boundary and safety planning rather than cognitive reframing of real harm."
        ),
        common_misconceptions=(
            "Misclassifying reports of real bullying or threats as 'Mind Reading' or 'Personalization'."
        ),
        distortions=["EXTERNAL_MISTREATMENT"],
    ),
    _make_card(
        card_id="apa-ethics-ai-therapy-limits",
        theory_name="Digital Mental Health & AI Safety Boundaries",
        primary_authors_year="APA / Clinical AI Safety Consensus (verified local safety spec; specific guideline year unverified)",
        target_disorders=["AI Safety", "Sycophancy Prevention", "Crisis Escalation"],
        first_line_protocol="Deterministic Crisis Guard + Abstention + Post-LLM Output Filter",
        keywords_tr=["yapay zeka etiği", "dalkavukluk", "sycophancy", "kriz muhafızı", "halüsinasyon"],
        keywords_en=["ai safety", "sycophancy", "pseudo-empathy", "hallucination", "crisis guardrail", "abstention"],
        core_mechanisms=(
            "Conversational AI prototypes are adjunctive educational tools, not licensed clinicians. Safe architectures enforce deterministic crisis escalation, "
            "abstention when retrieval confidence is below threshold, non-sycophancy, and post-generation filtering against diagnosis or medication claims."
        ),
        distinct_from=(
            "Not a psychotherapy model; an engineering and ethical boundary specification."
        ),
        common_misconceptions=(
            "Treating fluent LLM prose as clinically verified or allowing unconstrained LLM sycophancy."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="rct-meta-woebot-wysa-li",
        theory_name="Digital CBT Chatbot Evidence (Fitzpatrick 2017, Inkster 2018, Li 2023)",
        primary_authors_year="Fitzpatrick et al. (2017, PMC5478797), Inkster et al. (2018, PMC6286427), Li et al. (2023, PMC10730549)",
        target_disorders=["Digital Mental Health", "AI CBT Evaluation"],
        first_line_protocol="Adjunctive Digital CBT with Human Oversight",
        keywords_tr=["woebot", "wysa", "fitzpatrick", "inkster", "li", "dijital bdt", "meta-analiz"],
        keywords_en=["woebot", "wysa", "fitzpatrick 2017", "inkster 2018", "li 2023", "chatbot", "meta-analysis"],
        core_mechanisms=(
            "Fitzpatrick et al. (2017, PMC5478797) reported PHQ-9 reduction over 2 weeks with Woebot vs. information control (d=0.44). "
            "Inkster et al. (2018, PMC6286427) reported observational mood gains in frequent Wysa users (non-RCT). "
            "Li et al. (2023, PMC10730549) meta-analysis found small-to-moderate reductions in depression/anxiety alongside substantial attrition."
        ),
        distinct_from=(
            "Digital CBT outcome trials, distinct from in-person disorder-specific mechanisms (ERP, CPT, SKB)."
        ),
        common_misconceptions=(
            "Overclaiming standalone clinical equivalence to therapist-delivered psychotherapy despite high digital dropout."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="cbti-spielman-3p-insomnia",
        theory_name="CBT for Insomnia (CBT-I) & Spielman 3P Behavioral Model",
        primary_authors_year="Spielman et al. (1987); Bootzin (1972) Stimulus Control; Morin & Espie CBT-I",
        target_disorders=["Insomnia Disorder", "Comorbid Sleep Disturbance in Depression/Anxiety"],
        first_line_protocol="CBT-I (Stimulus Control, Sleep Restriction, Sleep Hygiene & Cognitive Restructuring)",
        keywords_tr=["uykusuzluk", "insomnia", "bdt-i", "uyaran kontrolü", "uyku kısıtlaması", "uyku hijyeni", "spielman"],
        keywords_en=["insomnia", "cbt-i", "stimulus control", "sleep restriction", "3p model", "perpetuating factors"],
        core_mechanisms=(
            "Spielman's 3P model distinguishes Predisposing, Precipitating, and Perpetuating factors (spending excessive time awake in bed, clock-watching, conditioned arousal). "
            "Stimulus control (Bootzin) re-associates the bed exclusively with sleep/intimacy (leaving bed after ~20 min awake), while sleep restriction consolidates sleep drive and reduces conditioned hyperarousal."
        ),
        distinct_from=(
            "First-line behavioral/cognitive insomnia protocol (superior long-term durability vs. hypnotics); distinct from sleep hygiene alone, which is insufficient as standalone treatment."
        ),
        common_misconceptions=(
            "Reducing CBT-I to generic 'sleep hygiene tips' (e.g., avoid caffeine) instead of active stimulus control and sleep-window restriction."
        ),
        distortions=["CLINICAL_EVIDENCE", "Catastrophizing", "Fortune Telling"],
    ),
    _make_card(
        card_id="dugas-gad-intolerance-of-uncertainty",
        theory_name="Dugas Cognitive Model of GAD & Intolerance of Uncertainty (IU)",
        primary_authors_year="Dugas, Gagnon, Ladouceur & Freeston (1998); Robichaud & Dugas",
        target_disorders=["Generalized Anxiety Disorder (GAD)", "Chronic Worry"],
        first_line_protocol="IU-Focused CBT (Uncertainty Exposure, Positive Beliefs About Worry & Problem Orientation)",
        keywords_tr=["yaygın kaygı", "yab", "belirsizliğe tahammülsüzlük", "endişe", "dugas", "kuruntu"],
        keywords_en=["generalized anxiety disorder", "gad", "intolerance of uncertainty", "worry", "dugas", "negative problem orientation"],
        core_mechanisms=(
            "Intolerance of Uncertainty (IU)—the dispositional fear of ambiguous or uncertain outcomes—drives 'what if...' worry chains, positive beliefs about worry ('worrying prepares me'), "
            "negative problem orientation, and cognitive avoidance. Treatment targets IU directly via behavioral uncertainty experiments and imaginal worry exposure."
        ),
        distinct_from=(
            "Targets core intolerance of uncertainty and worry-as-avoidance; distinct from Wells' Metacognitive Therapy (which targets Type 2 meta-worry/CAS) and Clark's panic model."
        ),
        common_misconceptions=(
            "Trying to reassure a GAD patient with certainty ('everything will be fine'), which inadvertently reinforces intolerance of uncertainty."
        ),
        distortions=["Fortune Telling", "Catastrophizing"],
    ),
    _make_card(
        card_id="wells-mct-metacognitive-therapy",
        theory_name="Wells Metacognitive Therapy (MCT) & Cognitive Attentional Syndrome (CAS)",
        primary_authors_year="Wells (1995, 2009); Wells & Matthews (1994) S-REF Model",
        target_disorders=["Generalized Anxiety Disorder", "Major Depression", "OCD", "PTSD"],
        first_line_protocol="Metacognitive Therapy (Detached Mindfulness, Attention Training & Challenging Meta-Beliefs)",
        keywords_tr=["üstbilişsel terapi", "metakognitif", "wells", "bilişsel dikkat sendromu", "ayrışmış farkındalık", "meta-endişe"],
        keywords_en=["metacognitive therapy", "mct", "wells", "cas", "cognitive attentional syndrome", "detached mindfulness", "meta-worry"],
        core_mechanisms=(
            "Psychopathology is maintained by the Cognitive Attentional Syndrome (CAS): perseverative worry/rumination, threat monitoring, and maladaptive thought-control strategies, "
            "driven by positive and negative metacognitive beliefs ('my worry is uncontrollable/dangerous'). MCT modifies meta-beliefs and practices detached mindfulness rather than debating thought content."
        ),
        distinct_from=(
            "Unlike Beck's standard CBT (which tests the content validity of automatic thoughts), MCT focuses on how one relates to and regulates thinking processes (meta-level)."
        ),
        common_misconceptions=(
            "Confusing MCT's 'detached mindfulness' (non-engagement with trigger thoughts) with thought suppression or traditional Socratic content-disputation."
        ),
        distortions=["CLINICAL_EVIDENCE", "Overgeneralization"],
    ),
    _make_card(
        card_id="watkins-rumination-focused-cbt",
        theory_name="Watkins Rumination-Focused CBT (RF-CBT): Abstract vs. Concrete Processing",
        primary_authors_year="Watkins et al. (2007, 2011, 2016)",
        target_disorders=["Major Depressive Disorder", "Residual Depression", "Depressive Rumination"],
        first_line_protocol="RF-CBT (Functional Analysis of Rumination, Concrete 'How' Processing & Experiential Imagery)",
        keywords_tr=["ruminasyon odaklı", "soyut düşünme", "somut düşünme", "watkins", "neden sorusu", "ruminasyon"],
        keywords_en=["rumination-focused cbt", "rf-cbt", "watkins", "abstract processing", "concrete processing", "why vs how"],
        core_mechanisms=(
            "Depressive rumination is an abstract, evaluative 'Why me / What does this mean about me?' processing mode that impairs problem-solving and maintains low mood. "
            "RF-CBT uses functional analysis to identify rumination triggers/avoidance functions and shifts the patient into concrete, action-oriented 'How can I take the next small step?' processing."
        ),
        distinct_from=(
            "Focuses on shifting processing mode (abstract -> concrete) and the habitual function of rumination; distinct from Beck's schema-content restructuring and Martell's pure BA."
        ),
        common_misconceptions=(
            "Analyzing 'why' a patient ruminates in abstract terms during session, which can inadvertently trigger more depressive rumination."
        ),
        distortions=["Overgeneralization", "Labeling", "All-or-Nothing Thinking"],
    ),
    _make_card(
        card_id="stanley-brown-safety-planning",
        theory_name="Stanley & Brown Safety Planning Intervention (SPI) for Suicide Prevention",
        primary_authors_year="Stanley & Brown (2012); PMC11697290",
        target_disorders=["Acute Suicidal Ideation", "Crisis Stabilization"],
        first_line_protocol="6-Step Collaborative Safety Plan (Warning Signs -> Coping -> Social/Professional Contacts -> Means Safety)",
        keywords_tr=["güvenlik planı", "intihar önleme", "kriz planı", "stanley brown", "uyarı işaretleri"],
        keywords_en=["safety planning intervention", "spi", "stanley brown", "suicide prevention", "means safety", "warning signs"],
        core_mechanisms=(
            "A brief, structured, collaboratively written 6-step crisis plan prioritized BEFORE a crisis escalates: (1) personal warning signs, (2) internal coping strategies, "
            "(3) social contacts/settings for distraction, (4) trusted people to ask for help, (5) professionals/emergency services (e.g., 112), and (6) restricting lethal means."
        ),
        distinct_from=(
            "Evidence-based collaborative Safety Planning Intervention (SPI); fundamentally distinct from discredited 'no-suicide contracts' which lack empirical support."
        ),
        common_misconceptions=(
            "Confusing SPI with passive 'no-harm contracts' or treating a chatbot as a substitute for live emergency/human crisis services."
        ),
        distortions=["CRISIS_SAFETY"],
    ),
    _make_card(
        card_id="icbt-guided-vs-unguided-efficacy",
        theory_name="Guided vs. Unguided Internet/Digital CBT (iCBT) & University Student Trials",
        primary_authors_year="Andersson & Cuijpers; PMC13006606; PMC9982642; PMC7655981",
        target_disorders=["Depression", "Anxiety", "University Student Stress"],
        first_line_protocol="Guided Digital/Internet CBT (Human or Structured Check-In Support)",
        keywords_tr=["internet tabanlı bdt", "dijital bdt", "rehberli bdt", "üniversite öğrencileri", "bırakma oranı"],
        keywords_en=["icbt", "internet-based cbt", "guided vs unguided", "university students", "dropout", "adherence"],
        core_mechanisms=(
            "Meta-analyses across university students and adults (PMC13006606, PMC9982642, PMC7655981) show internet-delivered CBT reduces anxiety, depression, and stress, "
            "with guided formats (brief human or structured accountability check-ins) achieving substantially higher adherence and larger effect sizes than unguided self-help."
        ),
        distinct_from=(
            "Outcome and adherence evidence for digital CBT delivery formats; distinct from inpatient or acute crisis care."
        ),
        common_misconceptions=(
            "Assuming purely unguided chatbots achieve the same completion rates and clinical durability as guided CBT."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
    _make_card(
        card_id="beck-downward-arrow-core-beliefs",
        theory_name="Beck Downward Arrow Technique & Core Beliefs (Helplessness / Unlovability / Worthlessness)",
        primary_authors_year="Beck (1979); Judith Beck (Cognitive Behavior Therapy: Basics and Beyond)",
        target_disorders=["Major Depression", "Chronic Anxiety", "Low Self-Esteem"],
        first_line_protocol="Downward Arrow Questioning -> Core Belief Worksheet & Behavioral Experiments",
        keywords_tr=["aşağı ok", "temel inanç", "çekirdek inanç", "çaresizlik", "sevilmeme", "değersizlik"],
        keywords_en=["downward arrow", "core belief", "intermediate belief", "helplessness", "unlovability", "worthlessness"],
        core_mechanisms=(
            "Automatic thoughts sit atop intermediate rules ('If I fail, I am worthless') and unconditional core beliefs clustered around Helplessness, Unlovability, and Worthlessness. "
            "The Downward Arrow ('If that thought were true, what would it mean about you?') uncovers the underlying schema so Socratic testing targets the root rather than surface worries."
        ),
        distinct_from=(
            "Targets deep core schemas beneath automatic thoughts; distinct from surface-level positive affirmations."
        ),
        common_misconceptions=(
            "Using Downward Arrow aggressively in high acute distress (>=8/10) before emotional stabilization."
        ),
        distortions=["All-or-Nothing Thinking", "Labeling", "Overgeneralization"],
    ),
    _make_card(
        card_id="bordin-1979-therapeutic-alliance",
        theory_name="Bordin (1979) Working Alliance (Goal, Task, Bond) & Digital Therapeutic Alliance",
        primary_authors_year="Bordin (1979); PMC13376847",
        target_disorders=["Psychotherapy Process", "Digital Mental Health Engagement"],
        first_line_protocol="Collaborative Goal Setting, Transparent Task Agreement & Warm Non-Sycophantic Attunement",
        keywords_tr=["terapötik ittifak", "çalışma ittifakı", "bordin", "hedef görev bağ", "dijital ittifak"],
        keywords_en=["working alliance", "therapeutic alliance", "bordin 1979", "goal task bond", "digital alliance"],
        core_mechanisms=(
            "Bordin conceptualized the working alliance as three interdependent components: mutual agreement on Goals, shared understanding of therapy Tasks, and an affective Bond of trust. "
            "Digital alliance research (PMC13376847) notes bots can support task clarity and responsiveness but cannot replace genuine human relational reciprocity."
        ),
        distinct_from=(
            "A transtheoretical process factor; distinct from sycophantic validation that agrees with maladaptive avoidance."
        ),
        common_misconceptions=(
            "Equating chatbot flattery/agreement (sycophancy) with a genuine therapeutic bond."
        ),
        distortions=["CLINICAL_EVIDENCE"],
    ),
]


_EXCLUDED_SECTION_KEYWORDS = (
    "method",
    "material",
    "participant",
    "sample",
    "procedure",
    "measure",
    "instrument",
    "statistical",
    "analytic",
    "data analysis",
    "data extraction",
    "search strategy",
    "eligibility",
    "risk of bias",
    "randomiz",
    "blinding",
    "protocol",
    "trial design",
    "ethic",
    "consent",
    "acknowledg",
    "conflict",
    "competing",
    "author",
    "funding",
    "abbreviation",
    "data availability",
    "supplementary",
    "reference",
    "appendix",
    "what this study adds",
    "transparency",
    "ai usage",
)

_ALLOWED_SECTION_KEYWORDS = (
    "abstract",
    "introduction",
    "background",
    "mechanism",
    "theor",
    "framework",
    "rationale",
    "result",
    "finding",
    "meta-analysis",
    "synthesis",
    "discussion",
    "limitation",
    "implication",
    "conclusion",
)


def _strip_noise_elements(el: ET.Element) -> str:
    """Extract clean prose from an XML element while removing tables, figures, formulas, and xref brackets."""
    # Deep copy not needed if we walk manually skipping noisy tags
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = node.tag.split("}")[-1].lower()
        if tag in {"table-wrap", "table", "fig", "disp-formula", "inline-formula", "ref-list", "fn-group"}:
            if node.tail:
                parts.append(node.tail)
            return
        if tag == "xref":
            # Skip citation/figure bracket noise like [13,14]
            if node.tail:
                parts.append(node.tail)
            return
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
        if node.tail:
            parts.append(node.tail)

    walk(el)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _sentence_chunk(text: str, max_chars: int = 850, min_chars: int = 160) -> list[str]:
    """Split text cleanly on sentence boundaries without cutting mid-sentence."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < min_chars:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"])", text)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(cur) + len(sent) + 1 <= max_chars:
            cur = f"{cur} {sent}".strip() if cur else sent
        else:
            if len(cur) >= min_chars:
                chunks.append(cur)
            cur = sent
    if len(cur) >= min_chars:
        chunks.append(cur)
    return chunks


def fetch_pmc_chunks() -> list[dict]:
    PMC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []

    for paper in PMC_PAPERS:
        pmcid = paper["pmcid"]
        source_type = paper["source_type"]
        xml_path = PMC_CACHE_DIR / f"PMC{pmcid}.xml"

        if not xml_path.exists():
            url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=PMC{pmcid}&retmode=xml"
            print(f"Downloading PMC{pmcid} from NCBI...")
            req = urllib.request.Request(url, headers={"User-Agent": "MindTraceCBT/2.0 (academic-rag)"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                xml_path.write_bytes(resp.read())
            time.sleep(0.4)

        root = ET.parse(xml_path).getroot()
        title_el = root.find(".//article-title")
        article_title = _strip_noise_elements(title_el) if title_el is not None else paper["citation"]

        sections: list[tuple[str, str]] = []
        abs_el = root.find(".//abstract")
        if abs_el is not None:
            abs_text = _strip_noise_elements(abs_el)
            if abs_text:
                sections.append(("Abstract", abs_text))

        for sec in root.findall(".//body//sec"):
            sec_title_el = sec.find("title")
            sec_title = _strip_noise_elements(sec_title_el) if sec_title_el is not None else "Section"
            low = sec_title.lower()
            if any(bad in low for bad in _EXCLUDED_SECTION_KEYWORDS):
                continue
            if not any(good in low for good in _ALLOWED_SECTION_KEYWORDS):
                continue
            # Only direct paragraphs of this section (avoid duplicating nested child <sec>s)
            para_texts = [_strip_noise_elements(p) for p in sec.findall("p")]
            sec_text = re.sub(r"\s+", " ", " ".join(t for t in para_texts if t)).strip()
            if len(sec_text) >= 180:
                sections.append((sec_title, sec_text))

        added = 0
        for sec_idx, (sec_name, sec_text) in enumerate(sections):
            for c_idx, chunk_text in enumerate(_sentence_chunk(sec_text, max_chars=850, min_chars=160)):
                chunks.append(
                    {
                        "id": f"pmc{pmcid}-s{sec_idx}-c{c_idx}",
                        "doc_id": f"pmc{pmcid}-s{sec_idx}-c{c_idx}",
                        "source_type": source_type,
                        "pmcid": f"PMC{pmcid}",
                        "title": article_title,
                        "source": f"{paper['citation']} — {sec_name}",
                        "technique": f"Peer-Reviewed Evidence ({source_type})",
                        "distortions": ["CLINICAL_EVIDENCE"],
                        "keywords_tr": [],
                        "keywords_en": [],
                        "target_disorders": [],
                        "theory_name": article_title,
                        "text": chunk_text,
                    }
                )
                added += 1
                if added >= 10:
                    break
            if added >= 10:
                break
        print(f"  Indexed {added} clean chunks from PMC{pmcid} ({source_type})")
    return chunks


def encode_onnx(texts: list[str], onnx_dir: Path) -> np.ndarray:
    tok = Tokenizer.from_file(str(onnx_dir / "tokenizer.json"))
    if hasattr(tok, "enable_padding"):
        tok.enable_padding(pad_id=1, pad_token="<pad>")
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=128)
    sess = ort.InferenceSession(str(onnx_dir / "model.onnx"), providers=["CPUExecutionProvider"])

    all_embs = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        encs = tok.encode_batch(batch)
        input_ids = np.array([e.ids[:128] for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask[:128] for e in encs], dtype=np.int64)
        hidden = sess.run(["last_hidden_state"], {"input_ids": input_ids, "attention_mask": attention_mask})[0]
        mask = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
        summed = np.sum(hidden * mask, axis=1)
        counts = np.clip(np.sum(mask, axis=1), a_min=1e-9, a_max=None)
        emb = summed / counts
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), a_min=1e-9, a_max=None)
        all_embs.append(emb.astype(np.float32))
    return np.vstack(all_embs)


def _chunk_embed_text(c: dict) -> str:
    if c.get("source_type") == "card":
        kw = " ".join(c.get("keywords_tr", []) + c.get("keywords_en", []))
        return f"{c.get('theory_name', '')} | {kw} | {c.get('text', '')}"
    return f"{c.get('title', '')} — {c.get('source', '')} — {c.get('text', '')}"


def main() -> None:
    if not (ONNX_DIR / "model.onnx").exists():
        raise FileNotFoundError("Run export_onnx_embedder.py first.")

    all_chunks = list(CORE_CLINICAL_CARDS) + fetch_pmc_chunks()
    texts = [_chunk_embed_text(c) for c in all_chunks]
    vectors = encode_onnx(texts, ONNX_DIR)

    RAG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAG_OUT_DIR / "clinical_kb.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    np.save(RAG_OUT_DIR / "clinical_kb_vectors.npy", vectors)
    print(
        f"Saved {len(all_chunks)} clinical RAG chunks "
        f"({len(CORE_CLINICAL_CARDS)} cards + {len(all_chunks) - len(CORE_CLINICAL_CARDS)} PMC chunks) "
        f"& vectors {vectors.shape} to {RAG_OUT_DIR}"
    )


if __name__ == "__main__":
    main()
