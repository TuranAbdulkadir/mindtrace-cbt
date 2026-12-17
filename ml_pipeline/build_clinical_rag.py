"""Build rich, grounded clinical RAG index from 7 peer-reviewed NIH/PubMed Central papers + Beck/WHO protocols.

Fetches full-text XML directly via NCBI E-Utilities for:
1. PMC5478797 — Fitzpatrick, Darcy & Vierhile (2017), JMIR Mental Health (Woebot RCT)
2. PMC6277001 — Inkster, Sarda & Subramanian (2018), JMIR mHealth uHealth (Wysa Study)
3. PMC10730549 — Li et al. (2023), npj Digital Medicine (AI Chatbot Meta-Analysis)
4. PMC4449800 — Braun et al. (2015), Behav Res Ther (Socratic Questioning & Depression Change)
5. PMC13376847 — JMIR Mental Health (2026) (Digital Therapeutic Alliance)
6. PMC13080544 — JAMA Network Open (2026) (Conversational AI Efficacy & Alliance)
7. PMC13094897 — J Educ Health Promot (2026) (Cognitive Distortions & Automatic Negative Thoughts)
Plus 12 structured Beck CBT, David Burns & WHO (PM+ / Doing What Matters) intervention cards.
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE_DIR = Path(__file__).resolve().parent
RAW_DOCS_DIR = BASE_DIR / "data" / "clinical_pmc"
ONNX_DIR = BASE_DIR / "artifacts" / "onnx_embedder"
RAG_OUT_DIR = BASE_DIR / "artifacts" / "clinical_rag"

PMC_PAPERS = [
    {
        "pmcid": "5478797",
        "citation": "Fitzpatrick, Darcy & Vierhile (2017) · JMIR Mental Health (Woebot RCT)",
    },
    {
        "pmcid": "6286427",
        "citation": "Inkster, Sarda & Subramanian (2018) · JMIR mHealth uHealth (Wysa Study)",
    },
    {
        "pmcid": "10730549",
        "citation": "Li et al. (2023) · npj Digital Medicine (AI Chatbot Meta-Analysis)",
    },
    {
        "pmcid": "4449800",
        "citation": "Braun et al. (2015) · Behaviour Research & Therapy (Socratic Questioning)",
    },
    {
        "pmcid": "13376847",
        "citation": "JMIR Mental Health (2026) · Digital Therapeutic Relationships",
    },
    {
        "pmcid": "13080544",
        "citation": "JAMA Network Open (2026) · Conversational AI & Therapeutic Alliance",
    },
    {
        "pmcid": "13094897",
        "citation": "J Educ Health Promot (2026) · Cognitive Distortions & Automatic Thoughts",
    },
    {
        "pmcid": "8793233",
        "citation": "PMC8793233 · Exposure Mechanisms: Habituation vs Expectancy Violation",
    },
    {
        "pmcid": "4163982",
        "citation": "PMC4163982 · Extinction, Avoidance & Safety Signals Attenuating Learning",
    },
    {
        "pmcid": "4508344",
        "citation": "Craske Lab (PMC4508344) · Exposure Extinction & Reinstatement Fear",
    },
    {
        "pmcid": "13746994",
        "citation": "PMC13746994 · Learning Mechanisms During Exposure Therapy RCT",
    },
    {
        "pmcid": "13166126",
        "citation": "PMC13166126 · Safety Behaviors & Post-Event Processing in Social Anxiety",
    },
    {
        "pmcid": "13785570",
        "citation": "PMC13785570 · Exposure Therapy Meta-Analysis for Social Anxiety",
    },
    {
        "pmcid": "12863314",
        "citation": "PMC12863314 · Emotion Regulation Therapy & Coping",
    },
    {
        "pmcid": "13855352",
        "citation": "PMC13855352 · Self-Compassion Training for Depression & Anxiety",
    },
    {
        "pmcid": "13787119",
        "citation": "PMC13787119 · CBT Chatbots Efficacy Meta-Analysis",
    },
    {
        "pmcid": "13522732",
        "citation": "PMC13522732 · Attachment & Autonomic Stress Regulation",
    },
    {
        "pmcid": "13441517",
        "citation": "PMC13441517 · Attachment & Mindfulness RCT (Insomnia & Emotion Regulation)",
    },
    {
        "pmcid": "13849795",
        "citation": "PMC13849795 · Mindfulness-Based Cognitive Therapy (MBCT)",
    },
    {
        "pmcid": "13639086",
        "citation": "PMC13639086 · Exposure & Response Prevention (ERP) in OCD",
    },
    {
        "pmcid": "13625471",
        "citation": "PMC13625471 · Emotion-Focused Therapy in Prolonged Grief",
    },
    {
        "pmcid": "13849618",
        "citation": "PMC13849618 · Insomnia, Problematic Digital Use & Depression",
    },
    {
        "pmcid": "12855471",
        "citation": "PMC12855471 · Rumination Change Following CBT in Major Depression",
    },
    {
        "pmcid": "13838702",
        "citation": "PMC13838702 · Cognitive Processing Therapy (CPT / BİT) for PTSD",
    },
    {
        "pmcid": "13675997",
        "citation": "PMC13675997 · Amygdala Neurofeedback & DBT for Borderline Personality Disorder",
    },
    {
        "pmcid": "13614472",
        "citation": "PMC13614472 · Conversational AI Agents in Dialectical Behavior Therapy (DBT)",
    },
    {
        "pmcid": "13752607",
        "citation": "PMC13752607 · ACT Psychological Flexibility & Academic Stress Trajectories",
    },
    {
        "pmcid": "13837983",
        "citation": "PMC13837983 · Effective Elements of Schema Therapy for Personality Disorders",
    },
    {
        "pmcid": "13690714",
        "citation": "PMC13690714 · Mentalization-Based Treatment (MBT) & Reflective Functioning",
    },
    {
        "pmcid": "13384990",
        "citation": "PMC13384990 · Interpersonal Psychotherapy (IPT) vs Antidepressants Meta-Analysis",
    },
    {
        "pmcid": "13788198",
        "citation": "PMC13788198 · Interoceptive Perturbation & Defensive Reactivity in Panic Disorder",
    },
    {
        "pmcid": "13446235",
        "citation": "PMC13446235 · Online vs In-Person CBT for Eating Disorders (CBT-E)",
    },
    {
        "pmcid": "12227033",
        "citation": "PMC12227033 · Digital Behavioral Activation (BA) Meta-Analysis",
    },
    {
        "pmcid": "13670996",
        "citation": "PMC13670996 · Metacognitive Therapy (MCT) for OCD Multisite RCT",
    },
    {
        "pmcid": "13452815",
        "citation": "PMC13452815 · Neuroimaging Predictors of CBT Outcome in OCD",
    },
]

CORE_CLINICAL_CARDS = [
    {
        "doc_id": "beck-decatastrophize",
        "source": "Beck, A. T. (1979) · Cognitive Therapy of Depression — Decatastrophizing",
        "technique": "Decatastrophizing & Realistic Probability Check",
        "distortions": ["CATASTROPHIZING", "FORTUNE_TELLING"],
        "text": (
            "When anxious predictions spiral into catastrophe, guide the person through three grounded questions: "
            "(1) What is the realistic worst-case scenario, not the cinematic fear? (2) What is the best-case outcome? "
            "(3) Most importantly, what is the most realistic outcome, and if things do go imperfectly, what concrete coping steps can they take?"
        ),
    },
    {
        "doc_id": "beck-evidence-testing",
        "source": "Beck CBT Clinical Protocol · Dysfunctional Thought Record (Evidence Testing)",
        "technique": "Socratic Evidence Examination",
        "distortions": ["MIND_READING", "EMOTIONAL_REASONING", "PERSONALIZATION"],
        "text": (
            "Help the user separate observable facts from stressed interpretations or mind-reading guesses. "
            "Ask what objective evidence actually supports the automatic thought, what evidence points against it, "
            "and whether feeling anxious is being mistaken for proof that danger or rejection is true (emotional reasoning)."
        ),
    },
    {
        "doc_id": "beck-cognitive-continuum",
        "source": "Beck & Burns CBT Protocol · Cognitive Continuum & Double Standard",
        "technique": "Cognitive Continuum (0–100%) & Self-Compassion Check",
        "distortions": ["ALL_OR_NOTHING", "LABELING", "SHOULD_STATEMENTS"],
        "text": (
            "Counter binary all-or-nothing labels ('total failure', 'stupid', 'should never struggle') by placing the event on a 0 to 100 percent continuum. "
            "Use the double-standard question: if a close friend made the exact same mistake or felt this tired, would you judge them this harshly—or how would you speak to them?"
        ),
    },
    {
        "doc_id": "beck-counter-example",
        "source": "Beck CBT Protocol · Breaking Overgeneralization & Mental Filter",
        "technique": "Counter-Evidence & Broader Context Search",
        "distortions": ["OVERGENERALIZATION", "MENTAL_FILTER"],
        "text": (
            "Challenge sweeping absolute qualifiers ('always', 'never', 'nothing works') and selective mental filtering by asking for one specific counter-example "
            "where the outcome was manageable or neutral. Highlight what positive or neutral details are currently being filtered out."
        ),
    },
    {
        "doc_id": "beck-reattribution",
        "source": "Beck CBT Clinical Protocol · Reattribution (Responsibility Pie)",
        "technique": "Reattribution & Alternative Factor Mapping",
        "distortions": ["PERSONALIZATION", "BLAME"],
        "text": (
            "When a person blames themselves entirely for an outcome outside their sole control (personalization), guide them to list all contributing factors "
            "(external circumstances, other people's choices, timing, fatigue) and assign realistic percentages instead of taking 100% of the blame."
        ),
    },
    {
        "doc_id": "burns-should-flexibility",
        "source": "Burns, D. (1980) · Feeling Good CBT Protocol — Modifying 'Should' Statements",
        "technique": "Preference Reframing (Replacing Rigid Rules)",
        "distortions": ["SHOULD_STATEMENTS"],
        "text": (
            "Rigid internal rules ('I must never feel anxious', 'I should always perform at 100%') generate unnecessary shame and paralysis. "
            "Invite the person to replace 'I must / I should' with a flexible preference ('I would prefer to feel calm, though feeling nervous before a presentation is human and workable')."
        ),
    },
    {
        "doc_id": "beck-behavioral-experiment",
        "source": "Beck CBT Protocol · Testing Predictions with a Mini Behavioral Experiment",
        "technique": "Behavioral Experiment Design",
        "distortions": ["FORTUNE_TELLING", "CATASTROPHIZING"],
        "text": (
            "Instead of arguing with a scary prediction purely in the abstract, turn it into a small testable hypothesis: "
            "ask what tiny low-stakes step the user can try today to gather real-world data on whether their feared outcome actually happens."
        ),
    },
    {
        "doc_id": "who-grounding-stress",
        "source": "WHO (2020) · Doing What Matters in Times of Stress — Grounding & Unhooking",
        "technique": "Sensory Grounding (5-4-3-2-1) & Slow Breathing",
        "distortions": ["HIGH_DISTRESS_REGULATION"],
        "text": (
            "When distress is acute (7/10 or higher), pause analytical questioning briefly and help the body settle first. "
            "WHO's Grounding technique invites the person to slow down breathing (inhale gently for 4 seconds, exhale slowly for 6 seconds), "
            "press both feet firmly onto the floor, and notice five things they can see and three sounds they can hear right now."
        ),
    },
    {
        "doc_id": "who-unhooking-thoughts",
        "source": "WHO (2020) · Doing What Matters in Times of Stress — Unhooking from Difficult Thoughts",
        "technique": "Cognitive Defusion ('I Notice I'm Having the Thought...')",
        "distortions": ["LABELING", "EMOTIONAL_REASONING"],
        "text": (
            "WHO's Unhooking method helps create gentle distance from painful self-labels: instead of fusing with 'I am a failure', "
            "notice and name the mental event: 'I notice my mind is telling me the story that I am a failure right now.'"
        ),
    },
    {
        "doc_id": "who-pm-plus-ba",
        "source": "WHO (2016) · Problem Management Plus (PM+) — Behavioral Activation ('Get Going, Keep Doing')",
        "technique": "Micro-Step Behavioral Activation",
        "distortions": ["LOW_MOTIVATION", "BEHAVIORAL_ACTIVATION"],
        "text": (
            "When low mood or overwhelm causes avoidance and paralysis, WHO PM+ recommends breaking the cycle of inactivity with one small, achievable 10-minute step today. "
            "Focus only on controllable parts of the problem rather than trying to fix the entire month at once, and reconnect with one supportive person."
        ),
    },
    {
        "doc_id": "who-pm-plus-problemsolving",
        "source": "WHO (2016) · Problem Management Plus (PM+) — Strategy 2: Managing Problems",
        "technique": "Structured Problem Solving (Controllable vs. Uncontrollable)",
        "distortions": ["PANIC", "OVERGENERALIZATION"],
        "text": (
            "WHO PM+ Strategy 2 distinguishes practical solvable problems from unchangeable worries. Choose one concrete problem, brainstorm 3 realistic small actions without judging them, "
            "pick the easiest doable action for the next 24 hours, and review what happened."
        ),
    },
    {
        "doc_id": "who-pm-plus-breathing",
        "source": "WHO (2016) · Problem Management Plus (PM+) — Strategy 1: Slow Breathing",
        "technique": "Diaphragmatic Slow Breathing Protocol",
        "distortions": ["HIGH_DISTRESS_REGULATION", "PANIC"],
        "text": (
            "In WHO PM+ Strategy 1, physical tension and panic are eased by slowing the respiratory cycle: "
            "place one hand on the abdomen, breathe in gently through the nose for 4 seconds, pause briefly, and exhale slowly for 6 seconds "
            "for 6–8 cycles before attempting cognitive problem-solving."
        ),
    },
    {
        "doc_id": "who-interpersonal-safety-boundaries",
        "source": "WHO PM+ Problem Solving & Clinical CBT Boundary Protocol — External Mistreatment / Bullying",
        "technique": "Reality Validation, Boundary Setting & Safe Support Mobilization",
        "distortions": ["EXTERNAL_MISTREATMENT"],
        "text": (
            "Objective peer bullying, verbal abuse, threats, or social exclusion are real external stressors—NOT cognitive distortions. "
            "Do not ask the victim to challenge whether the mistreatment is real. First validate that mistreatment is unacceptable and not their fault; "
            "then focus on practical safety boundaries, documenting incidents, distancing from unsafe dynamics, and reaching out to trusted allies, family, or campus counseling."
        ),
    },
    {
        "doc_id": "judith-beck-downward-arrow",
        "source": "Beck, J. S. (2020) · Cognitive Behavior Therapy: Basics and Beyond — Core Beliefs",
        "technique": "Downward Arrow & Core Belief Formulation (Helplessness / Unlovability / Worthlessness)",
        "distortions": ["LABELING", "OVERGENERALIZATION", "PERSONALIZATION"],
        "text": (
            "Beneath surface automatic thoughts often sit rigid core beliefs around helplessness ('I am incompetent'), unlovability ('I will always be rejected'), or worthlessness. "
            "Use the Downward Arrow gently ('If that thought were true, what would it say about you?') to uncover the underlying theme without shaming the client."
        ),
    },
    {
        "doc_id": "beck-cognitive-triad",
        "source": "Beck, A. T. (1979) · Cognitive Triad of Depression",
        "technique": "Triad Mapping (Self, World/Others, Future)",
        "distortions": ["FORTUNE_TELLING", "ALL_OR_NOTHING", "MENTAL_FILTER"],
        "text": (
            "Depressive schemas distort three domains simultaneously: negative view of the self ('I am defective'), the world/others ('people are unfair or rejecting'), "
            "and the future ('nothing will ever improve'). Gently separate which of the three domains is most active right now and test it against one grounded observation."
        ),
    },
    {
        "doc_id": "mi-oars-ambivalence",
        "source": "Miller & Rollnick · Motivational Interviewing (OARS Clinical Alliance)",
        "technique": "Reflective Listening & Exploring Ambivalence Without Lecturing",
        "distortions": ["LOW_MOTIVATION"],
        "text": (
            "When a person feels stuck, conflicted, or pressured by family/expectations, avoid giving unsolicited advice checklists. "
            "Use complex reflections to name the unspoken emotion or two-sided ambivalence ('Part of you wants approval, yet another part feels exhausted'), "
            "supporting autonomy and collaborative pacing."
        ),
    },
    {
        "doc_id": "attachment-relational-patterns",
        "source": "Bowlby & Ainsworth · Attachment Theory & Relational Triggers",
        "technique": "Relational Pattern & Emotional Need Attunement",
        "distortions": ["MIND_READING", "PERSONALIZATION"],
        "text": (
            "In romantic, friendship, or family conflicts, intense fear of abandonment or feeling unheard often activates early attachment strategies (protesting, withdrawing, or self-silencing). "
            "Help the client identify the core relational need underneath the argument—such as wanting reassurance, respect, or emotional safety—rather than debating surface details."
        ),
    },
    {
        "doc_id": "act-cognitive-defusion",
        "source": "Hayes et al. · Acceptance & Commitment Therapy (ACT) — Cognitive Defusion",
        "technique": "Defusion & Values-Anchored Next Step",
        "distortions": ["CATASTROPHIZING", "EMOTIONAL_REASONING"],
        "text": (
            "When arguing with a sticky thought fails, help the person step back from literal belief ('I notice I am having the thought that...') "
            "and reconnect with personal values: what kind of person or student do they want to be in this moment even while anxiety is present?"
        ),
    },
    {
        "doc_id": "neff-self-compassion",
        "source": "Neff, K. (2003) · Self-Compassion vs. Harsh Self-Criticism",
        "technique": "Common Humanity & Compassionate Reframing",
        "distortions": ["SHOULD_STATEMENTS", "LABELING"],
        "text": (
            "Perfectionistic 'should' rules amplify shame and freeze action. Invite the client to notice that struggle and imperfection are part of shared human experience, "
            "and ask how they would speak to a close friend carrying this exact exhaustion."
        ),
    },
    {
        "doc_id": "cbti-sleep-stress-anchoring",
        "source": "CBT-I & WHO Stress Management · Sleep & Physiological Anchoring",
        "technique": "Stimulus Control & Evening De-escalation",
        "distortions": ["HIGH_DISTRESS_REGULATION", "PANIC"],
        "text": (
            "Acute stress and rumination often peak late at night. Recommend separating the bed from anxious problem-solving (20-minute rule), "
            "anchoring wake-up time, and writing a brief 'worry parking' note before sleep instead of forcing immediate solutions."
        ),
    },
    {
        "doc_id": "apa-ethics-ai-therapy-limits",
        "source": "APA Ethical Principles & Digital Mental Health Safety Guidelines",
        "technique": "Clinical Transparency, Non-Diagnosis & Pseudo-Empathy Boundaries",
        "distortions": ["CLINICAL_EVIDENCE"],
        "text": (
            "AI conversational agents are adjunctive educational/self-reflection tools—not licensed therapists. Key clinical risks include sycophancy (agreeing with harmful avoidance), "
            "pseudo-empathy, hallucinated clinical claims, and missed suicidality. Safe systems enforce deterministic crisis escalation, abstention under uncertainty, and post-LLM output filtering."
        ),
    },
    {
        "doc_id": "rct-meta-synthesis-woebot-wysa-li",
        "source": "Clinical Evidence Synthesis · Fitzpatrick 2017, Inkster 2018 & Li et al. 2023",
        "technique": "Evidence-Based Effect Sizes, Dropout & Alliance Caveats",
        "distortions": ["CLINICAL_EVIDENCE"],
        "text": (
            "Fitzpatrick et al. (2017) found Woebot reduced PHQ-9 depressive symptoms over 2 weeks vs. an information-only control (d=0.44) in young adults. "
            "Inkster et al. (2018) observed higher mood gains among frequent Wysa users in a real-world observational sample (non-RCT). "
            "Li et al. (2023) meta-analysis reported small-to-moderate reductions in depression/anxiety across AI chatbots, while highlighting high dropout rates and the need for human oversight."
        ),
    },
    {
        "doc_id": "rogers-person-centered-core",
        "source": "Rogers, C. (1957) · Person-Centered Therapy — Necessary & Sufficient Conditions",
        "technique": "Empathic Attunement, Congruence & Unconditional Positive Regard",
        "distortions": ["CLINICAL_EVIDENCE"],
        "text": (
            "Carl Rogers proposed that therapeutic change depends on accurate empathic understanding, therapist congruence (genuineness), and unconditional positive regard. "
            "AI systems must avoid hollow flattery while still communicating warm non-judgmental presence before attempting cognitive restructuring."
        ),
    },
    {
        "doc_id": "ellis-rebt-abc-model",
        "source": "Ellis, A. · Rational Emotive Behavior Therapy (REBT) — ABCDE Model",
        "technique": "Separating Activating Event (A), Rigid Belief (B), and Consequence (C)",
        "distortions": ["SHOULD_STATEMENTS", "ALL_OR_NOTHING", "CATASTROPHIZING"],
        "text": (
            "In REBT, distress (C) stems less directly from external activating events (A) than from rigid 'must/should' beliefs and awfulizing demands (B). "
            "Disputing (D) helps replace absolute demands with flexible preferences while respecting the real difficulty of the situation."
        ),
    },
    {
        "doc_id": "seligman-learned-helplessness",
        "source": "Seligman & Abramson · Learned Helplessness & Attributional Style",
        "technique": "Reframing Internal-Stable-Global Attributions of Failure",
        "distortions": ["OVERGENERALIZATION", "PERSONALIZATION", "LABELING"],
        "text": (
            "Depressive helplessness grows when setbacks are explained as Internal ('it is purely my flaw'), Stable ('it will never change'), and Global ('it ruins everything'). "
            "CBT helps shift explanations toward Specific, Modifiable factors without denying disappointment."
        ),
    },
    {
        "doc_id": "young-schema-therapy",
        "source": "Young, J. · Schema Therapy — Early Maladaptive Schemas & Modes",
        "technique": "Recognizing Abandonment, Defectiveness & Unrelenting Standards Modes",
        "distortions": ["LABELING", "SHOULD_STATEMENTS", "PERSONALIZATION"],
        "text": (
            "Deeply entrenched emotional reactions—such as sudden shame, perfectionistic overcompensation, or fear of rejection—often reflect Early Maladaptive Schemas activated by present triggers. "
            "Help the client recognize the protective coping mode ('Punitive Critic' or 'Avoidant Protector') with curiosity rather than self-blame."
        ),
    },
    {
        "doc_id": "dbt-tipp-emotion-regulation",
        "source": "Linehan, M. · Dialectical Behavior Therapy (DBT) — TIPP & Opposite Action",
        "technique": "Distress Tolerance, Radical Acceptance & Opposite Action",
        "distortions": ["HIGH_DISTRESS_REGULATION", "PANIC", "EMOTIONAL_REASONING"],
        "text": (
            "When emotional arousal is overwhelming (7+/10), cognitive debate rarely lands until physiology settles. DBT recommends paced breathing (TIPP), "
            "non-judgmental naming of the emotion ('wave surfing'), and Opposite Action when avoidance or urges contradict long-term values."
        ),
    },
    {
        "doc_id": "clark-wells-social-anxiety",
        "source": "Clark & Wells (1995) & Wells et al. (1998) · Cognitive Model of Social Anxiety (SKB)",
        "technique": "Self-Focused Attention, Observer Perspective, Safety Behaviors, Post-Event Processing & Video Feedback",
        "distortions": ["MIND_READING", "FORTUNE_TELLING", "CATASTROPHIZING"],
        "text": (
            "In Clark & Wells (1995), self-focused attention redirects processing inward so internal somatic cues (blushing, trembling) are treated as proof of how one looks to others ('processing of the self as a social object'), blocking external disconfirming feedback. "
            "Wells et al. (1998) showed socially anxious individuals predominantly view anxious social images from an external observer perspective, which—combined with stored negative memories—reinforces distorted self-images. "
            "Safety behaviors consume attention and can elicit colder partner responses, while post-event processing replays the distorted image after the interaction and erases positive evidence. "
            "Targeted SKB interventions include external attention shifting and video feedback to confront the distorted mental image with objective camera footage."
        ),
    },
    {
        "doc_id": "frankl-meaning-coping",
        "source": "Frankl, V. · Logotherapy & Meaning-Centered Coping",
        "technique": "Existential Emptiness & Purpose-Driven Agency",
        "distortions": ["LOW_MOTIVATION"],
        "text": (
            "When a person reports existential emptiness, feeling stuck, or comparing their timeline to peers, questioning cognitive errors alone can feel cold. "
            "Explore personal values, small sources of meaning, and what remains worth caring about even amid uncertainty."
        ),
    },
    {
        "doc_id": "psychodynamic-defense-mechanisms-cbt",
        "source": "Comparative Psychotherapy · Psychodynamic Defenses vs. Beck CBT",
        "technique": "Conceptual Comparison (Insight / Transference vs. Structured Empiricism)",
        "distortions": ["CLINICAL_EVIDENCE"],
        "text": (
            "Psychodynamic therapy explores unconscious conflict, defense mechanisms (projection, rationalization, intellectualization), and transference, "
            "whereas Beck CBT focuses collaboratively on observable automatic thoughts, core beliefs, and behavioral experiments with strong RCT evidence for rapid symptom relief."
        ),
    },
    {
        "doc_id": "craske-inhibitory-learning-exposure",
        "source": "Craske, Treanor, Conway, Zbozinek & Vervliet (2014) · Maximizing Exposure Therapy: Inhibitory Learning Model",
        "technique": "Expectancy Violation, Safety Signal Removal & Non-Threat CS-NoUS Consolidation",
        "distortions": ["CATASTROPHIZING", "PANIC"],
        "text": (
            "Unlike Foa & Kozak's classical Emotional Processing Model (which focuses on within-session fear reduction/habituation), Craske's Inhibitory Learning Model holds that original threat associations (CS-US) are not erased—new non-threat inhibitory memory traces (CS-noUS) compete with them. "
            "Safety behaviors (carrying water, checking exit, keeping a phone ready) prevent maximum expectancy violation because survival is misattributed to the safety prop ('I survived only because I had my water bottle'), impairing long-term inhibitory consolidation and increasing fear renewal."
        ),
    },
    {
        "doc_id": "salkovskis-safety-behaviors-experiments",
        "source": "Salkovskis (1991) & Bennett-Levy · Safety-Seeking Behaviors & Behavioral Experiments",
        "technique": "Dropping Safety Props to Test Catastrophic Predictions Directly",
        "distortions": ["CATASTROPHIZING", "FORTUNE_TELLING", "PANIC"],
        "text": (
            "Safety behaviors preserve threat beliefs by blocking disconfirmation: a patient predicts fainting/loss of control unless they sit near an exit or sip water, and credits the behavior rather than discovering the feared catastrophe never occurs. "
            "A well-designed behavioral experiment pre-specifies the feared prediction (0-100%), eliminates the safety prop across varied contexts, and compares anticipated vs. actual outcome to consolidate expectancy violation."
        ),
    },
    {
        "doc_id": "bennett-levy-2004-behavioral-experiments",
        "source": "Bennett-Levy et al. (2004) · Oxford Guide to Behavioural Experiments in Cognitive Therapy",
        "technique": "Cold Verbal Cognition vs. Hot Experiential Belief Updating",
        "distortions": ["CATASTROPHIZING", "FORTUNE_TELLING", "EMOTIONAL_REASONING"],
        "text": (
            "Cognitive restructuring operates primarily through verbal-logical Socratic evidence testing, often shifting 'cold' intellectual endorsement ('I know logically I won't die') while leaving 'hot' emotional fear intact. "
            "Behavioral experiments follow an explicit 4-step empirical protocol: (1) Operationalize a falsifiable catastrophic prediction with 0-100% belief rating, (2) Design a test that drops safety behaviors, (3) Record objective observed outcome, and (4) Re-rate belief (0-100%) to update hot experiential schemas."
        ),
    },
    {
        "doc_id": "beck-emery-1985-anxiety",
        "source": "Beck & Emery (1985) · Anxiety Disorders and Phobias: A Cognitive Perspective",
        "technique": "Threat Overestimation vs. Coping Underestimation (vs. Beck 1979 Depression)",
        "distortions": ["CATASTROPHIZING", "PANIC"],
        "text": (
            "Whereas Beck et al. (1979) formulated depression around loss and the Cognitive Triad (negative schemas of self, world, and future), "
            "Beck & Emery (1985) formulated anxiety around perceived physical/social danger and systematic underestimation of coping resources. "
            "Note the strict distinction: the general Cognitive Model links Thought-Emotion-Behavior; Beck's Cognitive Triad specifically denotes negative self-world-future schemas."
        ),
    },
    {
        "doc_id": "ocd-intrusive-thoughts-erp-metacognitive",
        "source": "Salkovskis (1985/1999), Rachman (1997), Wegner (1987) & Foa (ERP) · OCD Intrusive Thoughts",
        "technique": "Why Content Restructuring Backfires -> Mental Compulsion, TAF, Ironic Suppression & ERP",
        "distortions": ["CLINICAL_EVIDENCE"],
        "text": (
            "In OCD, debating the content of ego-dystonic intrusive thoughts via logical evidence/reassurance often backfires because: "
            "(1) arguing with or disproving the thought itself functions as a covert mental compulsion / neutralization ritual that negatively reinforces obsession frequency; "
            "(2) Wegner's ironic process theory shows deliberate thought suppression/refutation increases rebound; "
            "(3) Rachman's Thought-Action Fusion (TAF) and Salkovskis's inflated responsibility turn logical reassurance into an endless demand for 100% certainty. "
            "First-line OCD treatment therefore prioritizes Exposure and Response Prevention (ERP) and Wells's metacognitive/detached mindfulness—targeting beliefs about thoughts and intolerance of uncertainty rather than debating thought content."
        ),
    },
    {
        "doc_id": "resick-schnicke-cpt-ptsd",
        "source": "Resick & Schnicke (1992, 1993) · Cognitive Processing Therapy (CPT / BİT) for PTSD",
        "technique": "Assimilation vs. Over-Accommodation vs. Accommodation; Manufactured vs. Natural Emotions",
        "distortions": ["PERSONALIZATION", "OVERGENERALIZATION", "ALL_OR_NOTHING"],
        "text": (
            "Resick & Schnicke (1992, 1993) (adapting Piaget to PTSD, distinct from Janoff-Bulman 1992 Shattered Assumptions) define three trauma-belief pathways (stuck points): "
            "(1) Assimilation: altering the meaning of the trauma to fit prior just-world/control beliefs ('It was my fault, I should have prevented it'), preserving an illusion of control rather than facing helplessness; "
            "(2) Over-accommodation: sweeping, rigid shifts across schemas ('Nowhere is safe, no one can be trusted') across 5 themes (Safety, Trust, Power/Control, Esteem, Intimacy); "
            "(3) Balanced Accommodation: updating beliefs flexibly with specific reality ('Bad unpredictable things happen and I could not control that event, yet not every person or place is dangerous'). "
            "CPT targets assimilation stuck points FIRST because self-blame generates secondary/manufactured emotions (guilt, shame) that block experiencing and extinguishing primary natural trauma emotions (grief, sadness, fear, justified anger)."
        ),
    },
    {
        "doc_id": "clark-1986-panic-interoceptive",
        "source": "Clark (1986) & Barlow · Cognitive Model of Panic Disorder & Interoceptive Conditioning",
        "technique": "Catastrophic Misinterpretation of Benign Somatic Cues & Interoceptive Exposure",
        "distortions": ["CATASTROPHIZING", "EMOTIONAL_REASONING"],
        "text": (
            "In Clark (1986), panic attacks escalate via catastrophic misinterpretation of normal bodily sensations (palpitations -> 'I am having a heart attack', dizziness -> 'I will faint/lose control'). "
            "Hypervigilance and safety behaviors (checking pulse, sitting near exits) block disconfirmation. Treatment uses interoceptive exposure (spinning, straw breathing, hyperventilation) paired with dropping safety props to extinguish conditioned fear of internal cues."
        ),
    },
    {
        "doc_id": "foa-kozak-emotional-processing-pe",
        "source": "Foa & Kozak (1986) · Emotional Processing Theory & Prolonged Exposure (PE)",
        "technique": "Fear Structure Activation & Corrective Safety Integration",
        "distortions": ["CATASTROPHIZING"],
        "text": (
            "Foa & Kozak (1986) propose pathological fear structures link stimulus, response, and threat meaning; Prolonged Exposure (PE) activates the fear structure via imaginal and in-vivo exposure so corrective safety information can be integrated."
        ),
    },
    {
        "doc_id": "shapiro-emdr-aip",
        "source": "Shapiro, F. (2001) · Eye Movement Desensitization and Reprocessing (EMDR) & AIP Model",
        "technique": "Adaptive Information Processing & Bilateral Dual-Attention Reconsolidation",
        "distortions": ["CATASTROPHIZING"],
        "text": (
            "Shapiro's Adaptive Information Processing (AIP) model holds that traumatic memories can remain maladaptively stored; EMDR pairs brief trauma memory activation with bilateral stimulation (dual attention) to facilitate adaptive memory reconsolidation."
        ),
    },
    {
        "doc_id": "linehan-dbt-biosocial-model",
        "source": "Linehan (1993) · Dialectical Behavior Therapy (DBT) Biosocial Model",
        "technique": "Emotional Vulnerability x Invalidating Environment -> Validation + Change Skills",
        "distortions": ["EMOTIONAL_REASONING", "ALL_OR_NOTHING"],
        "text": (
            "Linehan's biosocial model posits pervasive emotion dysregulation arises from a transaction between biological emotional vulnerability (high sensitivity, intense reactivity, slow return to baseline) and a chronic invalidating environment. "
            "DBT balances radical acceptance/validation with 4 skill modules: Core Mindfulness, Distress Tolerance (TIPP, STOP), Emotion Regulation (Opposite Action, ABC PLEASE), and Interpersonal Effectiveness (DEAR MAN)."
        ),
    },
    {
        "doc_id": "hayes-act-hexaflex-model",
        "source": "Hayes, Luoma, Bond, Masuda & Lillis (2006) · ACT Psychological Flexibility (Hexaflex)",
        "technique": "Experiential Avoidance & Cognitive Fusion vs. 6 Core Hexaflex Processes",
        "distortions": ["EMOTIONAL_REASONING", "CATASTROPHIZING"],
        "text": (
            "Acceptance & Commitment Therapy (ACT) targets psychological inflexibility driven by experiential avoidance and cognitive fusion (treating thoughts as literal truths). "
            "Rather than disputing thought truth/content, ACT builds psychological flexibility via 6 processes: Acceptance, Cognitive Defusion, Present-Moment Contact, Self-as-Context (observing self), Values, and Committed Action."
        ),
    },
    {
        "doc_id": "young-schema-therapy-modes",
        "source": "Young, Klosko & Weishaar (2003) · Schema Therapy (EMS, Coping Styles & Modes)",
        "technique": "Early Maladaptive Schemas, Overcompensation/Avoidance/Surrender & Limited Reparenting",
        "distortions": ["LABELING", "OVERGENERALIZATION", "PERSONALIZATION"],
        "text": (
            "Young's Schema Therapy addresses chronic characterological patterns when standard CBT stalls. Early Maladaptive Schemas (EMS; e.g., Abandonment, Defectiveness/Shame, Unrelenting Standards) are maintained via 3 coping styles: Surrender, Avoidance, or Overcompensation. "
            "Mode work maps active states (Vulnerable Child, Punitive/Demanding Critic, Detached Protector, Healthy Adult) using limited reparenting, imagery rescripting, and chairwork."
        ),
    },
    {
        "doc_id": "fonagy-bateman-mbt",
        "source": "Fonagy & Bateman · Mentalization-Based Treatment (MBT)",
        "technique": "Reflective Functioning & Pre-Mentalizing Modes (Psychic Equivalence / Teleological)",
        "distortions": ["MIND_READING", "PERSONALIZATION"],
        "text": (
            "Mentalization-Based Treatment (MBT, Fonagy & Bateman) strengthens reflective functioning—understanding behavior in terms of underlying mental states—especially when attachment stress triggers pre-mentalizing modes (psychic equivalence, teleological, pretend mode)."
        ),
    },
    {
        "doc_id": "vaillant-defense-hierarchy",
        "source": "Vaillant (1992) & Perry · Psychodynamic Defense Mechanisms Hierarchy",
        "technique": "Immature (Splitting/Projection), Neurotic (Repression/Rationalization) & Mature Defenses",
        "distortions": ["MIND_READING", "PERSONALIZATION"],
        "text": (
            "Vaillant's psychodynamic defense hierarchy distinguishes psychotic/immature defenses (splitting, projection, projective identification, acting out), neurotic defenses (repression, rationalization, intellectualization, reaction formation), and mature defenses (sublimation, humor, anticipation, suppression)."
        ),
    },
    {
        "doc_id": "wells-metacognitive-therapy-sref",
        "source": "Wells (2009) · Metacognitive Therapy (MCT) & S-REF Model",
        "technique": "Cognitive Attentional Syndrome (CAS), Metacognitive Beliefs & Detached Mindfulness",
        "distortions": ["OVERGENERALIZATION", "CATASTROPHIZING"],
        "text": (
            "In Wells's Self-Regulatory Executive Function (S-REF) model, psychopathology is maintained not by thought content itself but by the Cognitive Attentional Syndrome (CAS): perseverative worry/rumination, threat monitoring, and unhelpful control strategies, driven by positive ('worry prepares me') and negative ('my worry is uncontrollable') metacognitive beliefs. "
            "MCT uses Detached Mindfulness and Attention Training Technique (ATT) rather than content-level disputation."
        ),
    },
    {
        "doc_id": "martell-ba-trap-trac",
        "source": "Martell, Addis & Jacobson · Behavioral Activation (BA) Functional Analysis",
        "technique": "TRAP (Avoidance Loop) vs. TRAC (Alternative Coping) & Outside-In Change",
        "distortions": ["LOW_MOTIVATION", "BEHAVIORAL_ACTIVATION"],
        "text": (
            "Behavioral Activation views depressive inertia through functional context rather than purely internal deficits: a Trigger evokes depressed Response, leading to Avoidance Pattern (TRAP) that provides short-term relief but removes positive environmental reinforcement. "
            "BA breaks TRAP using TRAC (Trigger -> Response -> Alternative Coping) via scheduled value-aligned activity—acting from the outside-in without waiting for mood/motivation first."
        ),
    },
    {
        "doc_id": "klerman-weissman-ipt",
        "source": "Klerman & Weissman · Interpersonal Psychotherapy (IPT)",
        "technique": "4 IPT Relational Domains (Grief, Role Disputes, Role Transitions, Interpersonal Deficits)",
        "distortions": ["ALL_OR_NOTHING"],
        "text": (
            "Interpersonal Psychotherapy (IPT, Klerman & Weissman) treats depression by resolving current relational stressors across 4 defined problem domains: Grief, Role Disputes, Role Transitions, and Interpersonal Deficits."
        ),
    },
    {
        "doc_id": "fairburn-cbte-eating",
        "source": "Fairburn (2008) · Transdiagnostic CBT-E for Eating Disorders",
        "technique": "Over-Evaluation of Shape/Weight Control & Restraint-Binge Cycle",
        "distortions": ["ALL_OR_NOTHING", "SHOULD_STATEMENTS"],
        "text": (
            "Fairburn's CBT-E for eating disorders targets the core transdiagnostic maintaining mechanism: over-evaluation of shape, weight, and their control, which drives rigid dietary restraint and triggers rebound binge/compensatory cycles."
        ),
    },
    {
        "doc_id": "neurobiology-amygdala-pfc-hpa",
        "source": "Psychotherapy Neuroscience · Amygdala-PFC Top-Down Regulation & HPA Axis",
        "technique": "Bottom-Up Threat Reactivity vs. vmPFC Extinction & dlPFC Cognitive Reappraisal",
        "distortions": ["HIGH_DISTRESS_REGULATION", "PANIC"],
        "text": (
            "Chronic stress dysregulates the HPA axis (CRH -> ACTH -> cortisol) and heightens amygdala threat reactivity while impairing prefrontal top-down control. "
            "Cognitive reappraisal recruits dorsolateral prefrontal cortex (dlPFC) to dampen amygdala arousal, whereas exposure extinction depends on ventromedial prefrontal cortex (vmPFC) and hippocampal context-gating of amygdala output."
        ),
    },
]


def fetch_pmc_chunks() -> list[dict]:
    """Download real open-access full-text XML from NCBI PubMed Central and parse clinical paragraphs."""
    RAW_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    chunks: list[dict] = []
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        for paper in PMC_PAPERS:
            pmcid = paper["pmcid"]
            cache_xml = RAW_DOCS_DIR / f"PMC{pmcid}.xml"
            if cache_xml.exists() and cache_xml.stat().st_size > 5000:
                xml_text = cache_xml.read_text(encoding="utf-8", errors="ignore")
            else:
                url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
                print(f"Fetching open-access PMC{pmcid} from NCBI E-Utilities ...")
                resp = client.get(url)
                if resp.status_code != 200 or "<article" not in resp.text[:800]:
                    print(f"  WARNING: Skipping PMC{pmcid} (status={resp.status_code})")
                    continue
                xml_text = resp.text
                cache_xml.write_text(xml_text, encoding="utf-8")

            root = ET.fromstring(xml_text)
            added = 0

            # Include abstract first if concise & informative
            abs_paras = [re.sub(r"\s+", " ", "".join(p.itertext())).strip() for p in root.findall(".//abstract//p")]
            abs_text = " ".join(p for p in abs_paras if len(p) > 60)
            if len(abs_text) >= 180:
                chunks.append({
                    "doc_id": f"pmc{pmcid}_abs",
                    "source": f"{paper['citation']} — Abstract",
                    "technique": "Peer-Reviewed Clinical Evidence (PMC Open Access)",
                    "distortions": ["CLINICAL_EVIDENCE"],
                    "text": abs_text[:720],
                })
                added += 1

            for sec in root.findall(".//body//sec"):
                title_el = sec.find("title")
                sec_title = "".join(title_el.itertext()).strip() if title_el is not None else "Section"
                if any(
                    bad in sec_title.lower()
                    for bad in (
                        "acknowledg",
                        "conflict",
                        "competing interest",
                        "author contrib",
                        "funding",
                        "abbreviations",
                        "data availability",
                        "ethic",
                        "consent",
                        "supplementary",
                        "reference",
                        "appendix",
                    )
                ):
                    continue
                paras = [
                    re.sub(r"\s+", " ", "".join(p.itertext())).strip()
                    for p in sec.findall("p")
                ]
                for p_text in paras:
                    if len(p_text) < 200:
                        continue
                    chunks.append({
                        "doc_id": f"pmc{pmcid}_c{added+1}",
                        "source": f"{paper['citation']} — {sec_title[:65]}",
                        "technique": "Peer-Reviewed Clinical Evidence (PMC Open Access)",
                        "distortions": ["CLINICAL_EVIDENCE"],
                        "text": p_text[:720],
                    })
                    added += 1
                    if added >= 14:
                        break
                if added >= 14:
                    break
            print(f"  Indexed {added} chunks from PMC{pmcid}")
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


def main() -> None:
    if not (ONNX_DIR / "model.onnx").exists():
        raise FileNotFoundError("Run export_onnx_embedder.py first.")

    all_chunks = list(CORE_CLINICAL_CARDS) + fetch_pmc_chunks()
    texts = [f"{c['technique']} — {c['text']}" for c in all_chunks]
    vectors = encode_onnx(texts, ONNX_DIR)

    RAG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RAG_OUT_DIR / "clinical_kb.json", "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    np.save(RAG_OUT_DIR / "clinical_kb_vectors.npy", vectors)
    print(f"Saved {len(all_chunks)} clinical RAG chunks & vectors ({vectors.shape}) to {RAG_OUT_DIR}")


if __name__ == "__main__":
    main()
