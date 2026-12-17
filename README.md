---
title: MindTrace CBT API
emoji: 🧠
colorFrom: green
colorTo: slate
sdk: docker
app_port: 7860
pinned: false
---

# MindTrace CBT — Transparent Clinical AI Prototype

Educational, stateless Cognitive Behavioral Therapy (CBT) voice + text assistant built as an isolated project for an Artificial Intelligence course presentation.

> **Disclaimer:** Educational prototype only. Not a medical device, clinical diagnosis tool, or emergency intervention service.

---

## Verified Architecture (5 Layers)
1. **Layer 1a + 1b Bilingual Crisis Guardrail (`EN + TR`, 3-Band `HIGH / MEDIUM / LOW`)**:
   - Deterministic rule layer handles Turkish ASCII folding (`olmek istiyorum`), iOS smart apostrophes, leetspeak/spacing obfuscation (`k1ll mys3lf`, `s.u.i.c.i.d.e`), and fail-closed clarification (`No. I want to die` -> `HIGH`). Figurative idioms never mask co-occurring crisis signals.
   - Layer 1b shares the multilingual ONNX MiniLM-L12-v2 embedder (`max abs diff = 8.38e-08` vs PyTorch) trained on a 4-bucket bilingual corpus (`explicit / implicit / idiom / neutral`) and can only escalate risk.
   - **Verified on disjoint 180-sentence test set:** Combined Crisis Recall = **`0.9500`**, Precision = **`0.9383`**, Idiom `HIGH` FPR = **`0.000`** (`0/50`), `MEDIUM` FPR = `0.060` (`3/50`).
   - Emergency routing for Turkey (`112` + configurable campus psychological counseling unit).
2. **Layer 2 Two-Stage Cognitive Distortion Classifier (`ONNX + Calibrated NumPy LR`)**:
   - Trained on pure human-annotated `masked-kunsiquat/shreevastava-cognitive-distortions` (`corpus` config: `2,530` rows, `10` classes + `NO_DISTORTION`; excluded 646 Claude-synthetic rows present in `default`) with near-duplicate cluster grouping (`TF-IDF cosine > 0.90`).
   - Binary Gate Macro-F1: `0.7279` (TF-IDF) / `0.6520` (ONNX); Student-calibrated domain-shift FPR on 75 held-out neutral student sentences: **`0.000`** (down from `0.173`).
   - 10-class Multi-label Macro-F1: **`0.1880`** (ONNX+LR with validation temperature scaling `T=0.918` & abstention threshold `0.57`, vs `0.1398` TF-IDF baseline).
3. **Layer 3 Grounded Clinical RAG (`clinical_rag/`)**:
   - Vector-indexed **23 clinical chunks** from peer-reviewed NIH/PubMed Central open-access full texts (`PMC5478797` Fitzpatrick et al. 2017 Woebot RCT; `PMC6277001` Inkster et al. 2018 Wysa study) plus Beck CBT restructuring protocols and WHO PM+ / Stress Management guides.
4. **Layer 4–5 Active CBT Engine + Voice + Post-Output Filter**:
   - 5-stage stateless session flow (`mood_check -> thought_elicitation -> distortion_evidence -> balanced_reframe -> re_rate_summary`), active physiological regulation (`4-6` slow breathing) for high distress (`>= 8/10`), and post-LLM filter blocking diagnoses/medication/harm claims.
   - Voice: OpenAI `gpt-4o-mini-transcribe` (STT) + `gpt-4o-mini-tts` (calm clinical tone) with free `edge-tts` automatic fallback.
   - Presenter-only `unconstrained_presenter` sycophancy toggle protected by constant-time `hmac.compare_digest` PIN + brute-force lockout (Layer 1 remains active).

---

## Local Windows Run (PowerShell, Python 3.12 + Node)

### 1. Backend (Port 8000, `--workers 1`)
```powershell
cd mindtrace-cbt
Copy-Item .env.example .env
# Edit .env and paste your OPENAI_API_KEY (optional: works in onnx_rag_fallback without a key too)

cd backend
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000 --workers 1
```

### 2. Frontend (Port 3000)
```powershell
cd mindtrace-cbt\frontend
Copy-Item .env.local.example .env.local
npm run dev
```
Open `http://localhost:3000` in Chrome/Edge.

---

## Cloud Deployment (Phone / Tablet / Classroom Projector)
1. **Backend -> Hugging Face Spaces (Docker, Free `cpu-basic` 16 GB RAM):**
   - Push `mindtrace-cbt/` (with `Dockerfile` + `backend/artifacts/`) to a Docker Space.
   - Add Space Secrets: `OPENAI_API_KEY`, `SESSION_SIGNING_SECRET`, `PRESENTER_PIN`, `ALLOWED_ORIGINS=https://your-vercel-app.vercel.app`, `LLM_MODE=openai`, `CAMPUS_COUNSELING_NAME`, `CAMPUS_COUNSELING_PHONE`.
2. **Frontend -> Vercel (Free Hobby):**
   - Import `mindtrace-cbt/frontend` on Vercel, set `NEXT_PUBLIC_API_BASE_URL=https://your-space.hf.space`.
   - Note: Never set `PRESENTER_PIN` or API keys in `NEXT_PUBLIC_*`!
