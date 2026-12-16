# VeriText-X — Project Documentation

**Official Research Title:**  
*Cross-Model Generalization for AI-Generated Text Detection Using Transformer-Based Representations and Explainable AI*

**Application Name:** VeriText-X

---

## 1. Project Overview

VeriText-X is a web-based AI-generated text detection and explainability system built for academic research on cross-model generalization. It pairs a **React + Vite** dashboard with a **FastAPI** backend serving a fine-tuned **DistilBERT** production detector, **Integrated Gradients** token-level explanations, and preserved **TF-IDF + Logistic Regression** and **TF-IDF + Linear SVM** baseline comparisons.

### Key Capabilities
- **Binary AI Text Detection:** Classifies input text (up to 10,000 characters) as `Human-Written` or `AI-Generated` using the final DistilBERT production model (`veritext-l2r-v3-final-distilbert-v1`) with its validation-selected raw logit margin threshold (`3.1534009`).
- **No Fabricated Confidence:** Raw logit margins are uncalibrated model outputs; the production model explicitly sets `model_score.value = null` (`not_applicable`) rather than inventing probability percentages.
- **Explainable AI (Integrated Gradients):** Computes 32-step trapezoidal Integrated Gradients attributions from a zero-embedding reference over up to 256 WordPiece tokens, highlighting influential terms while stating clearly that attributions are not proof of authorship.
- **Cross-Model Generalization Evidence:** Preserves Leave-One-Generator-Out (LOGO) experiments across **GPT-3.5 Turbo**, **GPT-4o**, **Gemini 1.5 Pro**, and **Llama 3 70B Instruct**, plus the earlier **AH&AITD GPT-4 holdout** comparison.
- **PDF Report Export:** Allows exporting individual analysis results via browser print-to-PDF.

---

## 2. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React 18, Vite 5, Tailwind CSS |
| Backend API | Python, FastAPI, Uvicorn, Pydantic |
| Transformer & XAI | PyTorch (CUDA 12.8 / CPU), Hugging Face Transformers (`distilbert-base-uncased`), custom 32-step Integrated Gradients |
| Classical Baselines | scikit-learn (TF-IDF Vectorizer, Logistic Regression, LinearSVC) |
| Testing | pytest (37 unit & API tests), Vite production build |

---

## 3. Repository Structure

```text
VeriText-X/
├── backend/
│   ├── app/
│   │   ├── main.py                      # FastAPI entry point & lifespan preload
│   │   ├── schemas.py                   # Pydantic request/response schemas
│   │   ├── api/routes.py                # REST API endpoints
│   │   └── ml/
│   │       ├── final_production_model.py # Final DistilBERT loader & predictor
│   │       ├── transformer_model.py     # DistilBERT v2 & Integrated Gradients XAI
│   │       ├── model.py                 # TF-IDF + Logistic Regression baseline
│   │       ├── multigenerator_model.py  # L2R v3 classical & transformer loaders
│   │       ├── preprocessing.py         # Unicode & whitespace normalization
│   │       ├── source_analysis.py       # Explicit unsupported source status
│   │       └── text_analysis.py         # Word/sentence/repetition statistics
│   ├── artifacts/                       # Saved baseline, v2, and multigenerator_v3 models/metrics
│   ├── scripts/                         # Reproducible data prep, training & eval scripts
│   └── tests/                           # 37 automated backend tests
├── datasets/                            # AH&AITD v1 and L2R v3 raw/processed manifests & splits
├── docs/                                # Evaluation & audit markdown reports
├── experiments/                         # L2R v3 final DistilBERT, LOGO baselines & threshold validation
├── frontend/                            # React + Vite dashboard
└── deliverables/                        # Architecture diagram, docs, research paper & slides
```

---

## 4. Setup and Running Instructions (Windows PowerShell)

### Start the Backend API
```powershell
$env:PYTHONPATH = "backend"
C:\Users\ng516\Downloads\VeriText-X-Project\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

### Start the Frontend Dashboard
```powershell
Set-Location frontend
npm run dev
```

### Run Verification Checks
```powershell
C:\Users\ng516\Downloads\VeriText-X-Project\.venv\Scripts\python.exe -m pytest backend\tests -q
npm --prefix frontend run build
```

---

## 5. REST API Reference

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Service health status (`{"status": "ok", "service": "VeriText-X API"}`). |
| `/api/v1/detect` | `POST` | Runs binary detection (`default` / `final_distilbert`, or research models) and returns prediction, raw logit margin, threshold, limitations, text statistics, and Integrated Gradients explanation. |
| `/api/v1/final-model` | `GET` | Serves the saved one-time held-out evaluation report for `veritext-l2r-v3-final-distilbert-v1`. |
| `/api/v1/multigenerator` | `GET` | Serves the L2R v3 multi-generator and Leave-One-Generator-Out (LOGO) evaluation report. |
| `/api/v1/comparison` | `GET` | Serves the preserved AH&AITD GPT-4 holdout comparison (`cross_model_evaluation_v2.json`). |
| `/api/v1/metrics` | `GET` | Serves baseline or DistilBERT v2 metrics (`?model=baseline` or `transformer`). |
| `/api/v1/dataset` | `GET` | Serves dataset provenance, split counts, source coverage, and limitations. |

---

## 6. Model & Experimental Summary

- **Final Production Model (`veritext-l2r-v3-final-distilbert-v1`):**
  - Trained on 3,454 balanced rows (1,727 human, 1,727 AI across 4 generators) from 9 domains; validated on 1,180 rows (2 domains); tested once on 1,929 rows (2 held-out domains: LiteratureCreativeWriting, TechnicalWriting).
  - Decision rule: `AI-Generated` if `logit[1] - logit[0] >= 3.1534008979797363`.
  - Test performance: **82.84% Accuracy**, **95.94% AI Precision**, **81.83% AI Recall**, **88.32% AI F1**, **92.72% ROC-AUC**, **13.28% Human FPR**.
- **Leave-One-Generator-Out (LOGO) Threshold-Validated DistilBERT Results (Unseen Generator + Domain Shift):**
  - Held-out **GPT-3.5 Turbo**: F1 **87.08%**, ROC-AUC **93.78%**, Human FPR **15.04%**
  - Held-out **GPT-4o**: F1 **80.16%**, ROC-AUC **89.78%**, Human FPR **12.53%**
  - Held-out **Gemini 1.5 Pro**: F1 **84.57%**, ROC-AUC **94.18%**, Human FPR **14.54%**
  - Held-out **Llama 3 70B Instruct**: F1 **85.68%**, ROC-AUC **94.20%**, Human FPR **10.78%**
- **Known Limitations:**
  - Unsupported generators (Claude, Copilot, DeepSeek, Mistral, Perplexity, and newer model releases) have no labeled training or test examples.
  - Domain shift and generator shift are coupled in the L2R v3 test split; no prompt-level pairing IDs exist.
  - Maximum sequence length is 256 tokens; longer texts are truncated during transformer inference and Integrated Gradients attribution.
  - Neither raw scores nor token attributions prove human or AI authorship.
