# VeriText-X Phase 6: final validation and research audit

Audit date: 2026-10-11

## Scope and preservation

This audit did not retrain either model or modify any dataset split or evaluation report. The TF-IDF baseline, corrected DistilBERT v2 checkpoint, and v2 comparison artifacts remain in place. The invalid v1 transformer experiment remains a historical record.

## Automated checks

| Check | Result |
| --- | --- |
| Backend pytest suite | 20 passed; 9 upstream deprecation warnings |
| Python dependency consistency (`pip check`) | Passed: no broken requirements |
| Frontend production build | Passed: Vite built 31 modules |
| Whitespace check (`git diff --check`) | Passed |
| Live-model API smoke test | Passed for baseline and transformer; both returned HTTP 200 and available explanations |
| API metrics vs saved reports | Exact JSON matches for baseline and transformer |

The tests cover empty and oversized input, missing artifacts, explanation-unavailable responses, local CORS origins, model loading contracts, and baseline contribution math. The test runner must run outside the restricted sandbox in this environment because the first FastAPI TestClient request stalls inside it.

## Browser workflow

The requested real-browser workflow was not completed. The Windows computer-use helper stopped before opening or interacting with Chrome because it could not determine the current browser URL with enough confidence. No browser-based prediction or visual check is claimed. Frontend behavior was instead checked by reviewing the React flow, building production assets, exercising API routes, and adding a CORS test.

The code review found and fixed two model-selection edge cases: a late response from the previously selected model could overwrite a newer selection, and metrics for the previous model could briefly remain visible during a selection change. Requests are now invalidated on model or text changes, and metrics clear while the new model report loads. The development server selected port 5174 because 5173 was occupied; the default backend CORS allowlist and test now include both local Vite ports 5173 and 5174. The dashboard explicitly describes prediction scores as uncalibrated margins, not probabilities or confidence values.

Backend-unavailable behavior in the browser was not exercised because browser automation stopped. Source inspection confirms the fetch error path marks the API offline and shows an error; this remains unverified as a real browser interaction.

## Held-out GPT-4 experiment audit

Dataset: AH&AITD, Figshare article 29144348, v1. Label mapping is `0 = human-written`, `1 = AI-generated`. The preparation script, model configs, evaluation code, API inference mapping, and saved confusion matrix use that order.

| Split | Rows | Human (0) | AI (1) | GPT-4 AI rows |
| --- | ---: | ---: | ---: | ---: |
| Train | 7,863 | 3,595 | 4,268 | 0 |
| Validation | 1,389 | 635 | 754 | 0 |
| Test | 1,802 | 1,058 | 744 | 744 |

The actual held-out CSV SHA-256 is `bb51a9c373eaf4b518605b107a7b9f727ee6e54c71631fd83e42c13e943e92e0`, matching the v2 report. Exact normalized-text overlap was zero for train/validation, train/test, and validation/test. The models were evaluated on the same held-out rows, as recorded by `same_test_rows_for_both_models: true`.

| AI-positive test metric | TF-IDF + Logistic Regression | DistilBERT v2 |
| --- | ---: | ---: |
| Accuracy | 0.907880 | 0.759711 |
| Precision | 0.824719 | 0.632116 |
| Recall | 0.986559 | 1.000000 |
| F1 | 0.898409 | 0.774597 |
| ROC-AUC | 0.988958 | 0.970095 |
| Confusion matrix (true rows, predicted columns; human then AI) | `[[902, 156], [10, 734]]` | `[[625, 433], [0, 744]]` |

This is one held-out source-category experiment. It does not establish generalization to all unseen AI generators or model versions. Human and AI source distributions differ, there are no documented paired-prompt identifiers, and `gpt-4` is a broad dataset label rather than a precise model-version identifier. DistilBERT v2 has lower accuracy, precision, F1, and ROC-AUC than the baseline on this split; no improvement claim is supported.

## Explanation audit

The baseline explanation uses the real fitted vectorizer values and Logistic Regression coefficients. For active feature j, contribution is `TF-IDF_j × coefficient_j`; all contributions plus the intercept reconstruct the signed linear decision margin, while the dashboard displays only the eight largest by absolute value.

The transformer explanation uses Integrated Gradients against the actual local v2 checkpoint. It integrates the AI-minus-human logit margin from a zero-embedding reference over 32 sequential trapezoidal steps and displays the ten largest token attributions. A real-checkpoint sanity check returned a 0.3335-logit-unit completeness difference. This nonzero residual reflects finite-step approximation; it is reported per explanation and is not a general error bound. Attribution describes model behavior, not authorship proof.

API scores are signed raw Logistic Regression decision margins or transformer logit margins. They are not calibrated probabilities. The API's `score_description` says so, and the dashboard now shows that text under the decision margin.

## Security, dependency, reproducibility, and deployment notes

- Read-only `npm audit` reported **9 vulnerabilities: 6 high and 3 moderate**, with no critical findings. Direct affected development dependencies are Vite 5.4.21 (high) and Tailwind CSS 3.4.19 (high); transitive findings include `braces`, `chokidar`, `fast-glob`, `micromatch`, `postcss-nested`, `postcss-selector-parser`, and `esbuild`. Reported fixes move Vite to 8.x and Tailwind to 4.x, both major upgrades. No dependency upgrades were applied because those migrations may affect the current toolchain and dashboard; evaluate them in a separate change. Relevant advisories: [Vite path traversal](https://github.com/advisories/GHSA-4w7w-66w2-5vf9), [Vite Windows path handling](https://github.com/advisories/GHSA-fx2h-pf6j-xcff), [Vite launch-editor UNC path handling](https://github.com/advisories/GHSA-v6wh-96g9-6wx3), [esbuild dev server requests](https://github.com/advisories/GHSA-67mh-4wv8-2f99), [braces stack exhaustion](https://github.com/advisories/GHSA-vfj7-8cjw-p6xm), and [PostCSS selector parsing](https://github.com/advisories/GHSA-rj75-hqrm-r3gf).
- `pip check` confirms installed Python package requirements are consistent; it is not a vulnerability scan. No Python advisory scanner was run. Python requirements use version ranges and do not provide a complete lockfile; the experiment config records key training-library versions and data hashes.
- The frontend has `package-lock.json`, but its manifest also uses ranges. The transformer artifact is ignored by Git and must be copied or retrained when setting up another machine. The dataset download and checksum procedure is documented in the README.
- The app is a local research prototype. The API has no user authentication, rate limiting, or production HTTPS setup. Keep it bound to localhost for development; do not expose it as a public service without a deployment security review. CORS is restricted to configured local origins and is not an authentication mechanism.
- Source/style differences and lack of prompt grouping remain research-validity risks; zero exact duplicates do not rule out semantic overlap or topic leakage.

## Windows PowerShell run commands

Open two PowerShell terminals at the repository root.

Backend terminal:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Frontend terminal:

```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1
```

Open the Vite URL printed in the frontend terminal. The backend's default CORS list permits localhost Vite ports 5173 and 5174. If Vite selects another port, add that exact local origin to `BACKEND_CORS_ORIGINS` before starting the backend.

Run checks from the repository root:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m pytest -vv
..\.venv\Scripts\python.exe -m pip check
Set-Location ..\frontend
npm run build
Set-Location ..
git diff --check
```
