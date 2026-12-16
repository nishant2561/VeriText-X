# VeriText-X

**Cross-Model Generalization for AI-Generated Text Detection Using Transformer-Based Representations and Explainable AI**

Phase 3 added a word TF-IDF + Logistic Regression baseline. Later phases added the earlier DistilBERT checkpoints, multi-generator research experiments, and explanations. The current production integration adds the separately trained L2R v3 final DistilBERT model as an additional selectable detector; existing model choices and research results remain available. Transformer weights are local and are not included in Git. Scores are uncalibrated model outputs, not probabilities or guaranteed confidence.

## Requirements

- Python 3.10 or newer
- Node.js 20 or newer and npm
- Windows PowerShell

## Install the project dependencies

Run from the project root. Python packages are installed into this project's `.venv`, not global Python.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
Set-Location frontend
npm install
Copy-Item .env.example .env.local
Set-Location ..
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate again. The frontend reads `VITE_API_BASE_URL` from `frontend/.env.local`; its default is `http://127.0.0.1:8000`.

## Dataset provenance and limits

This project uses **AH&AITD – Arslan’s Human and AI Text Database**, Figshare article 29144348, version 1: <https://doi.org/10.6084/m9.figshare.29144348.v1>. The record describes 11,580 texts: 5,790 human-written and 5,790 AI-generated. Human sources include Open Web Text, blogs, web text, Q&A, news, opinion statements, and research abstracts. AI source labels include ChatGPT, GPT-4, GPT-2/3/3.5, DaVinci, OPT-IML, Flan-T5, and paraphrase models. The dataset record labels the content `human-written` or `ai-generated`; this project maps these labels to `0` and `1` respectively. The paraphrase category therefore means machine-rewritten text is included in the positive class.

The Figshare record lists **CC BY 4.0**. Cite the dataset and retain attribution if you reuse it. Dataset record and licence: <https://figshare.com/articles/dataset/AH_AITD_Arslan_s_Human_and_AI_Text_Database/29144348> and <https://creativecommons.org/licenses/by/4.0/>. The raw workbook is not committed to the repository.

Limitations: human and AI examples come from different source categories, so source or topic style may be learned instead of authorship. There are no documented pair IDs in the workbook, and the GPT-4 label is only one held-out source category, not proof of generalization to every GPT-4 release or generator. The source labels are not model-version metadata. The dataset release describes the dataset as a benchmark, but these models are not reliable authorship detectors for consequential decisions. Their scores are not calibrated probabilities. Text over 10,000 characters is excluded during preparation to match the API limit.

## Download and prepare data

The scripts do not download data. Download the named file from the Figshare record, check the publisher-provided MD5, and only then prepare it. Run from the project root:

```powershell
New-Item -ItemType Directory -Force datasets\raw | Out-Null
Invoke-WebRequest -Uri 'https://ndownloader.figshare.com/files/54804839' -OutFile 'datasets\raw\ah_aitd_v1.xlsx'
$expected = '55F3D63B9C3FECFD9807FDD4B5473D3B'
$actual = (Get-FileHash -Algorithm MD5 'datasets\raw\ah_aitd_v1.xlsx').Hash
if ($actual -ne $expected) { throw "Dataset checksum did not match. Expected $expected, got $actual" }
```

Then create the cleaned CSV and a preparation manifest:

```powershell
.\.venv\Scripts\python.exe backend\scripts\prepare_dataset.py
```

Preparation verifies the workbook columns and known label names, normalizes Unicode and whitespace, removes exact repeated normalized text (and any conflicting-label duplicate group), and excludes empty or over-limit text. It writes only to the ignored `datasets\processed` directory. `preparation_manifest.json` records the resulting counts and source/label totals.

## Train and evaluate

Run from the project root after preparing the data:

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_baseline.py
```

The fixed random seed is 42. All `gpt-4` source examples are reserved for the final test set; they are not used for training or validation. Human examples are split into training, validation, and held-out test portions. Remaining AI source examples are split into training and validation. Exact normalized text hashes are checked for overlap between splits, and the run stops if overlap or held-out-generator leakage is detected. TF-IDF learns vocabulary and inverse-document frequencies from the training texts only. Validation data is reserved but is not used to fit the vectorizer or classifier. The script fits Logistic Regression, evaluates once on the held-out test set, and saves the splits under ignored `datasets\processed`.

The script writes the measured report to `backend\artifacts\baseline_metrics_v1.json`, and the fitted vectorizer and classifier to the two versioned `.joblib` files in `backend\artifacts`. It reports accuracy, AI-positive precision/recall/F1, ROC-AUC, test source counts, training time/hardware, and the confusion matrix (true labels as rows, predictions as columns; order human then AI). Running training again with the same data and dependency versions gives a fixed split and random seed.

## Phase 4: DistilBERT experiment

### Machine and download requirements

The original run used `distilbert/distilbert-base-uncased` at revision `959d503e255357cfddd5026befbca649f54b6bfd` (Apache-2.0). A later audit found that this revision did not contain the vocabulary files, which caused the failed experiment described below. The trainer is now pinned to corrected revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, whose repository contains `vocab.txt` and the full tokenizer files. The upstream safetensors weights are about 268 MB; tokenizer/config files are small. The CUDA PyTorch wheel and dependencies are the largest install and can require a few GB. Allow about 5 GB free for packages, Hugging Face cache, and the saved fine-tuned checkpoint. This machine has an RTX 3050 Laptop GPU with 4 GB VRAM and 12 logical processors. With batch size 1, gradient accumulation, gradient checkpointing, FP16 and max sequence length 256, the previous run took about 20 minutes; a corrected run may differ. The script checks CUDA at runtime and falls back to CPU if unavailable, which can take much longer.

Install the Windows CUDA 12.8 PyTorch wheel into the project virtual environment, then install the small optional Transformers dependencies. PyTorch's official index lists a Windows-compatible `2.11.0+cu128` wheel for this Python environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-transformer.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')"
```

The first training command downloads the pinned DistilBERT weights and tokenizer from Hugging Face. No other model is downloaded.

### Exact splits and training procedure

The scripts use the existing prepared files and do not create a new split: 7,863 training samples (3,595 human, 4,268 AI); 1,389 validation samples (635 human, 754 AI); and 1,802 held-out test samples (1,058 human, 744 AI). Every test AI sample has source label `gpt-4`; no GPT-4 source rows occur in train or validation. The workbook has no paired prompt IDs, so related topics may still cross splits. Exact normalized text overlap checks are repeated before final evaluation.

Training uses only `train.csv`. It selects by highest validation ROC-AUC (AI F1 breaks ties); constant-score or single-class epochs cannot be selected. It never opens `test.csv`. Settings: seed 42, three-epoch maximum, learning rate 2e-5, batch size 1, gradient accumulation 8, maximum 256 tokens, FP16 and gradient checkpointing when CUDA is available. The separate final evaluation compares both models on the exact same held-out rows.

Run from the project root after the dataset preparation step above. For the Phase 4 comparison, the defer flag creates the fixed splits and trains the baseline without scoring the test set:

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_baseline.py --defer-test-evaluation
.\.venv\Scripts\python.exe backend\scripts\train_transformer.py
.\.venv\Scripts\python.exe backend\scripts\evaluate_cross_model.py
```

The corrected weights and tokenizer are stored locally in `backend\artifacts\distilbert_v2` (ignored by Git). Configuration and each epoch's training loss, validation F1/AUC, score spread, and predicted class counts are saved in `backend\artifacts\distilbert_training_config_v2.json`. Final results are saved in `transformer_metrics_v2.json` and `cross_model_evaluation_v2.json`. The older v1 checkpoint and reports remain as a historical failed experiment; the API uses v2.

### Corrected experiment: GPT-4 source holdout (v2)

This is the measured result from the local run completed on 2026-10-11. Both models were evaluated on the same 1,802 test rows: 1,058 human-written and 744 GPT-4-labeled AI texts. GPT-4 was absent from training (7,863 rows) and validation (1,389 rows). Exact normalized-text overlap across each pair of splits was zero. Preparation removed 498 texts over the 10,000-character limit and 28 duplicate rows; no conflicting-label duplicate group was found.

| Test metric (AI is positive) | TF-IDF + Logistic Regression | DistilBERT |
| --- | ---: | ---: |
| Accuracy | 0.9079 | 0.7597 |
| Precision | 0.8247 | 0.6321 |
| Recall | 0.9866 | 1.0000 |
| F1 | 0.8984 | 0.7746 |
| ROC-AUC | 0.9890 | 0.9701 |
| Confusion matrix (true rows, predicted columns; human then AI) | `[[902, 156], [10, 734]]` | `[[625, 433], [0, 744]]` |

The corrected tokenizer and encoder both have 30,522 vocabulary entries. A probe phrase produced seven ordinary token IDs and zero unknown tokens. The selected checkpoint was epoch 2: validation ROC-AUC 0.9294 and AI F1 0.8341. Per-epoch diagnostics are in the v2 config. Training took 1,083.98 seconds (18 minutes 3.98 seconds) on an NVIDIA RTX 3050 Laptop GPU with 4 GB VRAM; the baseline fit took 11.54 seconds on CPU. On test, DistilBERT detected all 744 GPT-4 texts but mislabeled 433 of 1,058 human texts as AI. It has lower accuracy and AI F1 than the baseline, so this experiment does not show improvement over TF-IDF. ROC-AUC reflects ranking, while its default class decisions produce many false positives. Scores are raw, uncalibrated margins, not probabilities.

The prepared source labels were `chatgpt`, `davinci`, `flan_t5`, `gpt-3`, `gpt-3.5`, `gpt-4`, `gpt2`, `opt-iml`, and `paraphrase`; all except GPT-4 occur in the AI training/validation pool. There are no prompt-pair IDs or reliable model-version labels, and human/AI examples have different source mixes. Topic/style leakage and dataset-specific cues remain possible. This is a single-source holdout, not broad proof of cross-model generalization. Phase 5 added approximate Integrated Gradients token attribution for the corrected v2 checkpoint; its finite-step completeness difference is described in the XAI section below. The displayed score is only an uncalibrated raw margin.

### Historical v1 audit: invalid tokenizer experiment

Label mapping is consistent: dataset preparation maps human-written to `0` and AI-generated to `1`; training passes those integer labels to the two-class cross-entropy loss; saved config maps output 0 to `human_written` and output 1 to `ai_generated`; validation and evaluation use class 1 as AI-positive; API inference uses `argmax` and reports the AI-minus-human logit margin. The evaluation script uses continuous `logit[1] - logit[0]` scores for ROC-AUC, not predicted labels. Recomputing from the saved model gives ROC-AUC 0.5000 on both validation and test; softmax probability for class 1 also gives 0.5000.

The root cause was the v1 tokenizer snapshot. It had only five vocabulary entries (`[PAD]`, `[UNK]`, `[CLS]`, `[SEP]`, `[MASK]`), while DistilBERT expects 30,522. Ordinary words became `[UNK]` (token ID 1). On that checkpoint, all 1,389 validation rows were predicted AI: confusion matrix `[[0, 635], [0, 754]]`; every validation and test text received the same logits and margin. Validation AI F1 0.7037 was the mathematical result of predicting every row as AI (54.3% of validation), not evidence of discrimination. This experiment is invalid; do not interpret its test metrics as model performance. The v1 checkpoint remains on disk unchanged; the API now uses v2.

Class imbalance is modest: AI is 54.3% of training and validation, while it is 41.3% of test. That explains deceptively high v1 AI F1, but not constant logits. V2 addresses the tokenizer bug and selects by validation ROC-AUC with collapse checks. The held-out test has a different AI source and genre distribution; v2's false positives show remaining limitations. This is one source-holdout experiment, not proof of broad generalization.

The report files under `backend\artifacts` contain full precision metrics, per-epoch validation diagnostics, device details, split checks, and hashes. The large v2 weights are local and ignored by Git; copy `backend\artifacts\distilbert_v2` to run the transformer API after cloning.

## Run the API and frontend

### Final L2R v3 DistilBERT model

The dashboard includes **Final DistilBERT · all four known sources**. The API loads this local checkpoint once when it starts from `experiments\l2r_v3_final_distilbert_v1\artifacts\model`. The selected rule is AI-generated when the raw `AI logit - human logit` margin is at least `3.1534008979797363`; this validation-selected margin is not a probability. If these local model files are missing, the API stays available for health and report requests, while final-model detection returns HTTP 503.

The final model was trained on historical GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct text. Results for unseen generators and current versions are not established. It does not identify the exact generator. It uses the existing Integrated Gradients token attribution implementation where it runs; attribution is approximate, can be unavailable, and is not proof of why the author wrote the text.

Install the optional model dependencies into the project virtual environment if needed:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-transformer.txt
```

Run the backend from the project root (Terminal 1):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Run the frontend in a second PowerShell window (Terminal 2):

```powershell
Set-Location frontend
npm run dev
```

For a quick API check, use another PowerShell window after startup:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

To run all backend tests and create a frontend production build:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
Set-Location frontend
npm run build
```

The `/api/v1/final-model` research endpoint serves the saved test evaluation report. The `/api/v1/detect` endpoint accepts `model: "final_distilbert"`; it returns a signed raw margin, threshold, limitations, token explanation where available, and an explicitly unsupported source estimate. Existing detector values and endpoints remain available.

The final model is already trained; you do not need to run a training script to open the dashboard. Open two PowerShell terminals at the project root and use the commands above. The frontend is fixed to `http://127.0.0.1:5174`; its API URL defaults to `http://127.0.0.1:8000`. The API health endpoint is `http://127.0.0.1:8000/health`, and its interactive documentation is `http://127.0.0.1:8000/docs`. If the local model cannot load, detection returns an error instead of inventing a prediction.

The detection request may include `model: "baseline"` or `model: "transformer"`; omitting it keeps the baseline as the default. The response contains `predicted_label`, `model_id`, `score`, `score_type`, `score_description`, and a separate `explanation` object (which can explicitly say the explanation is unavailable). Positive score values favor `ai_generated`; the score is not a probability or confidence. If transformer dependencies or local trained artifacts are missing, the API returns HTTP 503 instead of substituting a fake result. The dashboard model selector follows the same rule.

## Phase 5: explanations (XAI)

Explanations are returned in a separate `explanation` object and do not alter predictions, score values, or evaluation reports. The dashboard displays the most influential feature/token entries and their direction. If a model cannot produce an explanation, it reports that explicitly while preserving the prediction.

For the TF-IDF + Logistic Regression baseline, the API uses the fitted vectorizer and classifier. For each active feature it calculates `TF-IDF value × learned Logistic Regression coefficient`. Positive values push the signed decision margin toward `ai_generated`; negative values push toward `human_written`. The panel shows the eight largest contributions by absolute value. Across all active features, their sum plus the fitted intercept reconstructs the linear decision margin (small floating-point differences are possible). This explains what the fitted model used in this input; it does not establish who wrote it.

For DistilBERT v2, the API uses Integrated Gradients implemented with the installed PyTorch and Transformers libraries; Captum is not required. It integrates gradients of the AI-minus-human logit margin from a zero-embedding reference over 32 sequential trapezoidal steps, then ranks token contributions by absolute value. It uses the local v2 checkpoint and at most 256 tokens, one input at a time, so it does not require retraining, another download, or a large attribution batch. Sequential steps bound activation memory, but transformer explanation adds noticeable compute time to each prediction. The response reports the completeness difference between summed token attributions and the model's score change from the reference; this difference is generally nonzero because the calculation is a finite-step approximation. One real-checkpoint sanity check had a 0.3335-logit-unit difference, which is only an example, not a general error bound. Integrated Gradients is an approximation and zero embeddings are only a mathematical reference, not a natural human-authored passage.

Both explanation types show model feature influence, not proof of authorship, intent, or plagiarism. The baseline reports exact contributions for its linear margin; transformer token attribution is an approximate explanation of one checkpoint's behavior. Neither score nor explanation is calibrated evidence about the true author.

## Run checks

Backend tests use tiny local fixtures and do not download the dataset:

```powershell
Set-Location backend
..\.venv\Scripts\python.exe -m pytest
Set-Location ..
```

Frontend production build:

```powershell
Set-Location frontend
npm run build
Set-Location ..
```

## Important files

- `backend/app/api/routes.py` defines health, prediction, and measured-metrics endpoints.
- `backend/app/schemas.py` validates the request size and defines the prediction response.
- `backend/app/ml/preprocessing.py` contains the same text cleanup used in preparation and prediction.
- `backend/app/ml/model.py` loads the versioned baseline artifacts, creates predictions, and calculates explanations from fitted TF-IDF values and Logistic Regression coefficients.
- `backend/app/ml/transformer_model.py` calculates optional Integrated Gradients attributions against the local DistilBERT v2 checkpoint; failed attribution returns an unavailable explanation without discarding the prediction.
- `backend/scripts/prepare_dataset.py` verifies and cleans the labelled workbook.
- `backend/scripts/train_baseline.py` creates leakage-checked splits, fits only on training data, and saves versioned outputs; Phase 4 uses its defer flag so held-out scoring happens after transformer selection.
- `backend/artifacts/baseline_training_config_v1.json` records baseline training details separately from final test metrics; the Phase 4 command defers test scoring until the shared comparison.
- `backend/scripts/train_transformer.py` fine-tunes one pinned DistilBERT checkpoint using training data and validation-only model selection; it does not read the test file.
- `backend/scripts/evaluate_cross_model.py` checks the final source split and compares both saved models on identical test rows after training.
- `backend/app/ml/transformer_model.py` loads the local fine-tuned DistilBERT model only once and performs truncated inference.
- `backend/requirements-transformer.txt` lists the optional Transformers dependencies; install PyTorch separately using the correct Windows CUDA command.
- `backend/artifacts/` contains the trained vectorizer, classifier, and actual metrics report.
- `backend/tests/` tests API behavior, input errors, preprocessing, model loading, and predictions without downloading data.
- `frontend/src/App.jsx` is the preserved responsive dashboard, now connected to real prediction and metrics API responses.
- `frontend/.env.example` documents the configurable backend URL.
- `datasets/README.md` records the source, licence, label meanings, download, and limitations.

## User-facing prediction dashboard upgrade

The dashboard now presents the existing binary Human-Written / AI-Generated prediction in plain English, with a percentage display and progress bar. The existing signed decision margin is still returned in `score`. The display percentage is the predicted class's Logistic Regression `predict_proba` output or DistilBERT softmax output. It is a model output only: neither output has been calibrated, so it is not the true chance of AI authorship, certainty, or proof. No mixed/uncertain class is inferred because the binary models were not trained for that class.

The existing Integrated Gradients and TF-IDF coefficient explanations remain separate from the prediction. The dashboard highlights matching feature words in the submitted text when they can be matched safely, lists feature directions, and explains the attribution limitation. Exact repeated 3–5 word sequences are shown as text statistics only; repetition is not used to decide authorship. Sentence counts are estimates based on punctuation and line breaks, and abbreviations can affect them.

### AI source analysis status

The endpoint includes an `source_analysis` status object so the UI can say `Unknown` without inventing a source. `available` is false, `status` is `unsupported`, and `estimated_scores` and `supported_categories` are empty. No AI-generator multi-class model has been trained and evaluated. The prepared data has source labels such as `chatgpt`, `gpt-4`, `gpt-3.5`, `davinci`, `gpt2`, `flan_t5`, `opt-iml`, and `paraphrase`, but those labels are not a validated source prediction system. Gemini, Claude, Copilot, Llama, and DeepSeek are not represented by labeled examples in this dataset. Binary AI detection remains separate.

### Dataset transparency endpoint

`GET /api/v1/dataset` reads the saved preparation manifest and cross-model evaluation report. It reports the AH&AITD source record and CC BY 4.0 attribution, prepared sample totals and label distribution, the fixed train/validation/test sizes and label counts, source labels present in the dataset, source-category coverage, exclusions, seed 42, the GPT-4 test holdout, and known leakage limitations. It does not derive or fabricate source-model test metrics.

The comparison panel shows the saved same-test-row results: TF-IDF accuracy 90.79%, precision 82.47%, recall 98.66%, F1 89.84%, and ROC-AUC 98.90%; DistilBERT v2 accuracy 75.97%, precision 63.21%, recall 100%, F1 77.46%, and ROC-AUC 97.01%. Recorded training time is shown separately. Per-text inference time was not recorded and is labelled not measured. These results are from one held-out GPT-4 source category and do not show broad cross-generator generalization.

### API response additions

`POST /api/v1/detect` keeps its existing predicted label, model ID, signed `score`, `score_type`, and `score_description`. It now also returns:

- `model_score`: normalized model output in the 0–1 range, plus the method and a warning that it is uncalibrated. The UI displays it as a percentage.
- `text_analysis`: word, character, estimated sentence, average sentence length, paragraph, and repeated exact phrase counts.
- `source_analysis`: explicit unsupported/Unknown status with no estimated source scores.
- `explanation`: the existing model-specific explanation, unchanged in meaning.

`GET /api/v1/dataset` is an additional read-only endpoint for the saved dataset and evaluation metadata. Existing `/health`, `/api/v1/metrics`, and `/api/v1/comparison` endpoints are preserved.

Copy Results copies a plain-text summary. Download Report opens the browser print dialog; choose **Save as PDF** to make a PDF. No PDF package is added.

## Upgrade verification

Run the project-local checks from the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -q
.\.venv\Scripts\python.exe -m pip check
npm --prefix frontend run build
```

## Separate multi-generator experiment (Phase 7)

This experiment adds a separate L2R dataset release with labeled examples from GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct plus human text. The saved AH&AITD/GPT-4 experiment and its report remain unchanged. Claude, Copilot, DeepSeek, Mistral, Perplexity, and current provider model releases do not have labeled examples in this experiment and are unsupported. The L2R source license is CC BY 3.0, and individual source domains have their own terms; only the 13 domains with clearly listed reuse terms documented in `datasets\README.md` are used.

### Download and prepare the dataset

From the project root in Windows PowerShell, download the repository snapshot at its recorded commit and check the archive hash before extracting it:

```powershell
New-Item -ItemType Directory -Force datasets\raw\l2r_v1 | Out-Null
$archive = 'datasets\raw\l2r_v1\l2r_data_commit.zip'
Invoke-WebRequest -Uri 'https://github.com/ranhli/l2r_data/archive/2e0f258faa442b26ff3d28aeddcb13323b6496e3.zip' -OutFile $archive
$expected = '9490D9015FE5C9A9D8374AF1782DAC1959115E8B2475BFF4CA4D6AF5CF0BB6F'
$actual = (Get-FileHash -Algorithm SHA256 $archive).Hash
if ($actual -ne $expected) { throw "L2R archive checksum mismatch: $actual" }
Expand-Archive -LiteralPath $archive -DestinationPath 'datasets\raw\l2r_v1' -Force
```

The archive expands to the exact folder name expected by the preparation script. Do not rename source labels or combine these rows with the old dataset's splits. The reproducible preparation command is:

```powershell
.\.venv\Scripts\python.exe backend\scripts\prepare_multigenerator.py
```

The script writes prepared CSV splits and a manifest under `datasets\processed\multigenerator_l2r_v3`. It uses fixed domain groups: 9 train, 2 validation, and 2 test domains. The test domains are LiteratureCreativeWriting and TechnicalWriting; exact and near-duplicate checks happen before splitting. It keeps all human training rows and deterministically downsamples AI rows evenly across the four generator labels to make training labels balanced. Validation and test rows remain untouched after the group split. Because generator and domain changes overlap in the test, leave-one-generator-out results also include domain shift. Full counts, labels, licenses, and limitations are in `datasets\README.md` and the preparation manifest.

### Train and evaluate

The classical models use the project's normal Python dependencies. DistilBERT requires the separately installed optional transformer dependencies and PyTorch. Use the project virtual environment, not global Python:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-transformer.txt
```

Then run from the project root:

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_multigenerator.py
.\.venv\Scripts\python.exe backend\scripts\calibrate_source_abstention.py
```

This fits TF-IDF + Logistic Regression, TF-IDF + Linear SVM, four leave-one-generator-out folds, a separate four-class source estimator, and DistilBERT using training rows only. It selects transformer checkpoints with validation data and opens the held-out test data only for final evaluation. Seed 42 and configuration are saved with `backend\artifacts\multigenerator_v3\metrics.json`. The script refuses to overwrite an existing report. Saved model files are local and ignored by Git; copy the artifact directory if moving this trained project to another computer. Interrupted pilots remain separately under `multigenerator_v1` (unbalanced training) and `multigenerator_v2` (ambiguous-license domain); neither has a final report and neither is used by the API. The original GPT-4 result is kept in `cross_model_evaluation_v2.json`.

The second command sets an `Unknown` cutoff for the optional source estimate. It chooses a raw score threshold using validation AI samples only, retaining the greatest validation coverage that reaches 85% correct source labels. It then measures coverage and selective accuracy on the held-out AI test rows. The raw class score is not a calibrated probability, and a new unsupported generator may still look like one of the four known families.

The completed v3 results, same-test comparison, per-source metrics, leave-one-generator-out results, dataset counts, hash, source-estimation coverage, and limitations are summarized in [`docs/multigenerator_evaluation_v3.md`](docs/multigenerator_evaluation_v3.md). Machine-readable results are in `backend\artifacts\multigenerator_v3\metrics.json` on the trained computer (artifact files are intentionally excluded from Git).

The completed training process hit a software error during result writing after checkpoint training had finished. The error was fixed and the saved checkpoints were evaluated with this recovery command, without retraining:

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_multigenerator.py --evaluate-only
```

The metrics file records that recovery and records the actual validation-selected DistilBERT checkpoint and epoch logs. Transformer wall-clock training times were not saved by the original process, so they remain unknown. Do not run the command again against an existing report; it refuses to overwrite completed results.

To run only the reproducible classical experiments while debugging or before installing PyTorch:

```powershell
.\.venv\Scripts\python.exe backend\scripts\train_multigenerator.py --skip-transformer
```

This produces a report explicitly marked `classical_models_only`; it does not claim a completed transformer experiment. Do not run both commands against the same artifact folder: the script intentionally will not overwrite its report. Back up the whole `multigenerator_v3` folder before starting a fresh versioned run.

### Select a trained model in the app

Start the backend and frontend using the commands in “Run the API and frontend.” In the dashboard detector menu, choose a model from the multi-generator group. The new `/api/v1/multigenerator` endpoint returns its separate evaluation report; `/api/v1/dataset` includes the second dataset's metadata. The existing `/api/v1/detect` endpoint accepts `multigen_logistic`, `multigen_svm`, or `multigen_transformer` as its `model` value. An absent artifact returns a clear HTTP 503 response. Score bars and source estimates are uncalibrated model outputs, not probabilities or authorship proof. The optional source estimator only compares its four labeled training classes; it cannot identify unsupported products or versions.
