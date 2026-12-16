# Multi-generator experiment v3

## Dataset and scope

The added corpus is Learning to Rewrite (L2R), released with the ACL 2025 paper ([paper](https://aclanthology.org/2025.acl-long.322/), [repository](https://github.com/ranhli/l2r_data)). The repository license is CC BY 3.0 ([license text](https://raw.githubusercontent.com/ranhli/l2r_data/main/LICENSE.txt)); the original domains have their own terms. We included 13 domains whose reuse terms are clearly listed and excluded AcademicResearch because its license is described only as “various CC licenses” without per-row license information. The exact source commit, archive checksum, domain list, and preparation decisions are in `datasets/README.md` and the local preparation manifest.

The labeled AI sources are GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct. Claude, Copilot, DeepSeek, Mistral, Perplexity, and current releases are unsupported. The binary label mapping is 0 = human-written and 1 = AI-generated. Source estimation is a separate AI-only task.

The deterministic split holds out whole domains: 9 train domains, 2 validation domains, and 2 test domains. There are 3,454 train rows (1,727 human and 1,727 AI), 1,180 validation rows (198 human, 982 AI), and 1,929 test rows (399 human, 1,530 AI). Duplicate processing removed 815 exact duplicate rows, one conflicting exact-text group, 14 near-duplicate groups (29 rows). AI training rows were downsampled evenly across the four sources with seed 42; validation and test rows were not downsampled. Test CSV SHA-256: `7e08739af41a671af1c5a9cb376be92953754c835707d43454038d3739d48ce9`.

## Same-test comparison

All binary models below were evaluated on the same 1,929 rows. AI is the positive class; confusion matrices use `[[true human predicted human, true human predicted AI], [true AI predicted human, true AI predicted AI]]`. ROC-AUC uses continuous model scores.

| Model | Accuracy | AI precision | AI recall | AI F1 | ROC-AUC | False positive rate | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| TF-IDF + Logistic Regression | 0.8056 | 0.9419 | 0.8046 | 0.8678 | 0.8881 | 0.1905 | `[[323, 76], [299, 1231]]` |
| TF-IDF + Linear SVM | 0.7952 | 0.9573 | 0.7765 | 0.8575 | 0.9003 | 0.1328 | `[[346, 53], [342, 1188]]` |
| DistilBERT | 0.9041 | 0.9059 | 0.9810 | 0.9420 | 0.9496 | 0.3910 | `[[243, 156], [29, 1501]]` |

DistilBERT has the highest overall accuracy, F1, and ROC-AUC here, while it also incorrectly flags 156 of 399 human texts (39.1%). The Logistic Regression model has the best precision, and the SVM has the lowest false-positive rate. These tradeoffs do not establish that one model is universally better.

Per-source held-out test results for the final binary models:

| AI source | Rows | Logistic F1 / AUC | SVM F1 / AUC | DistilBERT F1 / AUC |
|---|---:|---:|---:|---:|
| GPT-3.5 Turbo | 798* | 0.7898 / 0.8813 | 0.8183 / 0.9062 | 0.8291 / 0.9538 |
| GPT-4o | 799* | 0.7732 / 0.8525 | 0.7538 / 0.8648 | 0.8208 / 0.9275 |
| Gemini 1.5 Pro | 730* | 0.8726 / 0.9639 | 0.8805 / 0.9622 | 0.8049 / 0.9702 |
| Llama 3 70B Instruct | 799* | 0.7826 / 0.8676 | 0.7952 / 0.8786 | 0.8282 / 0.9504 |

*The per-generator report count includes the 399 human samples evaluated alongside each AI source; the source-specific AI counts are 399, 400, 331, and 400 respectively.

The exact values and confusion matrices are in `backend/artifacts/multigenerator_v3/metrics.json` (local, ignored model output). The prior AH&AITD GPT-4 experiment remains separate and unchanged.

## Leave-one-generator-out evaluation

For each fold, all AI rows from one named source were excluded from both training and validation. The reported unseen-generator test subset contains human texts and that held-out source; the known-generator subset contains human texts and other AI sources. The test domains are also held out, so generator and domain shifts are combined and cannot be attributed separately.

| Held-out source | Logistic unseen F1 / AUC | SVM unseen F1 / AUC | DistilBERT unseen F1 / AUC |
|---|---:|---:|---:|
| GPT-3.5 Turbo | 0.7461 / 0.8322 | 0.7728 / 0.8701 | 0.8162 / 0.9371 |
| GPT-4o | 0.7523 / 0.8288 | 0.7328 / 0.8406 | 0.7892 / 0.8992 |
| Gemini 1.5 Pro | 0.8298 / 0.9418 | 0.8182 / 0.9376 | 0.8105 / 0.9457 |
| Llama 3 70B Instruct | 0.7343 / 0.8505 | 0.7038 / 0.8629 | 0.8527 / 0.9488 |

This is evidence from four historical model families in one corpus, not proof of generalization to all unseen generators, versions, or products.

## Optional source estimate

The source classifier is trained only on AI examples from the four labeled source classes. It achieved test top-1 accuracy 0.3817 and macro-F1 0.3433 over 1,530 AI rows. Its validation-only abstention threshold was selected to target at least 85% accuracy among accepted guesses. It accepted only 15 test rows (0.98% coverage), with selective accuracy 0.7333; it returned Unknown for 1,515 rows. This makes Unknown the usual result. Its raw scores are not calibrated probabilities, and it cannot recognize a truly unsupported source reliably.

## Training and reproducibility notes

The classical models use word/character TF-IDF features and seed 42. DistilBERT uses `distilbert-base-uncased` with the pinned tokenizer revision, three epochs maximum, learning rate `2e-5`, maximum length 256, batch size 1, gradient accumulation 8, and validation ROC-AUC checkpoint selection. Collapsed score/one-class checkpoints are rejected. The final and four fold model artifacts are local and ignored by Git.

The first training process completed model fitting but stopped at post-training evaluation because a Python variable shadowed the score function. The defect was fixed and an evaluation-only recovery loaded the existing selected checkpoints; no model retraining occurred during recovery. Actual per-epoch diagnostics were retained. The original process did not persist wall-clock transformer training durations, so training time is unknown and is not reported. The held-out test file was not modified; the final evaluation used its recorded SHA-256 above.

The project uses one dataset with different human and AI source distributions, no stable cross-file prompt IDs, and an English/domain-limited corpus. Despite exact and near-duplicate filtering and whole-domain splits, remaining topic/source cues may influence results. Detection is an estimate, not proof of authorship.
