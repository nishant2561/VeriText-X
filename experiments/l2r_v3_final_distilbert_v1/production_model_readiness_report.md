# Final all-generator DistilBERT experiment

## Scope and safeguards

This is a separate research experiment. The model was trained on human text and AI text from all four L2R v3 generator families: GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct. It is therefore **not** a leave-one-generator-out model and does not measure generalization to an unseen generator.

The approved L2R v3 split files were preserved. The model fit used training rows only. Validation chose the checkpoint and operating cutoff. The untouched test was opened after those choices were fixed and scored once. Its CSV SHA-256 was verified as `7e08739af41a671af1c5a9cb376be92953754c835707d43454038d3739d48ce9`. The experiment's before/after preservation fingerprints report that pre-existing datasets, production artifacts, baselines, and threshold results remained unchanged.

## Final test result

The selected checkpoint was epoch 2 (selected by validation ROC-AUC). The selected cutoff is **3.1534009 AI-minus-human logit margin**. It was selected on validation by minimizing human false-positive rate subject to AI recall of at least 0.80; ties prefer precision, recall, then higher cutoff. This is an uncalibrated score cutoff, **not a probability**.

| Measure | Test result |
|---|---:|
| Samples | 1,929 (399 human, 1,530 AI) |
| Accuracy | 82.84% |
| AI precision | 95.94% |
| AI recall | 81.83% |
| AI F1 | 88.32% |
| ROC-AUC | 92.72% |
| Human false-positive rate | 13.28% (53/399) |
| Confusion matrix (true rows, predicted columns; human then AI) | `[[346, 53], [278, 1252]]` |

At the selected validation cutoff, validation recall was 81.06%, false-positive rate 2.53% (5/198 human texts), precision 99.38%, and F1 89.29%. Validation performance does not guarantee the same operating behavior on test data.

## Test subsets by generator

Each row below includes the same 399 human test texts plus AI texts from the named generator. The final model was trained on every listed generator, so these are known-generator subsets, not unseen-generator results.

| AI source | N | Accuracy | Precision | Recall | F1 | ROC-AUC | Human FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-3.5 Turbo | 798 | 87.09% | 86.82% | 87.47% | 87.14% | 94.06% | 13.28% |
| GPT-4o | 799 | 78.60% | 84.18% | 70.50% | 76.73% | 89.51% | 13.28% |
| Gemini 1.5 Pro | 730 | 88.36% | 84.94% | 90.33% | 87.55% | 95.46% | 13.28% |
| Llama 3 70B Instruct | 799 | 83.60% | 85.87% | 80.50% | 83.10% | 92.33% | 13.28% |

The source-specific subsets share the same human examples and cutoff. Their FPR is consequently the same. GPT-4o has the lowest AI recall in this experiment.

## Comparison with the separate leave-one-generator-out DistilBERT evidence

These are the prior, separately trained LOFO models evaluated on their held-out generator. They used their own validation-selected cutoffs, so the comparison is descriptive rather than a controlled head-to-head comparison.

| Held-out AI source | LOFO F1 | LOFO ROC-AUC | LOFO AI recall | LOFO human FPR | All-source final subset F1 | Final ROC-AUC | Final recall | Final human FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-3.5 Turbo | 87.08% | 93.78% | 88.72% | 15.04% | 87.14% | 94.06% | 87.47% | 13.28% |
| GPT-4o | 80.16% | 89.78% | 75.25% | 12.53% | 76.73% | 89.51% | 70.50% | 13.28% |
| Gemini 1.5 Pro | 84.57% | 94.18% | 86.10% | 14.54% | 87.55% | 95.46% | 90.33% | 13.28% |
| Llama 3 70B Instruct | 85.68% | 94.20% | 83.00% | 10.78% | 83.10% | 92.33% | 80.50% | 13.28% |

The final model has seen all four source families during training. Its results cannot replace or be described as unseen-generator evidence. The separate LOFO results remain the evidence for that narrower experiment. Moreover, threshold selection populations differ between folds and the final model, so the cutoffs are model-specific. The four fold thresholds (2.3807 to 4.5796 logit margin) already vary, and logit scales can change with each independently trained checkpoint. No one threshold is justified for every model.

## Training, size, and inference

- Seed: 42. Three epochs; selected epoch 2. Training time: 516.06 seconds.
- Encoder: pinned DistilBERT base uncased tokenizer/encoder. Maximum sequence length 256. AdamW learning rate 2e-5, weight decay 0.01, batch size 1 with accumulation 8, class-weighted cross-entropy. CUDA mixed precision and gradient checkpointing were used on an NVIDIA RTX 3050 Laptop GPU (4 GiB); CPU fallback exists in the experiment code but was not benchmarked.
- Artifact directory size: 256.10 MiB (268,545,339 bytes). The weight file is stored locally, so prediction does not require downloading the model.
- Single-text GPU forward-pass timing: median 9.07 ms and p95 21.00 ms across 20 timed runs after 3 warmups. This excludes API/network and full application overhead; it is not a production service benchmark.
- Recorded environment: Python 3.14.3, PyTorch 2.11.0+cu128, Transformers 5.19.0, scikit-learn 1.9.1.

## Limitations and deployment risks

1. All four known generator families are represented in training. Claude, Copilot, DeepSeek, Mistral, Perplexity, and other generators are unsupported and untested.
2. Train data uses nine domains while validation and test use different held-out domains. Generator change and topic/domain change may be confounded. Stable shared prompt IDs are absent, so prompt-level grouping could not be verified.
3. Test AI texts substantially outnumber human texts (1,530 versus 399). Accuracy and precision depend on class prevalence. The measured 13.28% human false-positive rate is a practical risk and differs from the validation rate.
4. Raw logit margins are uncalibrated, and the cutoff chosen under the validation constraint did not maintain the same false-positive rate on test. It must not be shown as a confidence percentage.
5. CPU latency and memory use, concurrent request behavior, and production service latency have not been measured. The existing production loader and API still point to the old production artifact and use their existing prediction behavior. No integration was made here.

## Files in this experiment

The experiment folder contains the reproducible script, pinned configuration and tokenizer revision, per-epoch training/validation log, validation-only checkpoint/cutoff selection, one-time test marker, final evaluation, local model/tokenizer artifacts, and this report. See the folder's README for the PowerShell command and file-by-file guide.
