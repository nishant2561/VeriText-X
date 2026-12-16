# L2R v3 threshold validation and error analysis

This post-training experiment used the four saved L2R v3 leave-one-generator-out model folds. No model was retrained and no baseline result or checkpoint was changed. Thresholds were selected using validation rows only. The held-out test CSV was read only after all thresholds were saved, then evaluated once at the recommended operating threshold.

## Data and procedure

- Existing model defaults: Logistic Regression probability score cutoff 0.5; Linear SVM signed decision margin cutoff 0; DistilBERT AI-minus-human logit margin cutoff 0 (two-class argmax). The Logistic Regression and transformer scores are not calibrated probabilities.
- Per fold, validation includes human text and the other three AI sources; the held-out generator’s validation AI rows are excluded. Test candidates include all human rows and only the held-out generator rows. Train/validation/test domains and original data were not changed.
- For each model/fold, the practical threshold minimizes validation human false-positive rate while keeping validation AI recall at least 0.80. Ties use higher precision, then recall, then threshold. This 80% recall floor is an explicit policy choice for this experiment, not a universal standard.
- A separate validation F1-maximizing threshold is also recorded. Neither alternative was selected using test results.
- Precision-recall curves and threshold points use validation scores. Test AUC uses continuous test scores.

## Validation threshold trade-offs

Each cell gives AI recall / human false-positive rate / AI precision / AI F1. The selected threshold is shown in model score units.

| Held-out generator | Model | Existing cutoff and validation metrics | Recommended cutoff and validation metrics |
|---|---|---|---|
| GPT-3.5-Turbo | tfidf_logistic | 0.5; 0.440 / 0.071 / 0.948 / 0.601 | 0.391902; 0.801 / 0.293 / 0.889 / 0.843 |
| GPT-3.5-Turbo | tfidf_svm | 0; 0.466 / 0.040 / 0.971 / 0.630 | -0.399815; 0.801 / 0.207 / 0.919 / 0.856 |
| GPT-3.5-Turbo | distilbert | 0; 0.967 / 0.278 / 0.911 / 0.938 | 4.15104; 0.808 / 0.030 / 0.987 / 0.888 |
| GPT-4o | tfidf_logistic | 0.5; 0.594 / 0.066 / 0.973 / 0.738 | 0.427677; 0.810 / 0.197 / 0.942 / 0.871 |
| GPT-4o | tfidf_svm | 0; 0.626 / 0.061 / 0.976 / 0.763 | -0.237846; 0.804 / 0.167 / 0.950 / 0.871 |
| GPT-4o | distilbert | 0; 0.971 / 0.313 / 0.925 / 0.947 | 4.57959; 0.812 / 0.030 / 0.991 / 0.893 |
| Gemini-1.5-Pro | tfidf_logistic | 0.5; 0.445 / 0.035 / 0.981 / 0.612 | 0.407265; 0.801 / 0.232 / 0.933 / 0.862 |
| Gemini-1.5-Pro | tfidf_svm | 0; 0.520 / 0.035 / 0.983 / 0.680 | -0.301849; 0.801 / 0.202 / 0.941 / 0.865 |
| Gemini-1.5-Pro | distilbert | 0; 0.986 / 0.460 / 0.896 / 0.939 | 3.7912; 0.806 / 0.051 / 0.985 / 0.886 |
| Llama-3-70B-Instruct | tfidf_logistic | 0.5; 0.551 / 0.051 / 0.977 / 0.705 | 0.414506; 0.803 / 0.197 / 0.942 / 0.867 |
| Llama-3-70B-Instruct | tfidf_svm | 0; 0.602 / 0.025 / 0.989 / 0.749 | -0.260232; 0.801 / 0.146 / 0.956 / 0.871 |
| Llama-3-70B-Instruct | distilbert | 0; 0.953 / 0.268 / 0.934 / 0.943 | 2.38069; 0.804 / 0.051 / 0.984 / 0.885 |

## Validation F1-maximizing alternatives

| Held-out generator | Model | F1-max threshold | Validation recall | Validation FPR | Validation precision | Validation F1 |
|---|---|---:|---:|---:|---:|---:|
| GPT-3.5-Turbo | tfidf_logistic | 0.325273 | 0.948 | 0.621 | 0.818 | 0.878 |
| GPT-3.5-Turbo | tfidf_svm | -0.761775 | 0.960 | 0.591 | 0.827 | 0.889 |
| GPT-3.5-Turbo | distilbert | 0.561086 | 0.967 | 0.253 | 0.918 | 0.942 |
| GPT-4o | tfidf_logistic | 0.33097 | 0.964 | 0.616 | 0.861 | 0.910 |
| GPT-4o | tfidf_svm | -0.582835 | 0.950 | 0.470 | 0.889 | 0.919 |
| GPT-4o | distilbert | 0.721171 | 0.964 | 0.242 | 0.940 | 0.952 |
| Gemini-1.5-Pro | tfidf_logistic | 0.312563 | 0.977 | 0.601 | 0.868 | 0.919 |
| Gemini-1.5-Pro | tfidf_svm | -0.706024 | 0.967 | 0.545 | 0.877 | 0.920 |
| Gemini-1.5-Pro | distilbert | 1.50005 | 0.969 | 0.288 | 0.931 | 0.950 |
| Llama-3-70B-Instruct | tfidf_logistic | 0.298285 | 0.974 | 0.626 | 0.860 | 0.914 |
| Llama-3-70B-Instruct | tfidf_svm | -0.732387 | 0.957 | 0.520 | 0.879 | 0.916 |
| Llama-3-70B-Instruct | distilbert | -0.161397 | 0.964 | 0.288 | 0.930 | 0.947 |

## One-time held-out test results at recommended cutoffs

| Held-out generator | Model | Cutoff | Accuracy | AI precision | AI recall | AI F1 | ROC-AUC | Human FPR | Confusion matrix |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| GPT-3.5-Turbo | tfidf_logistic | 0.391902 | 0.639 | 0.585 | 0.957 | 0.726 | 0.832 | 0.679 | `[[128,271],[17,382]]` |
| GPT-3.5-Turbo | tfidf_svm | -0.399815 | 0.694 | 0.630 | 0.942 | 0.755 | 0.870 | 0.554 | `[[178,221],[23,376]]` |
| GPT-3.5-Turbo | distilbert | 4.15104 | 0.868 | 0.855 | 0.887 | 0.871 | 0.938 | 0.150 | `[[339,60],[45,354]]` |
| GPT-4o | tfidf_logistic | 0.427677 | 0.708 | 0.648 | 0.915 | 0.759 | 0.829 | 0.499 | `[[200,199],[34,366]]` |
| GPT-4o | tfidf_svm | -0.237846 | 0.743 | 0.700 | 0.853 | 0.769 | 0.841 | 0.366 | `[[253,146],[59,341]]` |
| GPT-4o | distilbert | 4.57959 | 0.814 | 0.858 | 0.752 | 0.802 | 0.898 | 0.125 | `[[349,50],[99,301]]` |
| Gemini-1.5-Pro | tfidf_logistic | 0.407265 | 0.796 | 0.700 | 0.961 | 0.810 | 0.942 | 0.341 | `[[263,136],[13,318]]` |
| Gemini-1.5-Pro | tfidf_svm | -0.301849 | 0.832 | 0.755 | 0.931 | 0.834 | 0.938 | 0.251 | `[[299,100],[23,308]]` |
| Gemini-1.5-Pro | distilbert | 3.7912 | 0.858 | 0.831 | 0.861 | 0.846 | 0.942 | 0.145 | `[[341,58],[46,285]]` |
| Llama-3-70B-Instruct | tfidf_logistic | 0.414506 | 0.738 | 0.685 | 0.885 | 0.772 | 0.850 | 0.409 | `[[236,163],[46,354]]` |
| Llama-3-70B-Instruct | tfidf_svm | -0.260232 | 0.792 | 0.777 | 0.820 | 0.798 | 0.863 | 0.236 | `[[305,94],[72,328]]` |
| Llama-3-70B-Instruct | distilbert | 2.38069 | 0.861 | 0.885 | 0.830 | 0.857 | 0.942 | 0.108 | `[[356,43],[68,332]]` |

## Existing default test results versus selected cutoffs

The left values come from the already-saved baseline experiment and are not a second default-threshold evaluation. Both columns refer to the same held-out rows within each fold.

| Held-out generator | Model | Default test R / FPR / precision / F1 | Selected-cutoff test R / FPR / precision / F1 |
|---|---|---|---|
| GPT-3.5-Turbo | tfidf_logistic | 0.722 / 0.213 / 0.772 / 0.746 | 0.957 / 0.679 / 0.585 / 0.726 |
| GPT-3.5-Turbo | tfidf_svm | 0.712 / 0.130 / 0.845 / 0.773 | 0.942 / 0.554 / 0.630 / 0.755 |
| GPT-3.5-Turbo | distilbert | 0.985 / 0.436 / 0.693 / 0.814 | 0.887 / 0.150 / 0.855 / 0.871 |
| GPT-4o | tfidf_logistic | 0.718 / 0.190 / 0.791 / 0.752 | 0.915 / 0.499 / 0.648 / 0.759 |
| GPT-4o | tfidf_svm | 0.665 / 0.150 / 0.816 / 0.733 | 0.853 / 0.366 / 0.700 / 0.769 |
| GPT-4o | distilbert | 0.960 / 0.454 / 0.680 / 0.796 | 0.752 / 0.125 / 0.858 / 0.802 |
| Gemini-1.5-Pro | tfidf_logistic | 0.758 / 0.058 / 0.916 / 0.830 | 0.961 / 0.341 / 0.700 / 0.810 |
| Gemini-1.5-Pro | tfidf_svm | 0.761 / 0.083 / 0.884 / 0.818 | 0.931 / 0.251 / 0.755 / 0.834 |
| Gemini-1.5-Pro | distilbert | 0.976 / 0.351 / 0.698 / 0.814 | 0.861 / 0.145 / 0.831 / 0.846 |
| Llama-3-70B-Instruct | tfidf_logistic | 0.642 / 0.108 / 0.857 / 0.734 | 0.885 / 0.409 / 0.685 / 0.772 |
| Llama-3-70B-Instruct | tfidf_svm | 0.585 / 0.078 / 0.883 / 0.704 | 0.820 / 0.236 / 0.777 / 0.798 |
| Llama-3-70B-Instruct | distilbert | 0.965 / 0.298 / 0.764 / 0.853 | 0.830 / 0.108 / 0.885 / 0.857 |

For TF-IDF models, the validation-selected operating cutoffs increased test false-positive rates substantially in these held-out domains, despite meeting the validation recall floor. Their recall increased as well. This is evidence that the operating point was not stable across the held-out domain change. DistilBERT’s selected cutoff reduced false positives in all folds with test recall from 0.752 to 0.887.

## DistilBERT: lower false-positive rate versus default

| Held-out generator | Default test recall / FPR | Validation-selected test recall / FPR |
|---|---|---|
| GPT-3.5-Turbo | 0.985 / 0.436 | 0.887 / 0.150 |
| GPT-4o | 0.960 / 0.454 | 0.752 / 0.125 |
| Gemini-1.5-Pro | 0.976 / 0.351 | 0.861 / 0.145 |
| Llama-3-70B-Instruct | 0.965 / 0.298 | 0.830 / 0.108 |

At these recommended cutoffs, DistilBERT lowered test false-positive rate in all four folds. Test recall stayed above 0.80 in three folds; for GPT-4o it was 0.752, below the validation policy target. This shows the validation trade-off did not transfer perfectly. These data do not prove which threshold is best for deployment.

## Representative error review

Examples were examined using their saved text hashes and structural summaries. Full text is deliberately not included. The same human TechnicalWriting examples (77 and 167 words in the sampled references) recur as false positives for multiple TF-IDF folds; this suggests shared difficult examples rather than independent evidence across folds. DistilBERT false positives also include long, quoted LiteratureCreativeWriting passages (405–445 words in representative references) and shorter TechnicalWriting text. Representative false negatives include AI-written passages in both held-out domains; several sampled GPT-4o/Gemini creative-writing errors are long and quoted, while Llama errors include both shorter technical and longer creative passages. These are descriptive examples, not causal explanations.

Aggregate FP/FN counts, domains, lengths and hashes are in `error_analysis.json`; it contains no source text. Because every fold reuses the same human test rows, some human errors repeat across folds.

## Limits and interpretation

The test topics/domains (LiteratureCreativeWriting and TechnicalWriting) are held out from train and validation. Generator shift is therefore confounded with domain shift. The source files lack stable shared prompt IDs. Although the approved preparation removed exact duplicates and near-duplicate groups and these scripts checked the saved split hashes, related prompts or topics cannot be fully ruled out. Threshold selection on two validation domains may not transfer to the two test domains or to new generators.

## Reproducibility and files

- Validation CSV SHA-256: `0b3706ac789b20232f3e0f2d4128ff89d44ca7a1032b40c246c809db0d92e18c`.
- Test CSV SHA-256: `7e08739af41a671af1c5a9cb376be92953754c835707d43454038d3739d48ce9` (matches the approved L2R v3 baseline).
- `validation_thresholds.json`: threshold selection and validation metrics for every fold/model.
- `validation_scores.csv`: continuous validation scores, labels, domain/source metadata, and text hashes; no text.
- `validation_confusion_matrices.json`: default, F1-max, and recommended validation confusion matrices.
- `precision_recall_*.csv` and `precision_recall_*.svg`: validation-only PR points and plots.
- `test_threshold_results.json`: one test evaluation using recommended thresholds only.
- `error_analysis.json`: structural error summaries and representative hashed references; no text.
- `analyze_validation.py` and `evaluate_test_once.py`: separate validation and one-time test stages.
- `README.md`: protocol and rerun commands.
