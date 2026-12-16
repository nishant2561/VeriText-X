# L2R v3 threshold validation and error analysis

This is a separate post-training experiment. It reads the existing L2R v3 folds and the saved fold models from `l2r_v3_logo_baselines_v1`; it does not train or overwrite them. It does not modify the production API or dashboard.

## Threshold rules

The existing decision cutoffs are Logistic Regression probability `0.5`, Linear SVM decision margin `0.0`, and DistilBERT AI-minus-human logit margin `0.0` (equivalent to its two-class argmax). Scores are not calibrated probabilities except that Logistic Regression returns a class score which this project has not calibrated.

The validation-only analysis reports the existing cutoff, the cutoff with the highest validation AI F1, and a recommended operating cutoff. The recommendation minimizes human false-positive rate among validation cutoffs that retain at least 80% AI recall. Ties are resolved by higher precision, then higher recall, then the higher cutoff. The 80% target is an explicit practical policy choice for this report, not a universal definition of useful recall. It can be changed only in a new, separately versioned analysis before looking at test results.

The validation phase writes all threshold choices before any test rows are read. The test phase refuses to overwrite existing output, verifies the unchanged test hash, and evaluates the recommended cutoff exactly once per model and fold. Do not use its test error details to adjust these thresholds.

## PowerShell commands

Run from the project root, in order:

```powershell
.\.venv\Scripts\python.exe experiments\l2r_v3_logo_threshold_validation_v1\analyze_validation.py
.\.venv\Scripts\python.exe experiments\l2r_v3_logo_threshold_validation_v1\evaluate_test_once.py
```

Only Python, scikit-learn, PyTorch, Transformers, and the already cached DistilBERT fold checkpoints are used. Matplotlib is not installed; validation precision-recall curves are written as CSV coordinate data and simple SVG plots using the Python standard library.

## Output files

- `validation_thresholds.json`: default, best-F1 and recommended validation cutoffs and metrics.
- `validation_scores.csv`: validation labels, source/domain metadata, text hashes and continuous scores (no text content).
- `validation_confusion_matrices.json`: validation matrices for default and selected cutoffs.
- `precision_recall_*.csv` and `precision_recall_*.svg`: validation-only precision-recall curves.
- `test_threshold_results.json`: one held-out evaluation at recommended thresholds plus hashed, metadata-only example references for false positives and false negatives.
- `error_analysis.json`: aggregate held-out error counts and representative example metadata. It does not copy submitted text into the report.

The test domains differ from train and validation domains. Generator shift is confounded with topic/domain shift, and the source data has no stable shared prompt IDs. These limits remain even after threshold selection.
