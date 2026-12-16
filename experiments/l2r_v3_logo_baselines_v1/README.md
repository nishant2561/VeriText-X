# L2R v3 leave-one-generator-out baseline experiment

This experiment is isolated from the production API and prior experiments. It reads only `datasets/processed/multigenerator_l2r_v3/{train,validation,test}.csv` and its preparation manifest. It saves all configurations, logs, metrics, and model files inside this folder. The local `artifacts` folder is ignored by Git because it contains trained weights.

## Split strategy and leakage checks

The approved prepared data assigns complete domains to splits: train uses 9 domains, validation 2 domains, and test 2 different domains. There are no normalized exact-text overlaps across the three files. L2R does not provide stable shared prompt IDs; its preparation removed exact duplicates and near-duplicate groups before the split. The experiment rechecks domains, labels, generator exclusion, and exact overlaps before training.

For each fold, training contains only human examples and AI examples from the other three generators in the existing training split. Validation uses the existing validation split, with the held-out generator’s AI examples excluded. DistilBERT checkpoint selection uses validation ROC-AUC (F1 tie-break); collapsed scores and one-class predictions cannot be selected. The final fold test set contains only human examples and AI examples from the held-out generator in the existing test split. Test rows are read only after all four checkpoints are selected.

The test domains are held out from training and validation. As a result, generator change and topic/domain change are confounded. Results measure the combined shift and should not be interpreted as a pure generator-only effect. The dataset lacks common stable prompt IDs, so some prompt-related leakage cannot be ruled out beyond the global duplicate filtering and whole-domain split.

## Run in Windows PowerShell

From the project root, ensure the project virtual environment and its transformer requirements are installed. The pinned DistilBERT model and tokenizer snapshot must already be in the Hugging Face cache; the experiment uses `local_files_only=True` and will not silently download them.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch, transformers, sklearn; print(torch.__version__, transformers.__version__, sklearn.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
.\.venv\Scripts\python.exe -c "from pathlib import Path; p=Path('experiments/l2r_v3_logo_baselines_v1/run_experiment.py'); compile(p.read_text(encoding='utf-8'), str(p), 'exec'); print('Experiment script syntax OK')"
.\.venv\Scripts\python.exe experiments\l2r_v3_logo_baselines_v1\run_experiment.py
```

The script refuses to overwrite its existing output folder. If a run stops partway through, preserve that folder and start a separately versioned experiment after reviewing the failure. It does not modify the original datasets or model artifacts.

## Outputs

- `experiment_config.json`: seed, hashes, split/domain assignments, model and package versions, settings, and hardware.
- `training_progress.json`: current fold status and per-epoch training loss and validation diagnostics.
- `evaluation_results.json`: final per-generator metrics and confusion matrices, written only after all folds finish.
- `artifacts/`: each fold’s TF-IDF vectorizer, Logistic Regression, Linear SVM, and validation-selected DistilBERT weights/tokenizer.

The ROC-AUC scores use continuous Logistic Regression probabilities, SVM decision margins, and DistilBERT logit differences. These are model scores and are not calibrated probabilities.
