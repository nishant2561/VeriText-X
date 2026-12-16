# L2R v3 final all-source DistilBERT experiment

This is an isolated model-readiness experiment. It uses the approved, prepared L2R v3 train, validation, and test files. It does not modify the production API, dashboard, production model loader, existing checkpoints, or any earlier experiment.

The model is trained on human examples and AI examples from all four dataset families: GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct. It is therefore an all-known-sources model, not a leave-one-generator-out model. The four prior leave-one-generator-out models and results remain separate research evidence.

## Split and selection rules

- Training split only: fit DistilBERT weights.
- Validation split only: select the checkpoint by highest ROC-AUC (AI F1 breaks ties), reject constant-score or single-class checkpoints, then select an operating cutoff minimizing human false-positive rate subject to AI recall of at least 80%.
- Test split: kept unopened until the checkpoint and cutoff are saved. It is evaluated once after that. The 80% recall floor is an explicit operating choice, not a universal guarantee.

The prepared data uses complete-domain groups: nine training domains, two validation domains, and two test domains. Test domains are LiteratureCreativeWriting and TechnicalWriting. Topic/domain shift and generator changes are confounded. L2R does not provide stable shared prompt IDs, so prompt-related leakage beyond its duplicate filtering cannot be completely ruled out.

## Run from Windows PowerShell

Run from the project root after the pinned DistilBERT snapshot is present in the local Hugging Face cache:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch, transformers, sklearn; print(torch.__version__, transformers.__version__, sklearn.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
.\.venv\Scripts\python.exe experiments\l2r_v3_final_distilbert_v1\train_final_model.py
```

The script uses `local_files_only=True`; it will not silently download a model. It refuses to overwrite outputs in this folder. If it stops after training begins, keep this folder and use a new versioned experiment folder for any retry.

## Outputs

- `experiment_config.json`: exact data hashes, split/domain data, seed, model revision, settings, package versions, original-project preservation fingerprints, and hardware.
- `training_progress.json`: per-epoch training loss, validation metrics, and selected checkpoint.
- `validation_selection.json`: selected checkpoint and validation-only score threshold.
- `test_evaluation_started.json`: a guard against accidental second test evaluation.
- `evaluation_results.json`: one held-out test result, per-generator subsets, model size, and inference requirements.
- `artifacts/model/`: final selected model weights, config, and tokenizer. These are separate from production artifacts and ignored by Git.

Do not describe this model as tested on an unseen generator: all four supported generator families occur in its training data. Claude, Copilot, DeepSeek, Mistral, Perplexity, and other untested sources remain unsupported.
