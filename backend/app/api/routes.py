"""Versioned API routes."""

from functools import lru_cache
import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status

from app.ml.model import ModelUnavailableError, load_detector
from app.ml.source_analysis import source_analysis_status
from app.ml.text_analysis import analyze_text
from app.schemas import DetectionRequest, DetectionResponse, HealthResponse

router = APIRouter()
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = PROJECT_ROOT / "backend" / "artifacts"
METRICS_PATH = ARTIFACT_DIR / "baseline_metrics_v1.json"
COMPARISON_PATH = ARTIFACT_DIR / "cross_model_evaluation_v2.json"
MULTIGENERATOR_REPORT_PATH = ARTIFACT_DIR / "multigenerator_v3" / "metrics.json"
FINAL_MODEL_REPORT_PATH = PROJECT_ROOT / "experiments" / "l2r_v3_final_distilbert_v1" / "evaluation_results.json"
MULTIGENERATOR_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "processed" / "multigenerator_l2r_v3" / "preparation_manifest.json"
DATASET_MANIFEST_PATH = PROJECT_ROOT / "datasets" / "processed" / "preparation_manifest.json"
DATASET_URL = "https://figshare.com/articles/dataset/AH_AITD_Arslan_s_Human_and_AI_Text_Database/29144348"

AI_SOURCE_CATEGORIES = [
    ("ChatGPT / OpenAI GPT", ["chatgpt", "davinci", "gpt-3", "gpt-3.5", "gpt-4", "gpt2"]),
    ("Google Gemini", []),
    ("Anthropic Claude", []),
    ("Microsoft Copilot", []),
    ("Meta Llama", []),
    ("DeepSeek", []),
    ("Other / Unknown AI", ["flan_t5", "opt-iml", "paraphrase"]),
    ("Human-Written Text", ["openwebtext", "blog", "webtext", "opinion statements", "answers", "news articles", "scientific research"]),
]

MULTIGENERATOR_CATEGORIES = {
    "ChatGPT / OpenAI GPT": ["GPT-3.5-Turbo", "GPT-4o"],
    "Google Gemini": ["Gemini-1.5-Pro"],
    "Anthropic Claude": [],
    "Microsoft Copilot": [],
    "Meta Llama": ["Llama-3-70B-Instruct"],
    "DeepSeek": [],
    "Mistral": [],
    "Perplexity": [],
    "Other / Unknown AI": [],
}


@lru_cache(maxsize=5)
def _detector(model_name: str = "baseline") -> object:
    """Load each selected binary model once per API process."""
    if model_name == "baseline":
        return load_detector()
    if model_name == "transformer":
        from app.ml.transformer_model import load_transformer_detector

        return load_transformer_detector()
    if model_name.startswith("multigen_"):
        from app.ml.multigenerator_model import load_multigenerator_detector

        return load_multigenerator_detector(model_name.removeprefix("multigen_"))
    if model_name == "final_distilbert":
        from app.ml.final_production_model import load_final_production_detector

        return load_final_production_detector()
    raise ValueError(f"Unsupported model: {model_name}")


def _read_json(path: Path, error_code: str, error_message: str) -> dict[str, object]:
    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": error_code, "message": error_message},
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": error_code, "message": "The requested project report could not be read."},
        ) from exc


@router.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    """Report that the API process is available."""
    return HealthResponse(status="ok", service="VeriText-X API")


@router.post(
    "/api/v1/detect",
    response_model=DetectionResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"description": "Model artifacts are unavailable"}},
    tags=["detection"],
)
def detect_text(request: DetectionRequest, http_request: Request) -> DetectionResponse:
    """Run the chosen binary detector and add text and optional source summaries."""
    try:
        if request.model == "final_distilbert":
            startup_error = getattr(http_request.app.state, "final_model_load_error", None)
            startup_detector = getattr(http_request.app.state, "final_model_detector", None)
            if startup_error:
                raise ModelUnavailableError(startup_error)
            detector = startup_detector or _detector(request.model)
        else:
            detector = _detector(request.model)
        prediction = detector.predict(request.text)
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "model_unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "inference_failed", "message": "The selected model could not analyze this text."},
        ) from exc
    prediction["text_analysis"] = analyze_text(request.text)
    if "source_analysis" not in prediction:
        prediction["source_analysis"] = source_analysis_status()
    return DetectionResponse(**prediction)


@router.get("/api/v1/metrics", tags=["detection"])
def baseline_metrics(model: Literal["baseline", "transformer"] = "baseline") -> dict[str, object]:
    """Serve existing historic model metrics without changing their report."""
    metrics_path = METRICS_PATH if model == "baseline" else ARTIFACT_DIR / "transformer_metrics_v2.json"
    return _read_json(metrics_path, "metrics_unavailable", f"No {model} evaluation report is available yet.")


@router.get("/api/v1/comparison", tags=["detection"])
def cross_model_comparison() -> dict[str, object]:
    """Return the preserved same-test-set GPT-4 comparison."""
    return _read_json(
        COMPARISON_PATH,
        "comparison_unavailable",
        "The original GPT-4 comparison report is not available.",
    )


@router.get("/api/v1/multigenerator", tags=["research information"])
def multigenerator_information() -> dict[str, object]:
    """Return the new measured multi-generator evaluation report."""
    return _read_json(
        MULTIGENERATOR_REPORT_PATH,
        "multigenerator_report_unavailable",
        "The multi-generator experiment has not been trained and evaluated yet.",
    )


@router.get("/api/v1/final-model", tags=["research information"])
def final_model_information() -> dict[str, object]:
    """Serve the saved, one-time held-out evaluation for the final model."""
    return _read_json(
        FINAL_MODEL_REPORT_PATH,
        "final_model_report_unavailable",
        "The final model evaluation report is not available.",
    )


@router.get("/api/v1/dataset", tags=["research information"])
def dataset_information() -> dict[str, object]:
    """Describe the original dataset and the separate multi-generator experiment."""
    manifest = _read_json(
        DATASET_MANIFEST_PATH,
        "dataset_information_unavailable",
        "The original prepared dataset manifest is missing.",
    )
    comparison = _read_json(
        COMPARISON_PATH,
        "dataset_information_unavailable",
        "The original split and evaluation report is missing.",
    )
    source_counts = manifest.get("source_counts", {})
    ai_labels = comparison.get("all_ai_source_labels_in_prepared_data", [])
    categories = []
    for category, labels in AI_SOURCE_CATEGORIES:
        represented_labels = [label for label in labels if label in ai_labels]
        if category == "Human-Written Text":
            represented = True
            note = "Human text is used only by the binary detector."
        else:
            represented = bool(represented_labels)
            note = (
                "Present in the original dataset; no source classifier was trained on that dataset."
                if represented else "No labeled examples for this family were identified in the original dataset."
            )
        categories.append({
            "category": category,
            "dataset_labels": represented_labels,
            "represented_in_dataset": represented,
            "prediction_supported": False,
            "note": note,
        })

    label_counts = manifest.get("label_counts", {})
    payload: dict[str, object] = {
        "dataset_name": manifest.get("dataset", "AH&AITD v1"),
        "source_url": DATASET_URL,
        "license": "CC BY 4.0 (as listed by the dataset record)",
        "prepared_sample_count": manifest.get("prepared_rows"),
        "prepared_label_counts": {
            "human_written": int(label_counts.get("0", 0)),
            "ai_generated": int(label_counts.get("1", 0)),
        },
        "split_counts": comparison.get("split_counts", {}),
        "split_label_counts": comparison.get("split_label_counts", {}),
        "split_seed": 42,
        "held_out_ai_source": comparison.get("held_out_ai_source_category"),
        "split_methodology": (
            "Fixed seed 42. All AI rows labeled gpt-4 are reserved for test; remaining AI rows are split "
            "between training and validation, while human rows are split across all three sets. Exact normalized "
            "text overlap and GPT-4 leakage are checked before training/evaluation."
        ),
        "ai_source_labels": [
            {"label": label, "sample_count": int(source_counts.get(label, 0))}
            for label in ai_labels
        ],
        "source_categories": categories,
        "preparation_exclusions": manifest.get("counts", {}),
        "known_limitations": comparison.get("known_leakage_risks", []),
    }

    if MULTIGENERATOR_MANIFEST_PATH.is_file():
        multigen_manifest = _read_json(
            MULTIGENERATOR_MANIFEST_PATH,
            "multigenerator_dataset_unavailable",
            "The multi-generator preparation manifest could not be read.",
        )
        try:
            multigen_report = json.loads(MULTIGENERATOR_REPORT_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            multigen_report = {}
        source_labels = set(multigen_manifest.get("generator_labels", []))
        source_estimator_trained = bool(
            multigen_report.get("models", {}).get("final_models_same_test_rows", {}).get("source_estimator")
        )
        payload["multi_generator_dataset"] = {
            "name": multigen_manifest.get("dataset"),
            "license": multigen_manifest.get("repository_license"),
            "source_url": multigen_manifest.get("repository"),
            "paper_url": "https://aclanthology.org/2025.acl-long.322/",
            "repository_commit": multigen_manifest.get("repository_commit"),
            "prepared_sample_count": multigen_manifest.get("counts", {}).get("prepared_rows"),
            "preparation_counts": multigen_manifest.get("counts", {}),
            "split_counts": multigen_manifest.get("split_counts", {}),
            "split_label_counts": multigen_manifest.get("split_label_counts", {}),
            "training_balance": multigen_manifest.get("training_balance", {}),
            "excluded_domains": multigen_manifest.get("excluded_domains", []),
            "excluded_domain_reason": multigen_manifest.get("excluded_domain_reason"),
            "generator_labels": sorted(source_labels),
            "source_categories": [
                {
                    "category": category,
                    "dataset_labels": labels,
                    "represented_in_dataset": bool(set(labels) & source_labels),
                    "prediction_supported": source_estimator_trained and bool(set(labels) & source_labels),
                }
                for category, labels in MULTIGENERATOR_CATEGORIES.items()
            ],
            "split_methodology": multigen_manifest.get("split_method"),
            "domain_assignment": multigen_manifest.get("domain_assignment"),
            "known_limitations": multigen_manifest.get("known_limitations", []),
            "evaluation_report_available": bool(multigen_report),
        }
    return payload
