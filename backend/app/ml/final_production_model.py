"""Loader and prediction wrapper for the approved all-generator model."""

from dataclasses import dataclass
from pathlib import Path

from app.ml.model import ModelUnavailableError
from app.ml.transformer_model import MAX_TOKEN_LENGTH, TransformerDetector, validate_transformer_contract

MODEL_ID = "veritext-l2r-v3-final-distilbert-v1"
MODEL_DIR = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "l2r_v3_final_distilbert_v1"
    / "artifacts"
    / "model"
)
AI_LOGIT_THRESHOLD = 3.1534008979797363

LIMITATIONS = [
    "This model was trained on historical GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct examples.",
    "Performance on unseen generators and current model versions is not established.",
    "The model can incorrectly label human-written text as AI-generated.",
    "This result is an estimate and is not proof of authorship or identification of an exact AI source.",
]


@dataclass
class FinalProductionDetector:
    """Apply the validation-selected cutoff to the saved AI-minus-human logit margin."""

    tokenizer: object
    model: object
    torch: object
    device: object

    def predict(self, text: str) -> dict[str, object]:
        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=MAX_TOKEN_LENGTH
        )
        encoded = {name: tensor.to(self.device) for name, tensor in encoded.items()}
        self.model.eval()
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits[0]
        margin = float((logits[1] - logits[0]).detach().cpu().item())
        label = "ai_generated" if margin >= AI_LOGIT_THRESHOLD else "human_written"
        # Integrated Gradients is existing token attribution code. The prediction
        # remains available if this optional, slower calculation cannot complete.
        explanation = TransformerDetector(
            tokenizer=self.tokenizer,
            model=self.model,
            torch=self.torch,
            device=self.device,
        ).explain(text)
        return {
            "predicted_label": label,
            "model_id": MODEL_ID,
            "score": margin,
            "score_type": "transformer_logit_margin",
            "score_description": (
                "Raw AI-minus-human logit margin. Positive values favor AI. "
                "The score and cutoff are uncalibrated and are not a probability."
            ),
            "threshold": AI_LOGIT_THRESHOLD,
            "limitations": LIMITATIONS,
            "model_score": {
                "value": None,
                "predicted_class": label,
                "method": "not_applicable",
                "description": "No probability or confidence percentage is provided for this model.",
            },
            "explanation": explanation,
            "source_analysis": {
                "available": False,
                "status": "unsupported",
                "most_likely_source": "Unknown",
                "estimated_scores": [],
                "supported_categories": [],
                "message": "This binary detector does not identify which AI generator produced text.",
            },
        }


def load_final_production_detector(model_dir: Path = MODEL_DIR) -> FinalProductionDetector:
    """Load the local approved checkpoint once; never fetch weights from the network."""
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise ModelUnavailableError("The final all-generator DistilBERT model files are missing.")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        validate_transformer_contract(tokenizer, model.config)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise ModelUnavailableError(
            "The final DistilBERT model could not be loaded. Check local files and transformer dependencies."
        ) from exc
    return FinalProductionDetector(tokenizer, model, torch, device)
