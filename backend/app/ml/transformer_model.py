"""Lazy local-only loader and prediction wrapper for the DistilBERT experiment."""

from dataclasses import dataclass
from pathlib import Path

from app.ml.model import ModelUnavailableError

MODEL_ID = "veritext-distilbert-v2"
MODEL_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "distilbert_v2"
MAX_TOKEN_LENGTH = 256
INTEGRATED_GRADIENT_STEPS = 32
EXPECTED_ID2LABEL = {0: "human_written", 1: "ai_generated"}


def validate_transformer_contract(tokenizer: object, model_config: object) -> None:
    """Reject incompatible labels or an incomplete vocabulary before inference/training."""
    expected_vocab_size = int(model_config.vocab_size)
    actual_vocab_size = int(tokenizer.vocab_size)
    if actual_vocab_size != expected_vocab_size:
        raise ModelUnavailableError(
            "DistilBERT tokenizer is incomplete: "
            f"vocabulary size {actual_vocab_size} does not match model size {expected_vocab_size}."
        )

    saved_id2label = {int(index): label for index, label in model_config.id2label.items()}
    if saved_id2label != EXPECTED_ID2LABEL:
        raise ModelUnavailableError(
            "DistilBERT label mapping must be 0=human_written and 1=ai_generated."
        )

    probe_ids = tokenizer.encode("VeriText tokenizer vocabulary check", add_special_tokens=False)
    unknown_id = tokenizer.unk_token_id
    if not probe_ids or all(token_id == unknown_id for token_id in probe_ids):
        raise ModelUnavailableError(
            "DistilBERT tokenizer maps ordinary words to unknown tokens; its vocabulary is unusable."
        )


@dataclass
class TransformerDetector:
    """Wrap a loaded Hugging Face classifier without downloading at request time."""

    tokenizer: object
    model: object
    torch: object
    device: object

    def predict(self, text: str) -> dict[str, object]:
        """Return the predicted class and the raw AI-minus-human logit margin."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
        )
        inputs = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits[0]
        predicted_id = int(logits.argmax().item())
        score = float((logits[1] - logits[0]).item())
        normalized_scores = self.torch.softmax(logits, dim=0)
        display_score = float(normalized_scores[predicted_id].item())
        return {
            "predicted_label": "ai_generated" if predicted_id == 1 else "human_written",
            "model_id": MODEL_ID,
            "score": score,
            "score_type": "transformer_logit_margin",
            "score_description": (
                "Raw AI-minus-human class logit margin: positive values favor AI-generated; "
                "negative values favor human-written. It is not a probability or confidence."
            ),
            "model_score": {
                "value": display_score,
                "predicted_class": "ai_generated" if predicted_id == 1 else "human_written",
                "method": "transformer_softmax",
                "description": (
                    "The model's softmax output normalized to a 0-100 display. "
                    "It is not calibrated and does not mean this is the real-world chance of authorship."
                ),
            },
            "explanation": self.explain(text),
        }

    def explain(self, text: str, limit: int = 10) -> dict[str, object]:
        """Attribute the AI-minus-human logit margin to tokens with Integrated Gradients."""
        try:
            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=MAX_TOKEN_LENGTH,
                return_special_tokens_mask=True,
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)
            special_mask = encoded["special_tokens_mask"][0].to(self.device).bool()
            # Integrate from the token lookup vectors. DistilBertModel applies positional
            # embeddings, normalization, and dropout to inputs_embeds internally.
            input_embeddings = self.model.get_input_embeddings()(input_ids).detach()
            baseline_embeddings = self.torch.zeros_like(input_embeddings)
            embedding_delta = input_embeddings - baseline_embeddings
            total_gradient = self.torch.zeros_like(input_embeddings)

            # Trapezoidal Integrated Gradients, one step at a time to limit memory use.
            for step in range(INTEGRATED_GRADIENT_STEPS + 1):
                alpha = step / INTEGRATED_GRADIENT_STEPS
                interpolated = (baseline_embeddings + alpha * embedding_delta).detach()
                interpolated.requires_grad_(True)
                logits = self.model(
                    inputs_embeds=interpolated,
                    attention_mask=attention_mask,
                ).logits
                margin = logits[:, 1] - logits[:, 0]
                gradient = self.torch.autograd.grad(margin.sum(), interpolated)[0]
                endpoint_weight = 0.5 if step in {0, INTEGRATED_GRADIENT_STEPS} else 1.0
                total_gradient += gradient.detach() * endpoint_weight

            token_scores = (embedding_delta * total_gradient / INTEGRATED_GRADIENT_STEPS).sum(dim=-1)[0]
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0].tolist())
            candidates = [
                (token, float(score.item()))
                for token, score, is_special in zip(tokens, token_scores, special_mask)
                if not bool(is_special.item())
            ]
            candidates.sort(key=lambda item: abs(item[1]), reverse=True)
            selected = candidates[:limit]

            # Completeness compares summed attributions with the actual score change from zero embeddings.
            with self.torch.no_grad():
                input_margin = self.model(
                    inputs_embeds=input_embeddings,
                    attention_mask=attention_mask,
                ).logits
                baseline_margin = self.model(
                    inputs_embeds=baseline_embeddings,
                    attention_mask=attention_mask,
                ).logits
            score_delta = float(
                ((input_margin[0, 1] - input_margin[0, 0]) - (baseline_margin[0, 1] - baseline_margin[0, 0])).item()
            )
            # Include special tokens in this numeric check even though the UI hides them.
            attribution_sum = float(token_scores.sum().item())
            completeness_error = abs(score_delta - attribution_sum)
            if not selected or not any(abs(score) > 1e-8 for _, score in selected):
                return self._explanation_unavailable("Integrated Gradients returned no meaningful token attribution.")
            return {
                "available": True,
                "method": "integrated_gradients",
                "summary": (
                    f"Token attributions estimate contributions to the AI-minus-human logit margin, "
                    f"using a zero-embedding reference and {INTEGRATED_GRADIENT_STEPS} integration steps. "
                    "Positive values push toward AI-generated; negative values push toward human-written. "
                    "The completeness difference for this input is "
                    f"{completeness_error:.4f} logit units. Attribution is not proof of authorship."
                ),
                "features": [
                    {
                        "feature": token,
                        "contribution": score,
                        "direction": "ai_generated" if score > 0 else "human_written",
                    }
                    for token, score in selected
                ],
            }
        except (RuntimeError, KeyError, AttributeError, NotImplementedError) as exc:
            if getattr(self.device, "type", None) == "cuda" and hasattr(self.torch.cuda, "empty_cache"):
                self.torch.cuda.empty_cache()
            return self._explanation_unavailable(f"Integrated Gradients could not run: {exc}")

    @staticmethod
    def _explanation_unavailable(message: str) -> dict[str, object]:
        """Keep a prediction usable when its optional explanation cannot be computed."""
        return {"available": False, "method": "integrated_gradients", "summary": message, "features": []}


def load_transformer_detector(model_dir: Path = MODEL_DIR) -> TransformerDetector:
    """Load only an already-trained local checkpoint and tokenizer."""
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise ModelUnavailableError(
            "The corrected DistilBERT v2 checkpoint is not trained yet. Run backend/scripts/train_transformer.py."
        )

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        )
        validate_transformer_contract(tokenizer, model.config)
    except (ImportError, OSError, ValueError) as exc:
        raise ModelUnavailableError(
            "DistilBERT dependencies or local checkpoint files are unavailable."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return TransformerDetector(tokenizer=tokenizer, model=model, torch=torch, device=device)
