"""Transformer wrapper tests use doubles and never fetch a model checkpoint."""

from contextlib import nullcontext

import pytest

from app.ml.model import ModelUnavailableError
from app.ml.transformer_model import (
    TransformerDetector,
    load_transformer_detector,
    validate_transformer_contract,
)


class FakeTensor:
    def to(self, _device: object) -> "FakeTensor":
        return self


class FakeScalar(float):
    def item(self) -> float:
        return float(self)

    def __sub__(self, other: float) -> "FakeScalar":
        return FakeScalar(float(self) - float(other))


class FakeLogits:
    def __getitem__(self, index: int) -> "FakeVector":
        return FakeVector([0.2, 1.3])


class FakeVector:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def __getitem__(self, index: int) -> FakeScalar:
        return FakeScalar(self.values[index])

    def argmax(self) -> FakeScalar:
        return FakeScalar(max(range(len(self.values)), key=self.values.__getitem__))


class FakeModel:
    def __call__(self, **_inputs: object) -> object:
        return type("Output", (), {"logits": FakeLogits()})()


class FakeTokenizer:
    def __call__(self, _text: str, **options: object) -> dict[str, FakeTensor]:
        assert options["truncation"] is True
        assert options["max_length"] == 256
        return {"input_ids": FakeTensor()}


class FakeTorch:
    def inference_mode(self):
        return nullcontext()

    def softmax(self, _logits: object, dim: int = 0) -> FakeVector:
        assert dim == 0
        return FakeVector([0.25, 0.75])


def test_transformer_prediction_returns_logit_margin_without_model_download() -> None:
    detector = TransformerDetector(
        tokenizer=FakeTokenizer(), model=FakeModel(), torch=FakeTorch(), device="cpu"
    )

    result = detector.predict("A sample passage.")

    assert result["predicted_label"] == "ai_generated"
    assert result["model_id"] == "veritext-distilbert-v2"
    assert result["score"] == pytest.approx(1.1)
    assert result["score_type"] == "transformer_logit_margin"
    assert "not a probability" in result["score_description"]
    assert result["model_score"]["value"] == pytest.approx(0.75)
    assert result["model_score"]["method"] == "transformer_softmax"
    assert result["explanation"]["available"] is False
    assert result["explanation"]["method"] == "integrated_gradients"


def test_transformer_loader_reports_missing_local_checkpoint(tmp_path) -> None:
    with pytest.raises(ModelUnavailableError, match="not trained"):
        load_transformer_detector(tmp_path / "no-checkpoint")


def test_transformer_contract_rejects_incomplete_tokenizer_vocabulary() -> None:
    tokenizer = type(
        "Tokenizer",
        (),
        {"vocab_size": 5, "unk_token_id": 1, "encode": lambda *_args, **_kwargs: [1, 1]},
    )()
    model_config = type(
        "Config",
        (),
        {"vocab_size": 30_522, "id2label": {0: "human_written", 1: "ai_generated"}},
    )()

    with pytest.raises(ModelUnavailableError, match="vocabulary size 5"):
        validate_transformer_contract(tokenizer, model_config)


def test_transformer_contract_accepts_consistent_labels_and_vocabulary() -> None:
    tokenizer = type(
        "Tokenizer",
        (),
        {"vocab_size": 30_522, "unk_token_id": 1, "encode": lambda *_args, **_kwargs: [101, 2034]},
    )()
    model_config = type(
        "Config",
        (),
        {"vocab_size": 30_522, "id2label": {0: "human_written", 1: "ai_generated"}},
    )()

    validate_transformer_contract(tokenizer, model_config)


def test_transformer_contract_rejects_reversed_label_mapping() -> None:
    tokenizer = type(
        "Tokenizer",
        (),
        {"vocab_size": 30_522, "unk_token_id": 1, "encode": lambda *_args, **_kwargs: [101, 2034]},
    )()
    model_config = type(
        "Config",
        (),
        {"vocab_size": 30_522, "id2label": {0: "ai_generated", 1: "human_written"}},
    )()

    with pytest.raises(ModelUnavailableError, match="0=human_written"):
        validate_transformer_contract(tokenizer, model_config)
