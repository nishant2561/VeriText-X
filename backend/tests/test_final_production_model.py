"""Small local tests for the all-source production model wrapper."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from app.ml.final_production_model import (
    AI_LOGIT_THRESHOLD,
    MODEL_ID,
    FinalProductionDetector,
    load_final_production_detector,
)
from app.ml.model import ModelUnavailableError


class Scalar(float):
    def item(self):
        return float(self)

    def detach(self):
        return self

    def cpu(self):
        return self

    def __sub__(self, other):
        return Scalar(float(self) - float(other))


class Tensor:
    def to(self, _device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self


class Logits:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return self.values[index]


class BatchedLogits:
    def __init__(self, human, ai):
        self.vector = Logits([Scalar(human), Scalar(ai)])

    def __getitem__(self, index):
        assert index == 0
        return self.vector


class FakeModel:
    def __init__(self, human=0.0, ai=4.0):
        self.human, self.ai = human, ai

    def __call__(self, **_inputs):
        return SimpleNamespace(logits=BatchedLogits(self.human, self.ai))

    def eval(self):
        return self


class FakeTokenizer:
    def __call__(self, _text, **_options):
        return {"input_ids": Tensor()}


class FakeTorch:
    def inference_mode(self):
        return nullcontext()


def test_prediction_uses_validation_threshold_and_disclaims_probability(monkeypatch):
    monkeypatch.setattr(
        "app.ml.final_production_model.TransformerDetector.explain",
        lambda *_args, **_kwargs: {"available": False, "method": "integrated_gradients", "summary": "Unavailable", "features": []},
    )
    detector = FinalProductionDetector(FakeTokenizer(), FakeModel(ai=AI_LOGIT_THRESHOLD), FakeTorch(), "cpu")

    result = detector.predict("A locally supplied sample.")

    assert result["predicted_label"] == "ai_generated"
    assert result["model_id"] == MODEL_ID
    assert result["score"] == pytest.approx(AI_LOGIT_THRESHOLD)
    assert result["threshold"] == AI_LOGIT_THRESHOLD
    assert result["model_score"]["value"] is None
    assert "not a probability" in result["score_description"]
    assert result["source_analysis"]["available"] is False


def test_prediction_below_cutoff_is_human(monkeypatch):
    monkeypatch.setattr(
        "app.ml.final_production_model.TransformerDetector.explain",
        lambda *_args, **_kwargs: {"available": False, "method": "integrated_gradients", "summary": "Unavailable", "features": []},
    )
    detector = FinalProductionDetector(FakeTokenizer(), FakeModel(ai=AI_LOGIT_THRESHOLD - 0.01), FakeTorch(), "cpu")
    assert detector.predict("Short sample.")["predicted_label"] == "human_written"


def test_missing_checkpoint_has_clear_error(tmp_path):
    with pytest.raises(ModelUnavailableError, match="files are missing"):
        load_final_production_detector(tmp_path / "missing")


def test_loader_uses_cpu_when_cuda_is_unavailable(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    calls = {"cuda": 0, "device": None}

    class FakeLoadedModel(FakeModel):
        config = SimpleNamespace(vocab_size=10, id2label={0: "human_written", 1: "ai_generated"})

        def to(self, device):
            calls["device"] = device
            return self

    class FakeLoadedTokenizer(FakeTokenizer):
        vocab_size = 10
        unk_token_id = 1

        def encode(self, *_args, **_kwargs):
            return [2, 3]

    class Device:
        def __init__(self, name):
            self.type = name

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: calls.update(cuda=calls["cuda"] + 1) or False),
        device=Device,
        inference_mode=lambda: nullcontext(),
    )
    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: FakeLoadedTokenizer()),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: FakeLoadedModel()),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    detector = load_final_production_detector(tmp_path)

    assert detector.device.type == "cpu"
    assert calls["device"].type == "cpu"
    assert calls["cuda"] == 1
