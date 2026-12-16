"""Request and response models used by the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_TEXT_LENGTH = 10_000


class HealthResponse(BaseModel):
    """Small status payload for health checks."""

    status: Literal["ok"]
    service: str


class DetectionRequest(BaseModel):
    """Text and selected binary detector submitted by the dashboard."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)
    model: Literal["baseline", "transformer", "multigen_logistic", "multigen_svm", "multigen_transformer", "final_distilbert"] = "baseline"


class ModelScore(BaseModel):
    """Normalized model output for display, explicitly not a calibrated probability."""

    value: float | None = Field(default=None, ge=0.0, le=1.0)
    predicted_class: Literal["ai_generated", "human_written"]
    method: Literal["logistic_regression_predict_proba", "linear_svc_sigmoid_for_display", "transformer_softmax", "not_applicable"]
    description: str


class RepeatedPhrase(BaseModel):
    phrase: str
    count: int = Field(ge=2)


class TextAnalysis(BaseModel):
    word_count: int = Field(ge=0)
    character_count: int = Field(ge=0)
    sentence_count: int = Field(ge=0)
    average_sentence_length: float = Field(ge=0.0)
    paragraph_count: int = Field(ge=0)
    repeated_phrases: list[RepeatedPhrase]


class SourceAnalysis(BaseModel):
    available: bool
    status: Literal["unsupported", "available"]
    most_likely_source: str
    estimated_scores: list[dict[str, object]]
    supported_categories: list[str]
    message: str


class DetectionResponse(BaseModel):
    """Binary result, readable score, text summary, and separate explanation."""

    predicted_label: Literal["ai_generated", "human_written"]
    model_id: str
    score: float
    score_type: Literal["logistic_regression_decision_margin", "linear_svm_decision_margin", "transformer_logit_margin"]
    score_description: str
    threshold: float | None = None
    limitations: list[str] = Field(default_factory=list)
    model_score: ModelScore
    explanation: dict[str, object] | None = None
    text_analysis: TextAnalysis
    source_analysis: SourceAnalysis



