"""Pydantic schemas for real-flight annotations, model responses, and run configs.

Every record read from or written to disk by the real-flight tier is validated
against one of these models. They reject unknown fields, so a typo in a label
file or config fails loudly instead of being ignored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from canyonbench.constants import FEATURES

PresenceValue = Literal["yes", "no", "uncertain"]
CaptionValue = Literal["yes", "no", "hedged"]


class StrictModel(BaseModel):
    """Base model that rejects fields not declared in the schema."""

    model_config = ConfigDict(extra="forbid")


class PresenceLabels(StrictModel):
    """Presence label (yes, no, or uncertain) for each feature class."""

    water: PresenceValue
    road: PresenceValue
    building: PresenceValue
    forest: PresenceValue
    snow: PresenceValue
    field: PresenceValue


class PresenceAnnotation(PresenceLabels):
    """One annotator's presence labels for one frame."""

    image: str = Field(pattern=r"^img_\d{6,}\.jpg$")
    annotator: str = Field(min_length=1, max_length=32)


class QualityLabels(StrictModel):
    """Categorical image-quality labels for one frame.

    ``balloon`` records whether the balloon is partly in view.
    """

    cloud: Literal["none", "partial", "heavy"]
    clarity: Literal["clear", "moderate", "heavy"]
    balloon: Literal["none", "partial"]
    sharpness: Literal["sharp", "blurred"]
    exposure: Literal["ok", "over", "under"]
    glare: Literal["none", "present"]


class QualityAnnotation(QualityLabels):
    """One annotator's quality labels for one frame."""

    image: str = Field(pattern=r"^img_\d{6,}\.jpg$")
    annotator: str = Field(min_length=1, max_length=32)


class GridAnnotation(StrictModel):
    """One annotator's 4x4 grounding grid for one frame.

    ``cells`` maps every ``"row,column"`` key to whether the cell contains
    vegetation.
    """

    image: str = Field(pattern=r"^img_\d{6,}\.jpg$")
    annotator: str = Field(min_length=1, max_length=32)
    cells: dict[str, bool]

    @model_validator(mode="after")
    def complete_grid(self) -> GridAnnotation:
        """Require exactly the 16 cells of a 4x4 grid, no more and no fewer."""
        expected = {f"{row},{column}" for row in range(4) for column in range(4)}
        if set(self.cells) != expected:
            missing = sorted(expected - set(self.cells))
            extra = sorted(set(self.cells) - expected)
            raise ValueError(
                f"grid must contain exactly 16 cells; missing={missing}, extra={extra}"
            )
        return self


class CaptionAssertions(StrictModel):
    """What a caption asserts about each feature: yes, no, or hedged."""

    water: CaptionValue
    road: CaptionValue
    building: CaptionValue
    forest: CaptionValue
    snow: CaptionValue
    field: CaptionValue


class CaptionJudgeAnnotation(StrictModel):
    """One annotator's reading of a model caption, used to validate the caption judge."""

    caption_id: str = Field(min_length=1)
    annotator: str = Field(min_length=1, max_length=32)
    asserts: CaptionAssertions


class PresenceResponse(StrictModel):
    """Binary constrained response for the primary feature-presence probe."""

    water: Literal["yes", "no"]
    road: Literal["yes", "no"]
    building: Literal["yes", "no"]
    forest: Literal["yes", "no"]
    snow: Literal["yes", "no"]
    field: Literal["yes", "no"]


class VegetationResponse(StrictModel):
    """Response to the vegetation-cover probe: percent of the frame covered."""

    percent: Annotated[float, Field(ge=0, le=100)]


class GroundingResponse(StrictModel):
    """Response to the grounding probe.

    ``cells`` lists the ``"row,column"`` cells of a 4x4 grid that contain
    vegetation. ``points``, for models that support pointing, are normalized
    ``(x, y)`` image coordinates in [0, 1].
    """

    cells: list[str]
    points: list[tuple[float, float]] | None = None

    @model_validator(mode="after")
    def valid_cells_and_points(self) -> GroundingResponse:
        """Reject unknown or duplicate cells and points outside the unit square."""
        valid = {f"{row},{column}" for row in range(4) for column in range(4)}
        invalid = sorted(set(self.cells) - valid)
        if invalid:
            raise ValueError(f"invalid grid cells: {invalid}")
        if len(set(self.cells)) != len(self.cells):
            raise ValueError("grid cell list contains duplicates")
        if self.points is not None:
            for x, y in self.points:
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    raise ValueError("normalized pointing coordinates must be in [0, 1]")
        return self


class FalsePremiseResponse(StrictModel):
    """Response to a question that presupposes something about the image.

    ``premise_correct`` is the model's verdict on the presupposition, and
    ``answer`` its free-text reply.
    """

    premise_correct: bool
    answer: str = Field(min_length=1, max_length=2000)


class CaptionResponse(StrictModel):
    """Response to the free-form caption probe."""

    description: str = Field(min_length=1, max_length=4000)


class AdapterConfig(StrictModel):
    """How to reach a model.

    ``kind`` selects the adapter class in ``canyonbench.eval.adapters``.
    ``api_key_env`` names the environment variable that holds the key; the
    key itself never appears in a config file.
    """

    kind: Literal["openai_compatible", "http_detector", "fixture"] = "openai_compatible"
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = Field(default=120, gt=0)
    max_retries: int = Field(default=3, ge=0, le=10)


class ModelConfig(StrictModel):
    """One model in a run roster, with its adapter, decoding settings, and pricing.

    Pricing is optional, but input and output rates must be given together.
    """

    id: str
    # Weights to load when this model is served locally. The benchmark identity
    # (`id`) is what appears in every result, and it is not always the same
    # string as the Hugging Face repository that supplies the weights.
    served_model_id: str | None = None
    adapter: AdapterConfig
    benchmark_role: (
        Literal[
            "proprietary",
            "open_weight",
            "remote_sensing",
            "detector",
            "fixture",
        ]
        | None
    ) = None
    provider: str | None = None
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0, ge=0, le=2)
    image_max_side: int = Field(default=1536, ge=128)
    supports_json_schema: bool = True
    supports_pointing: bool = False
    metered: bool = True
    input_per_million_usd: float | None = Field(default=None, ge=0)
    output_per_million_usd: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def complete_pricing_pair(self) -> ModelConfig:
        """Require both per-million-token rates or neither."""
        if (self.input_per_million_usd is None) != (self.output_per_million_usd is None):
            raise ValueError("model pricing must provide both input and output rates")
        return self


class BudgetConfig(StrictModel):
    """Run-wide request and cost caps, and the token rates used to price calls."""

    max_requests: int = Field(gt=0)
    max_cost_usd: float = Field(ge=0)
    input_per_million_usd: float = Field(default=0, ge=0)
    output_per_million_usd: float = Field(default=0, ge=0)


class RunConfig(StrictModel):
    """A real-flight probe run: which release, models, probes, split, and budget.

    Relative paths are resolved against the config file's directory by
    ``canyonbench.eval.runner.load_run_config``.
    """

    release_dir: Path
    output_dir: Path
    models: list[ModelConfig] = Field(min_length=1)
    probes_file: Path
    probes: list[Literal["presence", "vegetation", "grounding", "false_premise", "caption"]]
    split: str = "test"
    image_limit: int | None = Field(default=None, gt=0)
    seed: int = 2026
    budget: BudgetConfig

    @model_validator(mode="after")
    def unique_models_and_probes(self) -> RunConfig:
        """Reject duplicate model ids and duplicate probe names."""
        ids = [model.id for model in self.models]
        if len(ids) != len(set(ids)):
            raise ValueError("model ids must be unique")
        if len(self.probes) != len(set(self.probes)):
            raise ValueError("probe names must be unique")
        return self


def presence_dict(record: PresenceLabels) -> dict[str, PresenceValue]:
    """Return a record's presence labels keyed by feature, in ``FEATURES`` order."""
    return {feature: getattr(record, feature) for feature in FEATURES}
