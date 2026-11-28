"""Master experiment metadata schema.

Two levels of schema are defined, matching how the data is actually
produced and consumed:

- :class:`RunMetadata` — one record per experiment run (training or
  evaluation invocation). Captures everything needed to reproduce the run:
  seed, configs, checkpoint identifier, git commit, and runtime environment.
  Saved once, at run start, to
  ``outputs/logs/<run_id>/run_metadata.json``.

- :class:`PerImageRecord` — one row per (image, corruption level, lesion
  type) evaluated within a run. This is the "master experiment metadata
  schema" requested for the study: it is the row schema of the per-image
  results table saved to
  ``outputs/metrics/<run_id>/per_image_results.parquet``. Rows carry the
  ``run_id`` foreign key back to their :class:`RunMetadata` so a table can be
  analyzed on its own while remaining traceable to full provenance.

Both are pydantic models so malformed records fail fast (at write time) with
a precise validation error, rather than silently corrupting downstream
aggregate analysis.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class LesionType(str, Enum):
    """The four IDRiD/DDR lesion classes. A row with ``lesion_type=None`` in
    :class:`PerImageRecord` denotes a whole-image (non-lesion-specific)
    record, e.g. global reconstruction quality only."""

    MICROANEURYSMS = "MA"
    HEMORRHAGES = "HE"
    HARD_EXUDATES = "EX"
    SOFT_EXUDATES = "SE"


class DatasetName(str, Enum):
    IDRID = "IDRiD"
    DDR = "DDR"


class SplitName(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class SamplerName(str, Enum):
    DDPM = "ddpm"
    DDIM = "ddim"


class RunMetadata(BaseModel):
    """Run-level provenance, saved once per experiment run.

    Field groups mirror the reproducibility requirements: identity/time,
    randomness, configuration snapshots, checkpoint identity, and
    code/runtime provenance.
    """

    model_config = ConfigDict(extra="forbid")

    # Identity / bookkeeping
    run_id: str
    run_type: str = Field(description="e.g. 'train', 'evaluate', 'analysis'")
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    notes: Optional[str] = None

    # Randomness
    seed: int
    deterministic: bool = True

    # Dataset
    dataset: DatasetName
    split_config: dict[str, Any] = Field(
        description="Resolved split definition, e.g. split file path + hash, "
        "or explicit patient/image ID lists per split."
    )

    # Configuration snapshots (resolved, fully-expanded YAML -> dict)
    model_config_snapshot: dict[str, Any]
    preprocessing_config_snapshot: dict[str, Any]
    diffusion_config_snapshot: dict[str, Any]

    # Checkpoint
    checkpoint_id: Optional[str] = Field(
        default=None, description="Identifier of the model checkpoint used/produced; "
        "None for a training run that has not yet saved one."
    )

    # Code / environment provenance
    git_commit_hash: Optional[str] = None
    git_branch: Optional[str] = None
    git_dirty: Optional[bool] = None
    environment: dict[str, Any] = Field(description="Output of src.utils.env_utils.capture_environment()")


class PerImageRecord(BaseModel):
    """One row of the master per-image results table.

    This is the schema referenced throughout the study design: it carries
    everything needed to later compute and plot Q_global(t), R_F(t), and
    U_F(t) without re-running inference, and to trace any row back to its
    run via ``run_id``.
    """

    model_config = ConfigDict(extra="forbid")

    # Provenance linkage
    run_id: str

    # Patient / image identity
    image_id: str
    patient_id: str
    dataset: DatasetName
    split: SplitName

    # Lesion context (None = whole-image / non-lesion-specific record)
    lesion_type: Optional[LesionType] = None

    # Corruption / diffusion time axis
    corruption_level: float = Field(description="Forward corruption level t, in [0, 1] "
        "or in the sampler's native step index; document units in the run's diffusion config.")
    log_snr: Optional[float] = Field(default=None, description="log signal-to-noise ratio at "
        "corruption_level, if the noise schedule makes this available in closed form.")

    # Randomness (per-record, may repeat across records sharing one forward/reverse draw)
    forward_noise_seed: int
    reverse_sampling_seed: int

    # Model identity
    model: str = Field(description="Model/architecture identifier, e.g. config name.")
    sampler: SamplerName
    checkpoint: str = Field(description="Checkpoint identifier used for this record.")

    # Metrics (open-ended dicts; concrete keys come from the metric registries
    # in src.metrics so new metrics never require a schema migration)
    global_metrics: dict[str, float] = Field(default_factory=dict)
    lesion_metrics: dict[str, float] = Field(default_factory=dict)
    uncertainty_metrics: dict[str, float] = Field(default_factory=dict)

    def check_finite_metrics(self) -> None:
        """Raise ValueError if any recorded metric is NaN/Inf.

        Metrics are computed upstream under :func:`src.utils.checks.check_finite`
        on raw tensors; this is a second, schema-level guard so a bad float
        can never silently enter the results table.
        """
        import math

        for group_name in ("global_metrics", "lesion_metrics", "uncertainty_metrics"):
            group = getattr(self, group_name)
            for key, value in group.items():
                if value is None:
                    continue
                if math.isnan(value) or math.isinf(value):
                    raise ValueError(
                        f"{group_name}['{key}'] is not finite ({value}) for "
                        f"image_id={self.image_id}, run_id={self.run_id}"
                    )
