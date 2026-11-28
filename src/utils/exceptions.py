"""Custom exception types used across the codebase.

Keeping these distinct (rather than raising bare ``ValueError``/``RuntimeError``)
lets callers catch and log specific failure modes without guessing from message
text, and lets tests assert on exact failure classes.
"""


class ProjectError(Exception):
    """Base class for all project-specific errors."""


class ConfigValidationError(ProjectError):
    """Raised when a YAML config fails schema validation."""


class DataCorruptionError(ProjectError):
    """Raised when an input sample fails integrity checks (e.g. unreadable,
    wrong shape, wrong dtype, or fails a checksum/manifest check)."""


class NaNInfError(ProjectError):
    """Raised when a tensor/array contains NaN or Inf values where neither is
    permitted (e.g. model inputs, computed metrics)."""


class RunAlreadyExistsError(ProjectError):
    """Raised when an experiment run tries to write into an output directory
    that already exists, to guarantee prior run outputs are never overwritten."""


class MissingDatasetError(ProjectError):
    """Raised when a referenced dataset root/split file is not present on disk."""
