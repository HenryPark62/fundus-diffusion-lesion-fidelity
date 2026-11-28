"""Git provenance capture.

Experiment metadata should record the exact commit the run was produced
from. If the working directory is not a git repository, or git is not
installed, these functions degrade to ``None``/``False`` rather than raising,
since provenance capture must never block a run from executing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def _run_git(args: list[str], cwd: str | Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def get_git_commit_hash(cwd: str | Path | None = None) -> str | None:
    """Return the full HEAD commit hash, or None if unavailable."""
    return _run_git(["rev-parse", "HEAD"], cwd=cwd)


def get_git_branch(cwd: str | Path | None = None) -> str | None:
    """Return the current branch name, or None if unavailable (e.g. detached
    HEAD returns 'HEAD')."""
    return _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd)


def has_uncommitted_changes(cwd: str | Path | None = None) -> bool | None:
    """Return True if the working tree has uncommitted changes, False if
    clean, or None if this is not a git repository. A run produced from a
    dirty tree is still valid but must be flagged in its metadata, since the
    recorded commit hash alone would not fully reconstruct the code state."""
    status = _run_git(["status", "--porcelain"], cwd=cwd)
    if status is None:
        return None
    return len(status) > 0


def get_git_provenance(cwd: str | Path | None = None) -> dict:
    """Convenience bundle of all git provenance fields for embedding directly
    into run metadata."""
    return {
        "git_commit_hash": get_git_commit_hash(cwd=cwd),
        "git_branch": get_git_branch(cwd=cwd),
        "git_dirty": has_uncommitted_changes(cwd=cwd),
    }
