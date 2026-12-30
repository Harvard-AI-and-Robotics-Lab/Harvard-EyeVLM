"""Shared utilities used by `src/` modules and `training/scripts/`.

Kept deliberately small: a dependency-import helper, distributed-rank-aware
logging, and a model-loading-error hint helper. Anything more domain-specific
belongs in `caption_utils.py` (dataset side) or its own training-side module.
"""
from __future__ import annotations

import os
import sys


def require(package: str, import_name: str | None = None):
    """Import `package` (or `import_name` if its install/import names differ),
    or exit with a friendly install hint.

    Used at module top-level in scripts that have hard runtime dependencies
    (torch, transformers, peft, pyyaml, …).
    """
    try:
        return __import__(import_name or package)
    except ImportError as exc:
        raise SystemExit(
            f"Missing dependency: {package}. Install it in this environment first."
        ) from exc


def distributed_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def distributed_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def is_main_process() -> bool:
    """True for rank 0 (and for non-distributed runs)."""
    return distributed_rank() == 0


def log(message: str) -> None:
    """Print only from the main process. Safe in distributed/Accelerate runs."""
    if is_main_process():
        print(message, flush=True)


def raise_model_loading_help(
    error: RuntimeError,
    model_name: str,
    *,
    backend: str | None = None,
    extra_hints: list[str] | None = None,
) -> None:
    """Re-raise a model-loading error with environment-tuning hints when it
    matches the known Transformers automatic-weight-conversion failure mode.

    For unrelated errors, re-raises the original exception unchanged so the
    caller still sees the real traceback.
    """
    message = str(error)
    if "automatic conversion of the weights" not in message:
        raise error
    backend_suffix = f" with backend={backend}" if backend else ""
    lines = [
        f"Transformers failed while loading {model_name}{backend_suffix}.",
        "The failure happened in Transformers' automatic weight-conversion path.",
        "This is commonly an environment/version issue with Gemma/MedGemma checkpoints, not a data/dataset issue.",
        "Recommended fix: use a stable Transformers 4.54.x/4.55.x environment for MedGemma.",
    ]
    if extra_hints:
        lines.extend(extra_hints)
    lines.extend(["Original error:", message])
    raise RuntimeError("\n".join(lines)) from error
