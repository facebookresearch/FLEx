# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Repository paths, resolved from the environment with a checkout-relative fallback.

Import from here instead of writing absolute paths:

    from paths import FLEX_ROOT, DATA_DIR, MODELS_DIR, RESULTS_ROOT

Override any of them by exporting the matching environment variable, or by
writing a .env at the repo root (git-ignored, KEY=VALUE per line).
"""

from __future__ import annotations

import os
from pathlib import Path


def _repo_root() -> Path:
    env = os.environ.get("FLEX_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    # scripts/core/paths.py -> repo root is two levels up.
    return Path(__file__).resolve().parent.parent.parent


FLEX_ROOT: Path = _repo_root()

# Optional per-checkout overrides, never committed. Loaded before the
# definitions below so a .env can set DATA_DIR, MODELS_DIR, etc.
_dotenv = FLEX_ROOT / ".env"
if _dotenv.is_file():
    for _line in _dotenv.read_text().splitlines():
        _line = _line.strip()
        if not _line or _line.startswith("#") or "=" not in _line:
            continue
        _k, _, _v = _line.partition("=")
        os.environ.setdefault(_k.strip(), _v.strip().strip("'\""))


def _d(var: str, default: Path) -> Path:
    v = os.environ.get(var)
    return Path(v).expanduser().resolve() if v else default


DATA_DIR: Path = _d("DATA_DIR", FLEX_ROOT / "data")
MODELS_DIR: Path = _d("MODELS_DIR", FLEX_ROOT / "models")
LOGS_DIR: Path = _d("LOGS_DIR", FLEX_ROOT / "logs")
RESULTS_ROOT: Path = _d("RESULTS_ROOT", FLEX_ROOT / "results")
REPORTS_DIR: Path = _d("REPORTS_DIR", FLEX_ROOT / "reports")

__all__ = [
    "FLEX_ROOT",
    "DATA_DIR",
    "MODELS_DIR",
    "LOGS_DIR",
    "RESULTS_ROOT",
    "REPORTS_DIR",
]
