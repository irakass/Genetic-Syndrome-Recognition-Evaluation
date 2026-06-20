"""Resolve paths relative to GestaltMML-Experiments repo root."""
from __future__ import annotations

from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parent


def repo_path(*parts: str) -> Path:
    return REPO_ROOT.joinpath(*parts)


def pkg_path(*parts: str) -> Path:
    return PKG_DIR.joinpath(*parts)


def rel_repo_path(path: Path) -> str:
    """Path relative to repo root for portable JSON logs."""
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)
