"""Configuration: configs/default.toml merged with an optional override file and .env."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.toml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config(dict):
    """A nested dict with helpers. ``cfg["two_tower"]["dim"]`` or ``cfg.section("two_tower")``."""

    root: Path = PROJECT_ROOT

    def section(self, name: str) -> dict[str, Any]:
        return self.get(name, {})

    def path(self, key: str) -> Path:
        """Resolve a [paths] entry against the project root (absolute paths pass through)."""
        p = Path(self["paths"][key])
        return p if p.is_absolute() else self.root / p


def load_config(override: str | os.PathLike | dict | None = None, root: Path | None = None) -> Config:
    """Load defaults, then merge ``override`` (a TOML path or a dict), then load .env."""
    with open(DEFAULT_CONFIG, "rb") as f:
        data = tomllib.load(f)
    if isinstance(override, dict):
        data = _deep_merge(data, override)
    elif override:
        with open(override, "rb") as f:
            data = _deep_merge(data, tomllib.load(f))
    cfg = Config(data)
    cfg.root = Path(root) if root else PROJECT_ROOT
    _load_dotenv(cfg.root / ".env")
    return cfg


def _load_dotenv(path: Path) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a dependency, but stay usable without it
        return
    if path.exists():
        load_dotenv(path, override=False)


def mal_client_id() -> str:
    """The MAL API client ID from the environment (.env). Raises if missing."""
    cid = os.environ.get("MAL_CLIENT_ID", "").strip()
    if not cid:
        raise RuntimeError("MAL_CLIENT_ID is not set. Copy .env.example to .env and fill it in.")
    return cid
