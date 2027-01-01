"""Settings: defaults, then arxiv-digest.toml, then command-line flags (the last one wins)."""

import tomllib
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from arxiv_digest.render import format_for

CONFIG_FILE = Path("arxiv-digest.toml")
EXAMPLE = files("arxiv_digest").joinpath("example-config.toml")


class ConfigError(ValueError):
    pass


class Config(BaseModel):
    # forbid: a typo such as `max_paper = 3` is an error, not a setting silently ignored
    model_config = ConfigDict(extra="forbid")

    categories: list[str] = Field(default=["cs.LG"], min_length=1)
    max_papers: int = Field(default=5, ge=1)
    interests: list[str] = []
    pool: int = Field(default=50, ge=1, le=1000)
    outputs: list[Path] = []
    email: bool = False
    slack: bool = False
    dedup: bool = False
    seen_file: Path = Path(".cache/seen.json")
    seen_days: int = Field(default=30, ge=1)
    cache_dir: Path = Path(".cache")

    @field_validator("outputs")
    @classmethod
    def known_suffixes(cls, outputs: list[Path]) -> list[Path]:
        for path in outputs:
            format_for(path)  # raises ValueError on .txt, .pdf, ...
        return outputs


def _describe(err: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'config'}: {e['msg']}" for e in err.errors())


def load_config(path: Path | None = None, overrides: dict | None = None) -> Config:
    """Read `path` (or ./arxiv-digest.toml if it exists, or nothing), then apply `overrides` (set flags only)."""
    if path is not None and not path.exists():
        raise ConfigError(f"{path}: no such file")
    path = path or (CONFIG_FILE if CONFIG_FILE.exists() else None)
    values = {}
    if path is not None:
        try:
            values = tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as err:
            raise ConfigError(f"{path}: {err}") from err
    try:
        return Config.model_validate(values | (overrides or {}))
    except ValidationError as err:
        raise ConfigError(f"{path or 'flags'}: {_describe(err)}") from err


def write_example(path: Path = CONFIG_FILE, force: bool = False) -> Path:
    if path.exists() and not force:
        raise ConfigError(f"{path} already exists (use --force to overwrite)")
    path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    return path
