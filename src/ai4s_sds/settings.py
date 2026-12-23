"""Load runtime settings from config.toml (non-secret) and .env (secrets).

Lookup order for the config file:
  1. path passed to ``load_settings``
  2. environment variable ``AI4S_SDS_CONFIG``
  3. ``./config.toml`` in the current working directory

Relative paths in the config file are resolved against the directory that
contains it, so the program can be started from any working directory.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_DATABASE_URL = "postgresql://postgres:mysecretpassword@localhost:5432/postgres"


class ConfigError(RuntimeError):
    """Configuration is missing or invalid."""


@dataclass(frozen=True)
class ProviderSettings:
    name: str
    api_key_env: str
    base_url: str = ""
    base_url_env: str = ""

    def resolve_api_key(self) -> str:
        key = os.getenv(self.api_key_env, "").strip()
        if not key:
            raise ConfigError(
                f"提供商 '{self.name}' 缺少 API Key：请在 .env 中设置 {self.api_key_env}"
            )
        return key

    def resolve_base_url(self) -> str:
        url = os.getenv(self.base_url_env, "").strip() if self.base_url_env else ""
        url = url or self.base_url.strip()
        if not url:
            hint = self.base_url_env or "base_url"
            raise ConfigError(f"提供商 '{self.name}' 缺少接口地址：请设置 {hint}")
        return url


@dataclass(frozen=True)
class ModelSettings:
    role: str
    provider: str
    model: str
    temperature: float = 0.5
    max_tokens: int = 4096
    timeout: int = 240
    extra_body: dict[str, Any] | None = None


@dataclass(frozen=True)
class EmbeddingSettings:
    provider: str
    model: str
    dimensions: int = 1536


@dataclass(frozen=True)
class PathSettings:
    solvent_data_dir: Path
    output_dir: Path
    log_dir: Path


@dataclass(frozen=True)
class PhysicsSettings:
    engine_url: str
    audit_epochs: int
    target: dict[str, float]
    protect: dict[str, float]


@dataclass(frozen=True)
class SearchSettings:
    max_iterations: int = 10
    max_children_per_node: int = 3
    stop_on_solution: bool = True
    graph_recursion_limit: int = 129
    agent_recursion_limit: int = 192
    use_subagents: bool = False


@dataclass(frozen=True)
class MemorySettings:
    namespace: str = ""
    history_table: str = "experiment_history"
    collection: str = "agent_long_term_memory"
    experience_min_score: int = 8
    recall_top_k: int = 3

    def collection_name(self, base: str | None = None) -> str:
        name = base or self.collection
        return f"{name}_{self.namespace}" if self.namespace else name


@dataclass(frozen=True)
class Settings:
    config_path: Path
    paths: PathSettings
    physics: PhysicsSettings
    search: SearchSettings
    memory: MemorySettings
    providers: dict[str, ProviderSettings]
    models: dict[str, ModelSettings]
    embedding: EmbeddingSettings
    database_url: str = field(repr=False, default=DEFAULT_DATABASE_URL)

    def model(self, role: str) -> ModelSettings:
        try:
            return self.models[role]
        except KeyError:
            raise ConfigError(f"config.toml 中缺少 [models.{role}]") from None

    def provider(self, name: str) -> ProviderSettings:
        try:
            return self.providers[name]
        except KeyError:
            raise ConfigError(f"config.toml 中缺少 [providers.{name}]") from None


_REQUIRED_ROLES = (
    "generator", "critic", "critic_fallback", "recaller", "reviewer", "strategy",
)


def _parse(raw: dict[str, Any], config_path: Path) -> Settings:
    base = config_path.parent

    def path(value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (base / p).resolve()

    try:
        paths_raw = raw.get("paths", {})
        paths = PathSettings(
            solvent_data_dir=path(paths_raw.get("solvent_data_dir", "data/solvents")),
            output_dir=path(paths_raw.get("output_dir", "outputs")),
            log_dir=path(paths_raw.get("log_dir", "logs")),
        )

        phys = raw["physics"]
        physics = PhysicsSettings(
            engine_url=phys.get("engine_url", "http://127.0.0.1:8000").rstrip("/"),
            audit_epochs=int(phys.get("audit_epochs", 1200)),
            target={k: float(phys["target"][k]) for k in ("dD", "dP", "dH", "r0")},
            protect={k: float(phys["protect"][k]) for k in ("dD", "dP", "dH", "safe_zone")},
        )

        search = SearchSettings(**raw.get("search", {}))
        memory = MemorySettings(**raw.get("memory", {}))

        providers = {
            name: ProviderSettings(name=name, **cfg)
            for name, cfg in raw.get("providers", {}).items()
        }
        models = {
            role: ModelSettings(role=role, **cfg) for role, cfg in raw.get("models", {}).items()
        }
        embedding = EmbeddingSettings(**raw["embedding"])
    except KeyError as exc:
        raise ConfigError(f"{config_path}: 缺少配置项 {exc}") from None
    except TypeError as exc:
        raise ConfigError(f"{config_path}: 配置项有误: {exc}") from None

    missing = [r for r in _REQUIRED_ROLES if r not in models]
    if missing:
        raise ConfigError(f"{config_path}: 缺少模型配置 {', '.join(f'[models.{r}]' for r in missing)}")
    for m in [*models.values()]:
        if m.provider not in providers:
            raise ConfigError(f"[models.{m.role}] 引用了未定义的提供商 '{m.provider}'")
    if embedding.provider not in providers:
        raise ConfigError(f"[embedding] 引用了未定义的提供商 '{embedding.provider}'")

    return Settings(
        config_path=config_path,
        paths=paths,
        physics=physics,
        search=search,
        memory=memory,
        providers=providers,
        models=models,
        embedding=embedding,
        database_url=os.getenv("DATABASE_URL", "").strip() or DEFAULT_DATABASE_URL,
    )


_settings: Settings | None = None


def _find_config(path: str | os.PathLike | None) -> Path:
    candidate = path or os.getenv("AI4S_SDS_CONFIG") or "config.toml"
    p = Path(candidate).expanduser().resolve()
    if not p.is_file():
        raise ConfigError(
            f"找不到配置文件 {p}。请在项目根目录运行，或用 --config / AI4S_SDS_CONFIG 指定。"
        )
    return p


def load_settings(path: str | os.PathLike | None = None) -> Settings:
    """Load (or reload) settings and make them the process-wide default."""
    global _settings
    config_path = _find_config(path)
    # .env next to config.toml first, then the working directory; real
    # environment variables always win.
    load_dotenv(config_path.parent / ".env", override=False)
    load_dotenv(override=False)
    with open(config_path, "rb") as f:
        raw = tomllib.load(f)
    _settings = _parse(raw, config_path)
    return _settings


def get_settings() -> Settings:
    """Return the loaded settings, loading the default config on first use."""
    return _settings if _settings is not None else load_settings()
