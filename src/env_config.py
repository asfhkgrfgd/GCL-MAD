"""Load run settings from `env/<api_model>.env`."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_DIR = ROOT / "env"
DEFAULT_API_MODEL = "gpt-5-mini"


def resolve_under_project_root(path: str) -> str:
    """Resolve relative paths (e.g. out/) against project root, not cwd."""
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT / p).resolve())


def list_env_api_models() -> list[str]:
    """Return available API config names from env/*.env (filename stem)."""
    if not ENV_DIR.is_dir():
        return []
    return sorted(path.stem for path in ENV_DIR.glob("*.env"))


def env_file_for_api_model(api_model: str) -> Path:
    return ENV_DIR / f"{api_model}.env"


def load_api_env(api_model: str) -> Path:
    """Load `env/<api_model>.env` into os.environ. Shell env vars take precedence."""
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ImportError(
            "python-dotenv is required. Install with: pip install python-dotenv"
        ) from exc

    env_file = env_file_for_api_model(api_model)
    if not env_file.is_file():
        known = ", ".join(list_env_api_models()) or "(none)"
        raise FileNotFoundError(
            f"Missing config file: {env_file}\n"
            f"Create env/{api_model}.env or choose from: {known}"
        )

    load_dotenv(env_file, override=False)
    return env_file


def env_str(key: str, default: str | None = None) -> str | None:
    value = os.getenv(key)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def env_int(key: str, default: int) -> int:
    raw = env_str(key)
    if raw is None:
        return default
    return int(raw)


def env_float(key: str, default: float) -> float:
    raw = env_str(key)
    if raw is None:
        return default
    return float(raw)


def hf_hub_endpoint() -> str | None:
    """HuggingFace Hub base URL from the active env file."""
    return env_str("HF_HUB_ENDPOINT") or env_str("HF_ENDPOINT")


def apply_runtime_env() -> None:
    endpoint = hf_hub_endpoint()
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
        os.environ["HF_HUB_ENDPOINT"] = endpoint
    token = env_str("HF_TOKEN") or env_str("HUGGING_FACE_HUB_TOKEN")
    if token:
        os.environ.setdefault("HF_TOKEN", token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)


def configure_args_from_api_env(args, api_model: str) -> Path:
    """Load env/<api_model>.env and populate API fields on args."""
    env_file = load_api_env(api_model)
    apply_runtime_env()

    args.api_base_url = env_str("API_BASE_URL", "") or ""
    args.api_key = env_str("API_KEY", "") or ""
    args.api_model = env_str("API_MODEL", api_model) or api_model
    args.api_max_tokens = env_int("API_MAX_TOKENS", 4096)
    args.api_temperature = env_float("API_TEMPERATURE", 1.0)
    args.api_top_p = env_float("API_TOP_P", 0.9)
    args.api_max_retries = env_int("API_MAX_RETRIES", 10)
    args.api_retry_base_delay = env_float("API_RETRY_BASE_DELAY", 2.0)

    if not args.api_key:
        raise ValueError(f"API_KEY is empty in {env_file}")
    if not args.api_base_url:
        raise ValueError(f"API_BASE_URL is empty in {env_file}")

    return env_file
