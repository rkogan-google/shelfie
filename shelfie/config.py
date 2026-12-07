"""Configuration management for Shelfie."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from repo root if present (never overrides explicit environment variables).
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ShelfieConfig:
    """Runtime settings for Shelfie agents, model routing, storage, memory, HITL, and tracing."""

    model_name: str
    fast_model_name: str
    reasoning_model_name: str
    db_path: Path
    seed_pantry_path: Path
    recipes_path: Path
    default_budget_usd: float
    approval_threshold_usd: float
    use_mcp: bool
    memory_backend: str
    vertex_agent_engine_id: str
    google_cloud_project: str
    google_cloud_location: str
    trace_exporter: str
    trace_file: Path
    otlp_endpoint: str
    max_refinement_iterations: int
    max_tool_results: int


def load_config() -> ShelfieConfig:
    """Build a fresh ShelfieConfig from current environment variables."""
    default_db = PROJECT_ROOT / "data" / "shelfie.db"
    default_trace_file = PROJECT_ROOT / "traces.jsonl"

    base_model = os.getenv("SHELFIE_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash"
    fast_model = os.getenv("SHELFIE_FAST_MODEL", base_model).strip() or base_model
    reasoning_model = (
        os.getenv("SHELFIE_REASONING_MODEL", "gemini-3.8-pro").strip() or "gemini-3.8-pro"
    )

    return ShelfieConfig(
        model_name=fast_model,
        fast_model_name=fast_model,
        reasoning_model_name=reasoning_model,
        db_path=Path(os.getenv("SHELFIE_DB_PATH", str(default_db))),
        seed_pantry_path=Path(
            os.getenv("SHELFIE_SEED_PANTRY_PATH", str(PROJECT_ROOT / "data" / "seed_pantry.json"))
        ),
        recipes_path=Path(
            os.getenv("SHELFIE_RECIPES_PATH", str(PROJECT_ROOT / "data" / "recipes.json"))
        ),
        default_budget_usd=float(os.getenv("SHELFIE_DEFAULT_BUDGET_USD", "75.0")),
        approval_threshold_usd=float(os.getenv("SHELFIE_APPROVAL_THRESHOLD_USD", "30.0")),
        use_mcp=_env_bool("SHELFIE_USE_MCP", default=False),
        memory_backend=os.getenv("SHELFIE_MEMORY_BACKEND", "in_memory").strip().lower(),
        vertex_agent_engine_id=os.getenv("VERTEX_AGENT_ENGINE_ID", "").strip(),
        google_cloud_project=os.getenv("GOOGLE_CLOUD_PROJECT", "").strip(),
        google_cloud_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1").strip(),
        trace_exporter=os.getenv("SHELFIE_TRACE_EXPORTER", "jsonl").strip().lower(),
        trace_file=Path(os.getenv("SHELFIE_TRACE_FILE", str(default_trace_file))),
        otlp_endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip(),
        max_refinement_iterations=int(os.getenv("SHELFIE_MAX_REFINEMENT_ITERATIONS", "3")),
        max_tool_results=int(os.getenv("SHELFIE_MAX_TOOL_RESULTS", "10")),
    )
