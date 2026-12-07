"""Persistent household preferences store and ADK MemoryService integration."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from google.adk.memory import (
    BaseMemoryService,
    InMemoryMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.tools import ToolContext
from pydantic import ValidationError

from shelfie.config import ShelfieConfig, load_config
from shelfie.schemas import ToolResponse, UserPreferences

DEFAULT_USER_ID = "default_user"


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    resolved = db_path or load_config().db_path
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_preferences_db(db_path: Path | None = None) -> Path:
    """Ensure the user_preferences table exists in the Shelfie SQLite database."""
    resolved = db_path or load_config().db_path
    with _connect(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_preferences (
                user_id TEXT PRIMARY KEY,
                allergies_json TEXT NOT NULL DEFAULT '[]',
                diet TEXT,
                household_size INTEGER NOT NULL DEFAULT 2,
                weekly_budget_usd REAL NOT NULL DEFAULT 75.0,
                liked_ingredients_json TEXT NOT NULL DEFAULT '[]',
                disliked_ingredients_json TEXT NOT NULL DEFAULT '[]',
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return resolved


def load_preferences_record(
    user_id: str = DEFAULT_USER_ID,
    db_path: Path | None = None,
) -> UserPreferences:
    """Load persisted household preferences for `user_id`, falling back to defaults."""
    cfg = load_config()
    resolved = init_preferences_db(db_path=db_path)
    with _connect(resolved) as conn:
        row = conn.execute(
            """
            SELECT user_id, allergies_json, diet, household_size, weekly_budget_usd,
                   liked_ingredients_json, disliked_ingredients_json
            FROM user_preferences
            WHERE user_id = ?
            """,
            (user_id,),
        ).fetchone()

    if row is None:
        return UserPreferences(
            user_id=user_id,
            weekly_budget_usd=cfg.default_budget_usd,
        )

    return UserPreferences(
        user_id=row["user_id"],
        allergies=json.loads(row["allergies_json"]),
        diet=row["diet"],
        household_size=int(row["household_size"]),
        weekly_budget_usd=float(row["weekly_budget_usd"]),
        liked_ingredients=json.loads(row["liked_ingredients_json"]),
        disliked_ingredients=json.loads(row["disliked_ingredients_json"]),
    )


def upsert_preferences_record(
    prefs: UserPreferences,
    db_path: Path | None = None,
) -> UserPreferences:
    """Persist validated UserPreferences to SQLite."""
    resolved = init_preferences_db(db_path=db_path)
    now_iso = datetime.now(UTC).isoformat()
    with _connect(resolved) as conn:
        conn.execute(
            """
            INSERT INTO user_preferences (
                user_id, allergies_json, diet, household_size, weekly_budget_usd,
                liked_ingredients_json, disliked_ingredients_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                allergies_json = excluded.allergies_json,
                diet = excluded.diet,
                household_size = excluded.household_size,
                weekly_budget_usd = excluded.weekly_budget_usd,
                liked_ingredients_json = excluded.liked_ingredients_json,
                disliked_ingredients_json = excluded.disliked_ingredients_json,
                updated_at = excluded.updated_at
            """,
            (
                prefs.user_id,
                json.dumps(prefs.allergies),
                prefs.diet,
                prefs.household_size,
                prefs.weekly_budget_usd,
                json.dumps(prefs.liked_ingredients),
                json.dumps(prefs.disliked_ingredients),
                now_iso,
            ),
        )
        conn.commit()
    return prefs


def _resolve_user_id(tool_context: ToolContext | None) -> str:
    if tool_context is not None:
        uid = getattr(tool_context, "user_id", None)
        if isinstance(uid, str) and uid.strip():
            return uid.strip()
    return DEFAULT_USER_ID


def _sync_preferences_to_state(
    prefs: UserPreferences,
    tool_context: ToolContext | None,
) -> None:
    if tool_context is None:
        return
    tool_context.state["user_preferences"] = prefs.model_dump()
    tool_context.state["active_allergies"] = list(prefs.allergies)
    tool_context.state["weekly_budget_usd"] = prefs.weekly_budget_usd
    tool_context.state["household_size"] = prefs.household_size


def save_user_preferences(
    allergies: list[str] | None = None,
    diet: str | None = None,
    household_size: int | None = None,
    weekly_budget_usd: float | None = None,
    liked_ingredients: list[str] | None = None,
    disliked_ingredients: list[str] | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Save or update long-term household dietary preferences, allergies, and weekly budget.

    Only fields explicitly provided are updated; omitted fields retain their saved values.
    Synchronizes updated preferences into both SQLite storage and ADK session state.

    Args:
        allergies: Allergens to strictly avoid (e.g. ['peanuts', 'tree_nuts', 'dairy']).
        diet: Dietary preference (e.g. 'vegetarian', 'vegan', 'gluten-free', 'omnivore').
        household_size: Number of people in the household (1 to 12).
        weekly_budget_usd: Weekly grocery budget in USD (must be > 0).
        liked_ingredients: Ingredients the household enjoys.
        disliked_ingredients: Ingredients to avoid in meal plans.
        tool_context: Automatically injected by ADK to synchronize session state.

    Returns:
        Structured dict with 'status', 'data' (saved UserPreferences), and 'message'.
    """
    user_id = _resolve_user_id(tool_context)
    existing = load_preferences_record(user_id=user_id)

    update_payload = existing.model_dump()
    if allergies is not None:
        update_payload["allergies"] = allergies
    if diet is not None:
        update_payload["diet"] = diet
    if household_size is not None:
        update_payload["household_size"] = household_size
    if weekly_budget_usd is not None:
        update_payload["weekly_budget_usd"] = weekly_budget_usd
    if liked_ingredients is not None:
        update_payload["liked_ingredients"] = liked_ingredients
    if disliked_ingredients is not None:
        update_payload["disliked_ingredients"] = disliked_ingredients

    try:
        validated = UserPreferences.model_validate(update_payload)
    except ValidationError as exc:
        return ToolResponse(
            status="error",
            message=f"Invalid preference values: {exc}",
        ).model_dump()

    saved = upsert_preferences_record(validated)
    _sync_preferences_to_state(saved, tool_context)

    return ToolResponse(
        status="ok",
        data=saved.model_dump(),
        message=(
            f"Saved preferences for '{saved.user_id}': "
            f"budget=${saved.weekly_budget_usd:.2f}, household={saved.household_size}, "
            f"allergies={saved.allergies or ['none']}."
        ),
    ).model_dump()


def get_user_preferences(tool_context: ToolContext | None = None) -> dict[str, Any]:
    """Retrieve persisted household dietary preferences, allergies, and weekly budget.

    Also refreshes session state so downstream agents and safety guardrails share the
    same authoritative constraints.

    Args:
        tool_context: Automatically injected by ADK to synchronize session state.

    Returns:
        Structured dict with 'status', 'data' (UserPreferences), and 'message'.
    """
    user_id = _resolve_user_id(tool_context)
    prefs = load_preferences_record(user_id=user_id)
    _sync_preferences_to_state(prefs, tool_context)

    return ToolResponse(
        status="ok",
        data=prefs.model_dump(),
        message=(
            f"Loaded preferences for '{prefs.user_id}': "
            f"budget=${prefs.weekly_budget_usd:.2f}, household={prefs.household_size}, "
            f"allergies={prefs.allergies or ['none']}."
        ),
    ).model_dump()


def create_memory_service(config: ShelfieConfig | None = None) -> BaseMemoryService:
    """Create the configured ADK MemoryService (InMemory locally, Vertex AI Memory Bank in prod)."""
    cfg = config or load_config()
    if cfg.memory_backend == "vertex_ai":
        if not (cfg.google_cloud_project and cfg.vertex_agent_engine_id):
            raise ValueError(
                "SHELFIE_MEMORY_BACKEND='vertex_ai' requires GOOGLE_CLOUD_PROJECT and "
                "VERTEX_AGENT_ENGINE_ID environment variables."
            )
        return VertexAiMemoryBankService(
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
            agent_engine_id=cfg.vertex_agent_engine_id,
        )
    return InMemoryMemoryService()
