"""SQLite-backed pantry inventory tools with deterministic seeding and validation."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from shelfie.config import load_config
from shelfie.schemas import PantryItem, ToolResponse

_UNIT_CONVERSIONS: dict[tuple[str, str], float] = {
    ("kg", "g"): 1000.0,
    ("g", "kg"): 0.001,
    ("l", "ml"): 1000.0,
    ("ml", "l"): 0.001,
}


def convert_quantity(quantity: float, from_unit: str, to_unit: str) -> float | None:
    """Convert a quantity between compatible units, returning None if incompatible."""
    src = from_unit.strip().lower()
    dst = to_unit.strip().lower()
    if src == dst:
        return quantity
    factor = _UNIT_CONVERSIONS.get((src, dst))
    if factor is None:
        return None
    return quantity * factor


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


def init_pantry_db(
    db_path: Path | None = None,
    *,
    auto_seed: bool = True,
    reference_date: date | None = None,
) -> Path:
    """Create the pantry table if absent and optionally seed it from seed_pantry.json."""
    cfg = load_config()
    resolved = db_path or cfg.db_path
    with _connect(resolved) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pantry_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                quantity REAL NOT NULL CHECK (quantity > 0),
                unit TEXT NOT NULL,
                category TEXT NOT NULL DEFAULT 'pantry',
                expiry_date TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        if auto_seed:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM pantry_items").fetchone()
            if row["cnt"] == 0 and cfg.seed_pantry_path.exists():
                _seed_connection(conn, cfg.seed_pantry_path, reference_date or date.today())
        conn.commit()
    return resolved


def _seed_connection(conn: sqlite3.Connection, seed_path: Path, ref_date: date) -> int:
    raw_items = json.loads(seed_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(UTC).isoformat()
    inserted = 0
    for entry in raw_items:
        if "expiry_date" in entry:
            expiry_str = str(entry["expiry_date"])
        else:
            days_offset = int(entry.get("expires_in_days", 14))
            expiry_str = (ref_date + timedelta(days=days_offset)).isoformat()

        item = PantryItem(
            name=entry["name"],
            quantity=float(entry["quantity"]),
            unit=entry["unit"],
            category=entry.get("category", "pantry"),
            expiry_date=expiry_str,
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO pantry_items
                (name, quantity, unit, category, expiry_date, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (item.name, item.quantity, item.unit, item.category, item.expiry_date, now_iso),
        )
        inserted += 1
    return inserted


def reset_pantry_to_seed(
    db_path: Path | None = None,
    reference_date: date | None = None,
) -> int:
    """Reset pantry_items to the synthetic starter dataset (useful for demos and tests)."""
    cfg = load_config()
    resolved = init_pantry_db(db_path=db_path, auto_seed=False)
    with _connect(resolved) as conn:
        conn.execute("DELETE FROM pantry_items")
        count = _seed_connection(conn, cfg.seed_pantry_path, reference_date or date.today())
        conn.commit()
    return count


def get_pantry_snapshot(
    db_path: Path | None = None,
    reference_date: date | None = None,
) -> list[PantryItem]:
    """Return all pantry items sorted by soonest expiry for internal tool calculations."""
    resolved = init_pantry_db(db_path=db_path, reference_date=reference_date)
    today = reference_date or date.today()
    with _connect(resolved) as conn:
        rows = conn.execute(
            """
            SELECT id, name, quantity, unit, category, expiry_date
            FROM pantry_items
            ORDER BY expiry_date ASC, name ASC
            """
        ).fetchall()

    items: list[PantryItem] = []
    for row in rows:
        exp = date.fromisoformat(row["expiry_date"])
        items.append(
            PantryItem(
                id=row["id"],
                name=row["name"],
                quantity=round(float(row["quantity"]), 3),
                unit=row["unit"],
                category=row["category"],
                expiry_date=row["expiry_date"],
                days_until_expiry=(exp - today).days,
            )
        )
    return items


def list_pantry_items(category: str = "", limit: int = 20) -> dict[str, Any]:
    """List current pantry inventory sorted by earliest expiry date.

    Args:
        category: Optional category filter
            (e.g. 'produce', 'protein', 'dairy', 'grains', 'pantry').
            Leave empty to list all categories.
        limit: Max items to return (1..50, default 20) to keep context lean.

    Returns:
        Structured dict with keys 'status' ('ok' or 'error'), 'data' (containing 'items',
        'returned_count', and 'total_count'), and 'message'.
    """
    if limit < 1 or limit > 50:
        return ToolResponse(
            status="error",
            message="limit must be between 1 and 50.",
        ).model_dump()

    items = get_pantry_snapshot()
    cleaned_category = category.strip().lower()
    if cleaned_category:
        items = [item for item in items if item.category == cleaned_category]

    total_count = len(items)
    sliced = [item.model_dump() for item in items[:limit]]
    return ToolResponse(
        status="ok",
        data={
            "items": sliced,
            "returned_count": len(sliced),
            "total_count": total_count,
            "category_filter": cleaned_category or None,
        },
        message=f"Found {total_count} pantry item(s); returning {len(sliced)}.",
    ).model_dump()


def get_expiring_items(days: int = 3) -> dict[str, Any]:
    """Find pantry items expiring within the next `days` days (including already expired items).

    Args:
        days: Lookahead window in days (must be >= 0, default 3).

    Returns:
        Structured dict with 'status', 'data' (containing 'window_days', 'expiring_items' with
        urgency labels, and 'count'), and 'message'.
    """
    if days < 0:
        return ToolResponse(
            status="error",
            message="days must be greater than or equal to 0.",
        ).model_dump()

    items = get_pantry_snapshot()
    expiring: list[dict[str, Any]] = []
    for item in items:
        d = item.days_until_expiry if item.days_until_expiry is not None else 999
        if d <= days:
            if d < 0:
                urgency = "expired"
            elif d <= 1:
                urgency = "urgent"
            else:
                urgency = "soon"
            record = item.model_dump()
            record["urgency"] = urgency
            expiring.append(record)

    return ToolResponse(
        status="ok",
        data={
            "window_days": days,
            "count": len(expiring),
            "expiring_items": expiring,
        },
        message=f"Found {len(expiring)} pantry item(s) expiring within {days} day(s).",
    ).model_dump()


def add_pantry_item(
    name: str,
    quantity: float,
    unit: str,
    expiry_date: str,
    category: str = "pantry",
) -> dict[str, Any]:
    """Add a new item to the pantry or increment quantity if it already exists.

    Args:
        name: Ingredient name (e.g., 'avocado', 'spinach').
        quantity: Positive numeric amount to add (must be > 0).
        unit: Unit of measurement (e.g., 'g', 'ml', 'count').
        expiry_date: Expiration date in ISO-8601 format (YYYY-MM-DD).
        category: Grocery aisle category (default 'pantry').

    Returns:
        Structured dict with 'status', 'data' (the saved PantryItem record), and 'message'.
        Returns status='error' if quantity <= 0, expiry_date is invalid, or units conflict.
    """
    try:
        validated = PantryItem(
            name=name,
            quantity=quantity,
            unit=unit,
            category=category,
            expiry_date=expiry_date,
        )
    except (ValidationError, ValueError) as exc:
        return ToolResponse(
            status="error",
            message=f"Invalid pantry item input: {exc}",
        ).model_dump()

    resolved = init_pantry_db()
    now_iso = datetime.now(UTC).isoformat()

    with _connect(resolved) as conn:
        existing = conn.execute(
            "SELECT id, name, quantity, unit, category, expiry_date "
            "FROM pantry_items WHERE name = ?",
            (validated.name,),
        ).fetchone()

        if existing is not None:
            converted = convert_quantity(validated.quantity, validated.unit, existing["unit"])
            if converted is None:
                return ToolResponse(
                    status="error",
                    message=(
                        f"Unit mismatch for '{validated.name}': "
                        f"pantry stores '{existing['unit']}', cannot add '{validated.unit}'."
                    ),
                ).model_dump()

            new_qty = round(float(existing["quantity"]) + converted, 3)
            earliest_expiry = min(str(existing["expiry_date"]), validated.expiry_date)
            conn.execute(
                """
                UPDATE pantry_items
                SET quantity = ?, expiry_date = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_qty, earliest_expiry, now_iso, existing["id"]),
            )
            conn.commit()
            saved = PantryItem(
                id=existing["id"],
                name=existing["name"],
                quantity=new_qty,
                unit=existing["unit"],
                category=existing["category"],
                expiry_date=earliest_expiry,
                days_until_expiry=(date.fromisoformat(earliest_expiry) - date.today()).days,
            )
            return ToolResponse(
                status="ok",
                data=saved.model_dump(),
                message=(
                    f"Updated '{saved.name}' to {saved.quantity} {saved.unit} "
                    f"(expires {saved.expiry_date})."
                ),
            ).model_dump()

        cursor = conn.execute(
            """
            INSERT INTO pantry_items (name, quantity, unit, category, expiry_date, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                validated.name,
                round(validated.quantity, 3),
                validated.unit,
                validated.category,
                validated.expiry_date,
                now_iso,
            ),
        )
        conn.commit()
        saved = validated.model_copy(
            update={
                "id": cursor.lastrowid,
                "days_until_expiry": (
                    date.fromisoformat(validated.expiry_date) - date.today()
                ).days,
            }
        )
        return ToolResponse(
            status="ok",
            data=saved.model_dump(),
            message=(
                f"Added {saved.quantity} {saved.unit} of '{saved.name}' "
                f"(expires {saved.expiry_date})."
            ),
        ).model_dump()


def consume_pantry_item(name: str, quantity: float) -> dict[str, Any]:
    """Decrement a pantry item's quantity after cooking or discard it when depleted.

    Args:
        name: Ingredient name to consume (case-insensitive).
        quantity: Positive numeric quantity consumed (in the item's stored unit).

    Returns:
        Structured dict with 'status', 'data' (remaining quantity and whether removed),
        and 'message'. Returns status='error' if quantity <= 0, item is missing,
        or quantity exceeds available stock.
    """
    cleaned_name = name.strip().lower()
    if not cleaned_name:
        return ToolResponse(status="error", message="Item name must not be empty.").model_dump()
    if quantity <= 0:
        return ToolResponse(
            status="error",
            message="quantity must be greater than 0.",
        ).model_dump()

    resolved = init_pantry_db()
    now_iso = datetime.now(UTC).isoformat()

    with _connect(resolved) as conn:
        existing = conn.execute(
            "SELECT id, name, quantity, unit, category, expiry_date "
            "FROM pantry_items WHERE name = ?",
            (cleaned_name,),
        ).fetchone()
        if existing is None:
            return ToolResponse(
                status="error",
                message=f"Pantry item '{cleaned_name}' was not found.",
            ).model_dump()

        current_qty = float(existing["quantity"])
        if quantity > current_qty + 1e-6:
            return ToolResponse(
                status="error",
                message=(
                    f"Cannot consume {quantity} {existing['unit']} of '{cleaned_name}': "
                    f"only {current_qty} {existing['unit']} available."
                ),
            ).model_dump()

        remaining = round(current_qty - quantity, 3)
        if remaining <= 1e-6:
            conn.execute("DELETE FROM pantry_items WHERE id = ?", (existing["id"],))
            conn.commit()
            return ToolResponse(
                status="ok",
                data={
                    "name": cleaned_name,
                    "consumed": quantity,
                    "remaining_quantity": 0.0,
                    "unit": existing["unit"],
                    "removed": True,
                },
                message=(
                    f"Consumed all remaining '{cleaned_name}' ({quantity} {existing['unit']}); "
                    "removed from pantry."
                ),
            ).model_dump()

        conn.execute(
            "UPDATE pantry_items SET quantity = ?, updated_at = ? WHERE id = ?",
            (remaining, now_iso, existing["id"]),
        )
        conn.commit()
        return ToolResponse(
            status="ok",
            data={
                "name": cleaned_name,
                "consumed": quantity,
                "remaining_quantity": remaining,
                "unit": existing["unit"],
                "removed": False,
            },
            message=(
                f"Consumed {quantity} {existing['unit']} of '{cleaned_name}'; "
                f"{remaining} {existing['unit']} remaining."
            ),
        ).model_dump()


def clear_expired_pantry_items() -> dict[str, Any]:
    """Delete all pantry items whose expiry_date is strictly before today.

    Because bulk deletion mutates stored inventory irreversibly, this tool is wrapped
    in an ADK `FunctionTool(..., require_confirmation=True)` so a human must explicitly
    approve before deletion runs.

    Returns:
        Structured dict with 'status', 'data' (removed item names and count), and 'message'.
    """
    today_iso = date.today().isoformat()
    resolved = init_pantry_db()
    with _connect(resolved) as conn:
        rows = conn.execute(
            "SELECT id, name, quantity, unit, expiry_date FROM pantry_items WHERE expiry_date < ?",
            (today_iso,),
        ).fetchall()
        removed_items = [
            {
                "name": str(r["name"]),
                "quantity": float(r["quantity"]),
                "unit": str(r["unit"]),
                "expiry_date": str(r["expiry_date"]),
            }
            for r in rows
        ]
        if removed_items:
            conn.execute("DELETE FROM pantry_items WHERE expiry_date < ?", (today_iso,))
            conn.commit()

    return ToolResponse(
        status="ok",
        data={"removed_count": len(removed_items), "removed_items": removed_items},
        message=(
            f"Removed {len(removed_items)} expired pantry item(s)."
            if removed_items
            else "No expired pantry items found to remove."
        ),
    ).model_dump()
