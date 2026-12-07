"""Pantry-diffed grocery shopping list generator and HITL meal-plan commit tools."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from google.adk.tools import ToolContext

from shelfie.config import load_config
from shelfie.observability.tracing import get_tracer
from shelfie.schemas import ShoppingList, ShoppingListItem, ToolResponse
from shelfie.tools.pantry_tools import consume_pantry_item, convert_quantity, get_pantry_snapshot
from shelfie.tools.recipe_tools import (
    compute_plan_ingredient_requirements,
    diff_requirements_against_pantry,
)


def build_shopping_list(
    recipe_ids: list[str],
    budget_usd: float,
    household_size: int = 2,
) -> dict[str, Any]:
    """Generate a grocery shopping list by subtracting current pantry stock from planned recipes.

    Args:
        recipe_ids: Non-empty list of recipe IDs in the finalized meal plan.
        budget_usd: Target weekly grocery budget in USD (must be > 0).
        household_size: Number of household members for scaling servings (1..12, default 2).

    Returns:
        Structured dict with 'status', 'data' (ShoppingList grouped by aisle with exact pantry
        savings and budget comparison), and 'message'.
    """
    if not recipe_ids:
        return ToolResponse(
            status="error",
            message="recipe_ids must contain at least one recipe ID.",
        ).model_dump()
    if budget_usd <= 0:
        return ToolResponse(
            status="error",
            message="budget_usd must be greater than 0.",
        ).model_dump()
    if household_size < 1 or household_size > 12:
        return ToolResponse(
            status="error",
            message="household_size must be between 1 and 12.",
        ).model_dump()

    totals, missing, _ = compute_plan_ingredient_requirements(
        recipe_ids, household_size=household_size
    )
    if missing:
        return ToolResponse(
            status="error",
            message=f"Unknown recipe ID(s): {', '.join(sorted(set(missing)))}.",
        ).model_dump()

    diff = diff_requirements_against_pantry(totals)
    items = [ShoppingListItem.model_validate(raw) for raw in diff["items_to_buy"]]

    grouped: dict[str, list[ShoppingListItem]] = defaultdict(list)
    for item in items:
        grouped[item.category].append(item)

    net_cost = float(diff["net_grocery_cost_usd"])
    within_budget = net_cost <= budget_usd
    delta = round(budget_usd - net_cost, 2)

    shopping_list = ShoppingList(
        recipe_ids=recipe_ids,
        items=items,
        by_category=dict(sorted(grouped.items())),
        pantry_covered_items=diff["pantry_covered_items"],
        gross_cost_usd=diff["gross_cost_usd"],
        pantry_savings_usd=diff["pantry_savings_usd"],
        net_grocery_cost_usd=net_cost,
        budget_usd=round(budget_usd, 2),
        within_budget=within_budget,
        budget_delta_usd=delta,
    )

    budget_msg = (
        f"within budget (${delta:.2f} remaining)"
        if within_budget
        else f"OVER BUDGET by ${abs(delta):.2f}"
    )
    return ToolResponse(
        status="ok",
        data=shopping_list.model_dump(),
        message=(
            f"Shopping list has {len(items)} item(s) to buy ({len(diff['pantry_covered_items'])} "
            f"covered by pantry). Net ${net_cost:.2f} vs ${budget_usd:.2f} budget: {budget_msg}."
        ),
    ).model_dump()


def _plan_pantry_deductions(
    totals: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute exact pantry stock deductions in each pantry item's native stored unit."""
    pantry_by_name = {item.name.lower(): item for item in get_pantry_snapshot()}
    deductions: list[dict[str, Any]] = []
    for key in sorted(totals.keys()):
        pantry_item = pantry_by_name.get(key)
        if pantry_item is None:
            continue
        req = totals[key]
        converted_needed = convert_quantity(
            float(req["quantity_needed"]),
            str(req["unit"]),
            pantry_item.unit,
        )
        if converted_needed is None or converted_needed <= 0:
            continue
        qty_to_deduct = round(min(pantry_item.quantity, converted_needed), 3)
        if qty_to_deduct > 0:
            deductions.append(
                {
                    "name": pantry_item.name,
                    "quantity": qty_to_deduct,
                    "unit": pantry_item.unit,
                }
            )
    return deductions


def requires_commit_confirmation(
    recipe_ids: list[str],
    budget_usd: float,
    household_size: int = 2,
    deduct_pantry: bool = True,
) -> bool:
    """Return True when committing a meal plan requires explicit human-in-the-loop approval.

    Triggers confirmation whenever:
    - Pantry inventory will be mutated (`deduct_pantry=True`),
    - Estimated net grocery spend exceeds `SHELFIE_APPROVAL_THRESHOLD_USD`, or
    - Estimated net grocery spend exceeds the user's `budget_usd`.
    """
    if deduct_pantry:
        return True
    cfg = load_config()
    totals, missing, _ = compute_plan_ingredient_requirements(
        recipe_ids, household_size=household_size
    )
    if missing:
        return False
    diff = diff_requirements_against_pantry(totals)
    net_cost = float(diff["net_grocery_cost_usd"])
    return net_cost > cfg.approval_threshold_usd or net_cost > budget_usd


def commit_meal_plan_and_shopping_list(
    recipe_ids: list[str],
    budget_usd: float,
    household_size: int = 2,
    deduct_pantry: bool = True,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Commit a finalized meal plan and deduct used ingredients with explicit HITL confirmation.

    Uses ADK's native `tool_context.request_confirmation(...)` / `tool_context.tool_confirmation`
    protocol to pause and request human sign-off before mutating pantry inventory or approving
    grocery spend above `SHELFIE_APPROVAL_THRESHOLD_USD`.

    Args:
        recipe_ids: Non-empty list of approved recipe IDs to commit.
        budget_usd: Weekly grocery budget in USD (must be > 0).
        household_size: Household size used for scaling servings (1..12, default 2).
        deduct_pantry: If True, deduct pantry-covered ingredients from SQLite after approval.
        tool_context: Automatically injected by ADK for confirmation handling and state updates.

    Returns:
        Structured dict indicating `awaiting_human_confirmation`, `rejected`, or `committed`.
    """
    shopping_resp = build_shopping_list(
        recipe_ids=recipe_ids,
        budget_usd=budget_usd,
        household_size=household_size,
    )
    if shopping_resp["status"] != "ok":
        return shopping_resp

    shopping_data = shopping_resp["data"]
    totals, _, _ = compute_plan_ingredient_requirements(recipe_ids, household_size=household_size)
    planned_deductions = _plan_pantry_deductions(totals) if deduct_pantry else []
    needs_hitl = requires_commit_confirmation(
        recipe_ids=recipe_ids,
        budget_usd=budget_usd,
        household_size=household_size,
        deduct_pantry=deduct_pantry,
    )
    tracer = get_tracer("shelfie.hitl")

    if needs_hitl:
        if tool_context is None:
            return ToolResponse(
                status="error",
                data={"committed": False, "decision": "confirmation_context_required"},
                message=(
                    "Human-in-the-loop confirmation requires an active ADK ToolContext "
                    "before committing pantry deductions or high-value grocery spend."
                ),
            ).model_dump()

        confirmation = getattr(tool_context, "tool_confirmation", None)
        payload = {
            "recipe_ids": recipe_ids,
            "household_size": household_size,
            "net_grocery_cost_usd": shopping_data["net_grocery_cost_usd"],
            "budget_usd": shopping_data["budget_usd"],
            "within_budget": shopping_data["within_budget"],
            "pantry_savings_usd": shopping_data["pantry_savings_usd"],
            "items_to_buy_count": len(shopping_data["items"]),
            "pantry_deductions": planned_deductions,
        }

        if confirmation is None:
            hint = (
                f"Approve committing {len(recipe_ids)} meal(s) with net grocery cost "
                f"${shopping_data['net_grocery_cost_usd']:.2f} "
                f"(budget ${shopping_data['budget_usd']:.2f}) and deducting "
                f"{len(planned_deductions)} ingredient(s) from your pantry?"
            )
            tool_context.request_confirmation(hint=hint, payload=payload)
            tool_context.state["pending_meal_plan_commit"] = payload
            tool_context.state["last_hitl_decision"] = "awaiting_human_confirmation"
            with tracer.start_as_current_span("shelfie.hitl.confirmation_requested") as span:
                span.set_attribute("shelfie.hitl.recipe_count", len(recipe_ids))
                span.set_attribute(
                    "shelfie.hitl.net_cost_usd", float(shopping_data["net_grocery_cost_usd"])
                )
                span.set_attribute("shelfie.hitl.deduction_count", len(planned_deductions))

            return ToolResponse(
                status="ok",
                data={
                    "committed": False,
                    "decision": "awaiting_human_confirmation",
                    "confirmation_payload": payload,
                },
                message=f"HUMAN CONFIRMATION REQUIRED: {hint}",
            ).model_dump()

        if not bool(getattr(confirmation, "confirmed", False)):
            tool_context.state["pending_meal_plan_commit"] = None
            tool_context.state["last_hitl_decision"] = "rejected"
            with tracer.start_as_current_span("shelfie.hitl.rejected") as span:
                span.set_attribute("shelfie.hitl.recipe_count", len(recipe_ids))
            return ToolResponse(
                status="ok",
                data={"committed": False, "decision": "rejected"},
                message="Meal plan commit was rejected by the user; pantry was not modified.",
            ).model_dump()

    applied_deductions: list[dict[str, Any]] = []
    for item in planned_deductions:
        consume_res = consume_pantry_item(item["name"], item["quantity"])
        if consume_res["status"] == "ok":
            applied_deductions.append(consume_res["data"])

    commit_record = {
        "committed": True,
        "decision": "approved" if needs_hitl else "auto_approved_below_threshold",
        "recipe_ids": recipe_ids,
        "household_size": household_size,
        "deducted_pantry_items": applied_deductions,
        "shopping_list": shopping_data,
    }
    if tool_context is not None:
        tool_context.state["pending_meal_plan_commit"] = None
        tool_context.state["committed_meal_plan"] = commit_record
        tool_context.state["last_hitl_decision"] = commit_record["decision"]

    with tracer.start_as_current_span("shelfie.hitl.approved") as span:
        span.set_attribute("shelfie.hitl.recipe_count", len(recipe_ids))
        span.set_attribute("shelfie.hitl.deducted_count", len(applied_deductions))

    return ToolResponse(
        status="ok",
        data=commit_record,
        message=(
            f"Committed meal plan ({len(recipe_ids)} meal(s)) and deducted "
            f"{len(applied_deductions)} pantry ingredient(s). "
            f"Final net grocery cost: ${shopping_data['net_grocery_cost_usd']:.2f}."
        ),
    ).model_dump()
