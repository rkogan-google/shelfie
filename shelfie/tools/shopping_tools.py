"""Pantry-diffed grocery shopping list generator."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from shelfie.schemas import ShoppingList, ShoppingListItem, ToolResponse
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
