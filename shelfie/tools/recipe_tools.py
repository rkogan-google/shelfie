"""Recipe catalog lookup, allergen enforcement, cost estimation, and nutrition math tools."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from shelfie.config import load_config
from shelfie.schemas import (
    CritiqueResult,
    Recipe,
    RecipeSummary,
    ToolResponse,
    normalize_allergens,
)
from shelfie.tools.pantry_tools import convert_quantity, get_pantry_snapshot

# Belt-and-suspenders keyword safeguard matching ingredient names to canonical allergen groups.
_ALLERGEN_INGREDIENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "peanuts": ("peanut",),
    "tree_nuts": ("walnut", "almond", "cashew", "pecan", "pistachio", "hazelnut", "pine nut"),
    "dairy": ("milk", "cheese", "yogurt", "butter", "cream", "parmesan", "cheddar"),
    "eggs": ("egg",),
    "soy": ("tofu", "soy", "edamame", "tempeh", "miso"),
    "gluten": ("wheat", "pasta", "bread", "flour", "barley", "rye", "soy sauce"),
    "shellfish": ("shrimp", "prawn", "crab", "lobster", "clam", "mussel", "oyster"),
    "fish": ("salmon", "tuna", "cod", "tilapia", "trout", "anchovy"),
    "sesame": ("sesame", "tahini"),
}

_CATALOG_CACHE: dict[tuple[Path, float], dict[str, Recipe]] = {}


def load_recipe_catalog(recipes_path: Path | None = None) -> dict[str, Recipe]:
    """Load and validate recipes.json, cached by path and modification time."""
    resolved = recipes_path or load_config().recipes_path
    mtime = resolved.stat().st_mtime
    cache_key = (resolved, mtime)
    if cache_key in _CATALOG_CACHE:
        return _CATALOG_CACHE[cache_key]

    raw = json.loads(resolved.read_text(encoding="utf-8"))
    catalog = {entry["id"]: Recipe.model_validate(entry) for entry in raw}
    _CATALOG_CACHE.clear()
    _CATALOG_CACHE[cache_key] = catalog
    return catalog


_DAIRY_NON_DAIRY_EXCEPTIONS: tuple[str, ...] = (
    "peanut butter",
    "almond butter",
    "cashew butter",
    "sunflower butter",
    "oat milk",
    "almond milk",
    "soy milk",
    "coconut milk",
    "coconut cream",
)


def recipe_has_allergen(recipe: Recipe, excluded_allergens: set[str]) -> list[str]:
    """Return sorted list of excluded allergens detected in a recipe's tags or ingredients."""
    if not excluded_allergens:
        return []
    hits: set[str] = set()
    recipe_allergens = set(normalize_allergens(recipe.allergens))
    hits.update(recipe_allergens & excluded_allergens)

    for ingredient in recipe.ingredients:
        ing_name = ingredient.name.lower()
        for allergen in excluded_allergens:
            keywords = _ALLERGEN_INGREDIENT_KEYWORDS.get(allergen, (allergen,))
            if allergen == "dairy" and any(ex in ing_name for ex in _DAIRY_NON_DAIRY_EXCEPTIONS):
                continue
            if any(kw in ing_name for kw in keywords):
                hits.add(allergen)
    return sorted(hits)


def find_allergen_violations(
    recipe_ids: list[str],
    exclude_allergens: list[str] | None,
) -> list[dict[str, Any]]:
    """Deterministically inspect a list of recipe IDs for allergen conflicts."""
    excluded = set(normalize_allergens(exclude_allergens))
    if not excluded:
        return []
    catalog = load_recipe_catalog()
    violations: list[dict[str, Any]] = []
    for rid in recipe_ids:
        recipe = catalog.get(rid)
        if recipe is None:
            continue
        matched = recipe_has_allergen(recipe, excluded)
        if matched:
            violations.append(
                {
                    "recipe_id": rid,
                    "recipe_name": recipe.name,
                    "matched_allergens": matched,
                }
            )
    return violations


def compute_plan_ingredient_requirements(
    recipe_ids: list[str],
    household_size: int = 2,
) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, float]]:
    """Aggregate scaled ingredient needs across recipe_ids and check pantry coverage.

    Returns:
        Tuple of (ingredient_totals, missing_recipe_ids, recipe_gross_costs).
    """
    catalog = load_recipe_catalog()
    missing: list[str] = [rid for rid in recipe_ids if rid not in catalog]
    if missing:
        return {}, missing, {}

    totals: dict[str, dict[str, Any]] = {}
    recipe_gross_costs: dict[str, float] = defaultdict(float)

    for rid in recipe_ids:
        recipe = catalog[rid]
        scale = household_size / recipe.servings
        for ing in recipe.ingredients:
            key = ing.name.strip().lower()
            scaled_qty = ing.quantity * scale
            scaled_cost = ing.estimated_cost_usd * scale
            recipe_gross_costs[rid] += scaled_cost

            if key not in totals:
                totals[key] = {
                    "name": key,
                    "quantity_needed": scaled_qty,
                    "unit": ing.unit.strip().lower(),
                    "category": ing.category.strip().lower(),
                    "gross_cost_usd": scaled_cost,
                }
            else:
                converted = convert_quantity(scaled_qty, ing.unit, totals[key]["unit"])
                totals[key]["quantity_needed"] += converted if converted is not None else scaled_qty
                totals[key]["gross_cost_usd"] += scaled_cost

    return totals, [], dict(recipe_gross_costs)


def diff_requirements_against_pantry(
    totals: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Subtract existing SQLite pantry stock from aggregated ingredient requirements."""
    pantry_items = get_pantry_snapshot()
    pantry_by_name = {item.name.lower(): item for item in pantry_items}

    to_buy: list[dict[str, Any]] = []
    pantry_covered: list[str] = []
    expiring_used: list[str] = []
    gross_cost = 0.0
    pantry_savings = 0.0
    net_cost = 0.0

    for key in sorted(totals.keys()):
        req = totals[key]
        qty_needed = float(req["quantity_needed"])
        unit = str(req["unit"])
        item_gross = float(req["gross_cost_usd"])
        gross_cost += item_gross

        pantry_item = pantry_by_name.get(key)
        covered_qty = 0.0
        if pantry_item is not None:
            converted_pantry = convert_quantity(pantry_item.quantity, pantry_item.unit, unit)
            if converted_pantry is not None and converted_pantry > 0:
                covered_qty = min(qty_needed, converted_pantry)
                if pantry_item.days_until_expiry is not None and pantry_item.days_until_expiry <= 3:
                    expiring_used.append(key)

        coverage_ratio = (covered_qty / qty_needed) if qty_needed > 0 else 0.0
        saved = item_gross * coverage_ratio
        remaining_qty = max(0.0, qty_needed - covered_qty)
        buy_cost = max(0.0, item_gross - saved)

        pantry_savings += saved
        net_cost += buy_cost

        if remaining_qty <= 1e-6:
            pantry_covered.append(key)
        else:
            to_buy.append(
                {
                    "name": key,
                    "quantity_to_buy": round(remaining_qty, 2),
                    "unit": unit,
                    "category": req["category"],
                    "estimated_cost_usd": round(buy_cost, 2),
                    "covered_by_pantry_qty": round(covered_qty, 2),
                }
            )

    return {
        "items_to_buy": to_buy,
        "pantry_covered_items": sorted(pantry_covered),
        "expiring_pantry_items_used": sorted(set(expiring_used)),
        "gross_cost_usd": round(gross_cost, 2),
        "pantry_savings_usd": round(pantry_savings, 2),
        "net_grocery_cost_usd": round(net_cost, 2),
    }


def search_recipes(
    ingredients: list[str] | None = None,
    exclude_allergens: list[str] | None = None,
    max_prep_mins: int | None = None,
    diet: str = "",
    meal_type: str = "",
    exclude_ingredients: list[str] | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Search the synthetic recipe catalog with strict allergen filtering and pantry-first ranking.

    Args:
        ingredients: Optional preferred/pantry ingredients to prioritize matching.
        exclude_allergens: Allergens to strictly exclude (e.g. ['peanuts', 'tree_nuts', 'dairy']).
            Supports aliases like 'nuts' (expands to both 'peanuts' and 'tree_nuts').
        max_prep_mins: Optional maximum preparation time in minutes (must be >= 1).
        diet: Optional dietary tag filter
            (e.g. 'vegetarian', 'vegan', 'gluten-free', 'high-protein').
        meal_type: Optional meal slot filter ('breakfast', 'lunch', or 'dinner').
        exclude_ingredients: Optional list of disliked ingredients to exclude.
        limit: Maximum number of recipes to return (default 8, capped by config.max_tool_results).

    Returns:
        Structured dict with 'status', 'data' (concise RecipeSummary matches and filter stats),
        and 'message'.
    """
    cfg = load_config()
    if max_prep_mins is not None and max_prep_mins < 1:
        return ToolResponse(
            status="error",
            message="max_prep_mins must be at least 1 minute.",
        ).model_dump()
    if limit < 1:
        return ToolResponse(status="error", message="limit must be at least 1.").model_dump()

    effective_limit = min(limit, cfg.max_tool_results)
    preferred = {item.strip().lower() for item in (ingredients or []) if item.strip()}
    excluded_allergens = set(normalize_allergens(exclude_allergens))
    disliked = {item.strip().lower() for item in (exclude_ingredients or []) if item.strip()}
    cleaned_diet = diet.strip().lower()
    cleaned_meal_type = meal_type.strip().lower()

    if cleaned_meal_type and cleaned_meal_type not in {"breakfast", "lunch", "dinner"}:
        return ToolResponse(
            status="error",
            message="meal_type must be one of 'breakfast', 'lunch', or 'dinner'.",
        ).model_dump()

    catalog = load_recipe_catalog()
    scored: list[tuple[int, float, RecipeSummary]] = []
    filtered_out_allergens = 0

    for recipe in catalog.values():
        if recipe_has_allergen(recipe, excluded_allergens):
            filtered_out_allergens += 1
            continue
        if max_prep_mins is not None and recipe.prep_time_mins > max_prep_mins:
            continue
        if cleaned_diet and cleaned_diet not in {t.lower() for t in recipe.diet_tags}:
            continue
        if cleaned_meal_type and recipe.meal_type != cleaned_meal_type:
            continue

        ing_names = {ing.name.lower() for ing in recipe.ingredients}
        if disliked and any(any(d in name for name in ing_names) for d in disliked):
            continue

        matched = sorted(
            ing.name.lower()
            for ing in recipe.ingredients
            if any(p in ing.name.lower() or ing.name.lower() in p for p in preferred)
        )
        gross_cost = round(sum(ing.estimated_cost_usd for ing in recipe.ingredients), 2)
        summary = RecipeSummary(
            id=recipe.id,
            name=recipe.name,
            meal_type=recipe.meal_type,
            servings=recipe.servings,
            prep_time_mins=recipe.prep_time_mins,
            diet_tags=recipe.diet_tags,
            allergens=recipe.allergens,
            estimated_gross_cost_usd=gross_cost,
            matched_pantry_ingredients=matched,
            calories_per_serving=recipe.nutrition_per_serving.calories,
            protein_g_per_serving=recipe.nutrition_per_serving.protein_g,
            summary=recipe.summary,
        )
        # Higher pantry ingredient overlap first, then lower gross cost.
        scored.append((-len(matched), gross_cost, summary))

    scored.sort(key=lambda row: (row[0], row[1], row[2].id))
    results = [row[2].model_dump() for row in scored[:effective_limit]]

    return ToolResponse(
        status="ok",
        data={
            "recipes": results,
            "returned_count": len(results),
            "total_matches": len(scored),
            "excluded_for_allergens": filtered_out_allergens,
            "active_allergen_exclusions": sorted(excluded_allergens),
        },
        message=(
            f"Found {len(scored)} matching recipe(s) "
            f"(excluded {filtered_out_allergens} for allergens); returning {len(results)}."
        ),
    ).model_dump()


def get_recipe_details(recipe_id: str) -> dict[str, Any]:
    """Retrieve complete ingredient and nutrition details for a single recipe ID.

    Args:
        recipe_id: Unique recipe identifier (e.g. 'rec_001').

    Returns:
        Structured dict with 'status', 'data' (full Recipe record), and 'message'.
    """
    catalog = load_recipe_catalog()
    recipe = catalog.get(recipe_id.strip())
    if recipe is None:
        return ToolResponse(
            status="error",
            message=f"Recipe '{recipe_id}' not found in catalog.",
        ).model_dump()

    return ToolResponse(
        status="ok",
        data=recipe.model_dump(),
        message=f"Loaded recipe '{recipe.name}' ({recipe.id}).",
    ).model_dump()


def estimate_plan_cost(recipe_ids: list[str], household_size: int = 2) -> dict[str, Any]:
    """Deterministically calculate gross cost, pantry savings, and net grocery spend for a plan.

    Args:
        recipe_ids: Non-empty list of recipe IDs in the candidate meal plan.
        household_size: Number of people being cooked for (scales recipe servings proportionally).

    Returns:
        Structured dict with 'status', 'data' (exact rounded USD cost metrics, per-recipe gross
        breakdown, and expiring pantry items utilized), and 'message'.
    """
    if not recipe_ids:
        return ToolResponse(
            status="error",
            message="recipe_ids must contain at least one recipe ID.",
        ).model_dump()
    if household_size < 1 or household_size > 12:
        return ToolResponse(
            status="error",
            message="household_size must be between 1 and 12.",
        ).model_dump()

    totals, missing, per_recipe_gross = compute_plan_ingredient_requirements(
        recipe_ids, household_size=household_size
    )
    if missing:
        return ToolResponse(
            status="error",
            message=f"Unknown recipe ID(s): {', '.join(sorted(set(missing)))}.",
        ).model_dump()

    diff = diff_requirements_against_pantry(totals)
    meal_count = len(recipe_ids)
    per_meal_net = round(diff["net_grocery_cost_usd"] / meal_count, 2)

    return ToolResponse(
        status="ok",
        data={
            "recipe_ids": recipe_ids,
            "household_size": household_size,
            "meal_count": meal_count,
            "gross_cost_usd": diff["gross_cost_usd"],
            "pantry_savings_usd": diff["pantry_savings_usd"],
            "net_grocery_cost_usd": diff["net_grocery_cost_usd"],
            "per_meal_net_cost_usd": per_meal_net,
            "per_recipe_gross_cost_usd": {
                rid: round(cost, 2) for rid, cost in per_recipe_gross.items()
            },
            "expiring_pantry_items_used": diff["expiring_pantry_items_used"],
            "pantry_covered_items": diff["pantry_covered_items"],
        },
        message=(
            f"Estimated net grocery cost: ${diff['net_grocery_cost_usd']:.2f} "
            f"(gross ${diff['gross_cost_usd']:.2f}, "
            f"pantry savings ${diff['pantry_savings_usd']:.2f})."
        ),
    ).model_dump()


def calculate_nutrition(recipe_ids: list[str], household_size: int = 2) -> dict[str, Any]:
    """Deterministically compute per-serving and plan-wide nutrition averages for a set of recipes.

    Args:
        recipe_ids: Non-empty list of recipe IDs.
        household_size: Number of people in the household (1..12).

    Returns:
        Structured dict with 'status', 'data' (average calories, protein, carbs, fat, fiber per
        serving, plus per-recipe summary), and 'message'.
    """
    if not recipe_ids:
        return ToolResponse(
            status="error",
            message="recipe_ids must contain at least one recipe ID.",
        ).model_dump()
    if household_size < 1 or household_size > 12:
        return ToolResponse(
            status="error",
            message="household_size must be between 1 and 12.",
        ).model_dump()

    catalog = load_recipe_catalog()
    missing = [rid for rid in recipe_ids if rid not in catalog]
    if missing:
        return ToolResponse(
            status="error",
            message=f"Unknown recipe ID(s): {', '.join(sorted(set(missing)))}.",
        ).model_dump()

    n = len(recipe_ids)
    total_cal = 0.0
    total_protein = 0.0
    total_carbs = 0.0
    total_fat = 0.0
    total_fiber = 0.0
    breakdown: list[dict[str, Any]] = []

    for rid in recipe_ids:
        recipe = catalog[rid]
        nut = recipe.nutrition_per_serving
        total_cal += nut.calories
        total_protein += nut.protein_g
        total_carbs += nut.carbs_g
        total_fat += nut.fat_g
        total_fiber += nut.fiber_g
        breakdown.append(
            {
                "recipe_id": rid,
                "name": recipe.name,
                "calories": nut.calories,
                "protein_g": nut.protein_g,
                "carbs_g": nut.carbs_g,
                "fat_g": nut.fat_g,
                "fiber_g": nut.fiber_g,
            }
        )

    avg_cal = round(total_cal / n, 1)
    avg_protein = round(total_protein / n, 1)
    avg_carbs = round(total_carbs / n, 1)
    avg_fat = round(total_fat / n, 1)
    avg_fiber = round(total_fiber / n, 1)

    return ToolResponse(
        status="ok",
        data={
            "meal_count": n,
            "household_size": household_size,
            "avg_calories_per_serving": avg_cal,
            "avg_protein_g_per_serving": avg_protein,
            "avg_carbs_g_per_serving": avg_carbs,
            "avg_fat_g_per_serving": avg_fat,
            "avg_fiber_g_per_serving": avg_fiber,
            "low_protein_warning": avg_protein < 18.0,
            "per_recipe": breakdown,
        },
        message=(
            f"Plan averages {avg_cal} kcal and {avg_protein}g protein per serving "
            f"across {n} meal(s)."
        ),
    ).model_dump()


def validate_meal_plan(
    recipe_ids: list[str],
    budget_usd: float,
    exclude_allergens: list[str] | None = None,
    disliked_ingredients: list[str] | None = None,
    household_size: int = 2,
) -> dict[str, Any]:
    """Validate a candidate meal plan against allergens, budget, expiry usage, and nutrition.

    Intended for BudgetNutritionCriticAgent to make deterministic approve/revise decisions.

    Args:
        recipe_ids: Non-empty list of recipe IDs in the draft meal plan.
        budget_usd: Maximum allowed net grocery budget in USD (must be > 0).
        exclude_allergens: List of household allergens that must NEVER appear in any recipe.
        disliked_ingredients: List of disliked ingredients to avoid.
        household_size: Household size used for scaling ingredient costs (1..12).

    Returns:
        Structured dict with 'status', 'data' (CritiqueResult with 'approved', 'issues', and
        actionable 'suggestions'), and 'message'.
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

    cost_resp = estimate_plan_cost(recipe_ids, household_size=household_size)
    if cost_resp["status"] != "ok":
        return cost_resp
    nutrition_resp = calculate_nutrition(recipe_ids, household_size=household_size)
    if nutrition_resp["status"] != "ok":
        return nutrition_resp

    cost_data = cost_resp["data"]
    nutrition_data = nutrition_resp["data"]
    catalog = load_recipe_catalog()

    issues: list[str] = []
    suggestions: list[str] = []

    # 1. Hard allergen safety check.
    violations = find_allergen_violations(recipe_ids, exclude_allergens)
    allergen_violation_msgs: list[str] = []
    for v in violations:
        msg = (
            f"ALLERGEN VIOLATION: '{v['recipe_name']}' ({v['recipe_id']}) "
            f"contains {', '.join(v['matched_allergens'])}."
        )
        allergen_violation_msgs.append(msg)
        issues.append(msg)
        suggestions.append(f"Replace {v['recipe_id']} with an allergen-safe alternative.")

    # 2. Disliked ingredient check.
    disliked = {d.strip().lower() for d in (disliked_ingredients or []) if d.strip()}
    if disliked:
        for rid in recipe_ids:
            recipe = catalog[rid]
            matched_disliked = [
                ing.name
                for ing in recipe.ingredients
                if any(d in ing.name.lower() for d in disliked)
            ]
            if matched_disliked:
                joined = ", ".join(matched_disliked)
                issues.append(f"Disliked ingredient in '{recipe.name}' ({rid}): {joined}.")
                suggestions.append(f"Swap {rid} to avoid {joined}.")

    # 3. Budget check.
    net_cost = float(cost_data["net_grocery_cost_usd"])
    within_budget = net_cost <= budget_usd
    if not within_budget:
        overage = round(net_cost - budget_usd, 2)
        issues.append(
            f"Over budget by ${overage:.2f}: "
            f"net grocery cost ${net_cost:.2f} exceeds ${budget_usd:.2f}."
        )
        per_recipe = cost_data["per_recipe_gross_cost_usd"]
        if per_recipe:
            priciest_id = max(per_recipe, key=lambda k: per_recipe[k])
            priciest_name = catalog[priciest_id].name
            suggestions.append(
                f"Replace highest-cost recipe '{priciest_name}' ({priciest_id}, "
                f"gross ${per_recipe[priciest_id]:.2f}) with a budget recipe."
            )

    # 4. Expiring item utilization check.
    pantry_expiring = [
        item.name
        for item in get_pantry_snapshot()
        if item.days_until_expiry is not None and item.days_until_expiry <= 3
    ]
    expiring_used: list[str] = cost_data["expiring_pantry_items_used"]
    uses_expiring = (len(expiring_used) > 0) or (len(pantry_expiring) == 0)
    if not uses_expiring:
        issues.append(
            f"Plan uses 0 expiring pantry items; consider using: {', '.join(pantry_expiring[:4])}."
        )
        suggestions.append(
            f"Include at least one recipe using expiring items ({', '.join(pantry_expiring[:3])})."
        )

    # 5. Nutrition balance check.
    if nutrition_data["low_protein_warning"]:
        issues.append(
            f"Average protein is low "
            f"({nutrition_data['avg_protein_g_per_serving']}g/serving; target >= 18g)."
        )
        suggestions.append("Swap one low-protein meal for a higher-protein recipe.")

    critique = CritiqueResult(
        approved=len(issues) == 0,
        within_budget=within_budget,
        allergen_safe=len(violations) == 0,
        uses_expiring_items=uses_expiring,
        allergen_violations=allergen_violation_msgs,
        net_cost_usd=net_cost,
        budget_usd=budget_usd,
        issues=issues,
        suggestions=suggestions,
    )
    status_label = "APPROVED" if critique.approved else "NEEDS_REVISION"
    return ToolResponse(
        status="ok",
        data=critique.model_dump(),
        message=f"Meal plan critique: {status_label} ({len(issues)} issue(s) found).",
    ).model_dump()
