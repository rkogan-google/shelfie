"""Pydantic data models for Shelfie tools, state, and agent outputs."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

CANONICAL_ALLERGENS: frozenset[str] = frozenset(
    {
        "peanuts",
        "tree_nuts",
        "dairy",
        "eggs",
        "soy",
        "gluten",
        "shellfish",
        "fish",
        "sesame",
    }
)

ALLERGEN_ALIASES: dict[str, list[str]] = {
    "nut": ["peanuts", "tree_nuts"],
    "nuts": ["peanuts", "tree_nuts"],
    "peanut": ["peanuts"],
    "tree nut": ["tree_nuts"],
    "tree nuts": ["tree_nuts"],
    "milk": ["dairy"],
    "lactose": ["dairy"],
    "egg": ["eggs"],
    "wheat": ["gluten"],
    "shrimp": ["shellfish"],
    "crab": ["shellfish"],
    "lobster": ["shellfish"],
}


def normalize_allergens(allergens: list[str] | None) -> list[str]:
    """Normalize user-provided allergen names into canonical allergen tags."""
    if not allergens:
        return []
    normalized: set[str] = set()
    for raw in allergens:
        cleaned = raw.strip().lower().replace("-", "_")
        if not cleaned:
            continue
        if cleaned in ALLERGEN_ALIASES:
            normalized.update(ALLERGEN_ALIASES[cleaned])
        elif cleaned.replace("_", " ") in ALLERGEN_ALIASES:
            normalized.update(ALLERGEN_ALIASES[cleaned.replace("_", " ")])
        else:
            normalized.add(cleaned)
    return sorted(normalized)


class ToolResponse(BaseModel):
    """Consistent structured response envelope returned by all Shelfie tools."""

    status: Literal["ok", "error"]
    data: Any = None
    message: str


class PantryItem(BaseModel):
    """An ingredient currently stored in the user's pantry."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: int | None = None
    name: str = Field(..., min_length=1, max_length=100)
    quantity: float = Field(..., gt=0)
    unit: str = Field(..., min_length=1, max_length=20)
    category: str = Field(default="pantry", min_length=1, max_length=40)
    expiry_date: str = Field(..., description="ISO-8601 date string (YYYY-MM-DD).")
    days_until_expiry: int | None = None

    @field_validator("name", "unit", "category")
    @classmethod
    def _lowercase_fields(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("expiry_date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        date.fromisoformat(value)
        return value


class RecipeIngredient(BaseModel):
    """A single ingredient requirement in a recipe."""

    name: str = Field(..., min_length=1)
    quantity: float = Field(..., gt=0)
    unit: str = Field(..., min_length=1)
    category: str = Field(default="pantry")
    estimated_cost_usd: float = Field(..., ge=0)


class NutritionInfo(BaseModel):
    """Macronutrient breakdown per serving."""

    calories: int = Field(..., ge=0)
    protein_g: float = Field(..., ge=0)
    carbs_g: float = Field(..., ge=0)
    fat_g: float = Field(..., ge=0)
    fiber_g: float = Field(..., ge=0)


class Recipe(BaseModel):
    """Full recipe record stored in the synthetic recipe catalog."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    meal_type: Literal["breakfast", "lunch", "dinner"]
    servings: int = Field(..., ge=1)
    prep_time_mins: int = Field(..., ge=1)
    diet_tags: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    summary: str = Field(..., min_length=1)
    nutrition_per_serving: NutritionInfo
    ingredients: list[RecipeIngredient]


class RecipeSummary(BaseModel):
    """Concise recipe representation returned to agents for context hygiene."""

    id: str
    name: str
    meal_type: Literal["breakfast", "lunch", "dinner"]
    servings: int
    prep_time_mins: int
    diet_tags: list[str]
    allergens: list[str]
    estimated_gross_cost_usd: float
    matched_pantry_ingredients: list[str] = Field(default_factory=list)
    calories_per_serving: int
    protein_g_per_serving: float
    summary: str


class UserPreferences(BaseModel):
    """Long-term household dietary preferences and budget constraints."""

    user_id: str = Field(default="default_user", min_length=1)
    allergies: list[str] = Field(default_factory=list)
    diet: str | None = None
    household_size: int = Field(default=2, ge=1, le=12)
    weekly_budget_usd: float = Field(default=75.0, gt=0)
    liked_ingredients: list[str] = Field(default_factory=list)
    disliked_ingredients: list[str] = Field(default_factory=list)

    @field_validator("allergies")
    @classmethod
    def _clean_allergies(cls, value: list[str]) -> list[str]:
        return normalize_allergens(value)

    @field_validator("liked_ingredients", "disliked_ingredients")
    @classmethod
    def _clean_ingredient_list(cls, value: list[str]) -> list[str]:
        return sorted({item.strip().lower() for item in value if item.strip()})

    @field_validator("diet")
    @classmethod
    def _clean_diet(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        return cleaned or None


class PlannedMeal(BaseModel):
    """A single meal entry in a weekly meal plan."""

    day: str = Field(..., min_length=1)
    meal_type: Literal["breakfast", "lunch", "dinner"]
    recipe_id: str = Field(..., min_length=1)
    recipe_name: str = Field(..., min_length=1)
    servings: int = Field(default=2, ge=1)
    uses_expiring_items: list[str] = Field(default_factory=list)


class MealPlan(BaseModel):
    """Structured weekly meal plan drafted by MealPlannerAgent."""

    meals: list[PlannedMeal] = Field(default_factory=list)
    estimated_net_cost_usd: float = Field(default=0.0, ge=0)
    pantry_savings_usd: float = Field(default=0.0, ge=0)
    avg_calories_per_meal: float = Field(default=0.0, ge=0)
    avg_protein_g_per_meal: float = Field(default=0.0, ge=0)
    notes: str = ""


class CritiqueResult(BaseModel):
    """Structured validation result from the Budget & Nutrition Critic."""

    approved: bool
    within_budget: bool
    allergen_safe: bool
    uses_expiring_items: bool
    allergen_violations: list[str] = Field(default_factory=list)
    net_cost_usd: float = Field(..., ge=0)
    budget_usd: float = Field(..., gt=0)
    issues: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class ShoppingListItem(BaseModel):
    """An individual grocery item to purchase after subtracting pantry stock."""

    name: str
    quantity_to_buy: float = Field(..., gt=0)
    unit: str
    category: str
    estimated_cost_usd: float = Field(..., ge=0)
    covered_by_pantry_qty: float = Field(default=0.0, ge=0)


class ShoppingList(BaseModel):
    """Pantry-diffed grocery shopping list with budget summary."""

    recipe_ids: list[str]
    items: list[ShoppingListItem]
    by_category: dict[str, list[ShoppingListItem]]
    pantry_covered_items: list[str]
    gross_cost_usd: float = Field(..., ge=0)
    pantry_savings_usd: float = Field(..., ge=0)
    net_grocery_cost_usd: float = Field(..., ge=0)
    budget_usd: float = Field(..., gt=0)
    within_budget: bool
    budget_delta_usd: float
