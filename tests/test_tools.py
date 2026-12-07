"""Deterministic unit tests for Shelfie pantry, recipe, shopping, MCP, and memory tools."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from google.adk.memory import InMemoryMemoryService
from google.adk.tools.mcp_tool import McpToolset

from shelfie.config import load_config
from shelfie.memory.preferences import (
    create_memory_service,
    get_user_preferences,
    save_user_preferences,
)
from shelfie.tools.mcp_pantry_server import build_mcp_pantry_server, create_pantry_mcp_toolset
from shelfie.tools.pantry_tools import (
    add_pantry_item,
    consume_pantry_item,
    get_expiring_items,
    list_pantry_items,
)
from shelfie.tools.recipe_tools import (
    calculate_nutrition,
    estimate_plan_cost,
    get_recipe_details,
    search_recipes,
)
from shelfie.tools.shopping_tools import build_shopping_list
from tests.conftest import FakeContext


class TestPantryTools:
    """Tests for SQLite-backed pantry CRUD and expiry lookup tools."""

    def test_list_pantry_items_seeded_and_sorted_by_expiry(self) -> None:
        resp = list_pantry_items(limit=10)
        assert resp["status"] == "ok"
        items = resp["data"]["items"]
        assert resp["data"]["total_count"] == 20
        assert resp["data"]["returned_count"] == 10
        expiry_dates = [item["expiry_date"] for item in items]
        assert expiry_dates == sorted(expiry_dates)
        assert items[0]["name"] == "spinach"

    def test_list_pantry_items_category_filter_and_limit_validation(self) -> None:
        produce = list_pantry_items(category="produce")
        assert produce["status"] == "ok"
        assert all(item["category"] == "produce" for item in produce["data"]["items"])

        invalid = list_pantry_items(limit=0)
        assert invalid["status"] == "error"

    def test_get_expiring_items_returns_urgent_and_soon(self) -> None:
        resp = get_expiring_items(days=3)
        assert resp["status"] == "ok"
        expiring_names = {item["name"] for item in resp["data"]["expiring_items"]}
        assert {
            "spinach",
            "chicken thighs",
            "greek yogurt",
            "cherry tomatoes",
            "firm tofu",
        } <= expiring_names

        urgencies = {item["name"]: item["urgency"] for item in resp["data"]["expiring_items"]}
        assert urgencies["spinach"] == "urgent"
        assert urgencies["cherry tomatoes"] == "soon"

        negative = get_expiring_items(days=-1)
        assert negative["status"] == "error"

    def test_add_pantry_item_new_and_upsert_with_unit_conversion(self) -> None:
        future_date = (date.today() + timedelta(days=5)).isoformat()
        created = add_pantry_item(
            name="avocado",
            quantity=2,
            unit="count",
            expiry_date=future_date,
            category="produce",
        )
        assert created["status"] == "ok"
        assert created["data"]["name"] == "avocado"
        assert created["data"]["quantity"] == 2.0

        # Adding 0.5 kg of brown rice should convert and add 500g to existing 800g.
        merged = add_pantry_item(
            name="brown rice",
            quantity=0.5,
            unit="kg",
            expiry_date=future_date,
            category="grains",
        )
        assert merged["status"] == "ok"
        assert merged["data"]["unit"] == "g"
        assert merged["data"]["quantity"] == pytest.approx(1300.0)
        # Should preserve earliest expiry date.
        assert merged["data"]["expiry_date"] == future_date

    def test_add_pantry_item_validation_errors(self) -> None:
        valid_date = (date.today() + timedelta(days=5)).isoformat()
        assert add_pantry_item("lime", -2, "count", valid_date)["status"] == "error"
        assert add_pantry_item("lime", 2, "count", "not-a-date")["status"] == "error"
        # Unit mismatch against existing 'spinach' (stored in 'g').
        mismatch = add_pantry_item("spinach", 2, "count", valid_date)
        assert mismatch["status"] == "error"
        assert "Unit mismatch" in mismatch["message"]

    def test_consume_pantry_item_partial_full_and_errors(self) -> None:
        partial = consume_pantry_item("spinach", 50)
        assert partial["status"] == "ok"
        assert partial["data"]["remaining_quantity"] == pytest.approx(150.0)
        assert partial["data"]["removed"] is False

        depleted = consume_pantry_item("spinach", 150)
        assert depleted["status"] == "ok"
        assert depleted["data"]["removed"] is True

        missing = consume_pantry_item("spinach", 10)
        assert missing["status"] == "error"

        too_much = consume_pantry_item("eggs", 99)
        assert too_much["status"] == "error"

        invalid_qty = consume_pantry_item("eggs", 0)
        assert invalid_qty["status"] == "error"


class TestRecipeAndShoppingTools:
    """Tests for recipe search, deterministic cost math, nutrition math, and shopping diff."""

    def test_search_recipes_prioritizes_pantry_and_excludes_allergens(self) -> None:
        resp = search_recipes(
            ingredients=["spinach", "chicken thighs", "cherry tomatoes"],
            exclude_allergens=["nuts"],
            limit=10,
        )
        assert resp["status"] == "ok"
        recipes = resp["data"]["recipes"]
        assert len(recipes) > 0
        # Top result should leverage our expiring ingredients.
        assert recipes[0]["id"] == "rec_001"
        # 'nuts' alias must exclude both peanuts (rec_005, rec_013) and tree_nuts (rec_009).
        returned_ids = {r["id"] for r in recipes}
        assert "rec_005" not in returned_ids
        assert "rec_009" not in returned_ids
        assert "rec_013" not in returned_ids
        assert resp["data"]["excluded_for_allergens"] == 3

    def test_search_recipes_diet_meal_type_and_disliked_filters(self) -> None:
        resp = search_recipes(
            diet="vegan",
            exclude_ingredients=["tofu"],
            max_prep_mins=35,
        )
        assert resp["status"] == "ok"
        for recipe in resp["data"]["recipes"]:
            assert "vegan" in recipe["diet_tags"]
            details = get_recipe_details(recipe["id"])["data"]
            assert all("tofu" not in ing["name"].lower() for ing in details["ingredients"])

        bad_meal = search_recipes(meal_type="brunch")
        assert bad_meal["status"] == "error"

    def test_estimate_plan_cost_exact_pantry_savings_and_scaling(self) -> None:
        # rec_001 uses 100% ingredients already present in the seeded pantry.
        resp = estimate_plan_cost(["rec_001"], household_size=2)
        assert resp["status"] == "ok"
        data = resp["data"]
        assert data["gross_cost_usd"] == pytest.approx(12.45)
        assert data["pantry_savings_usd"] == pytest.approx(12.45)
        assert data["net_grocery_cost_usd"] == pytest.approx(0.0)
        assert "spinach" in data["expiring_pantry_items_used"]
        assert "chicken thighs" in data["expiring_pantry_items_used"]

        # Scaling household_size from 2 -> 4 doubles chicken thighs need to 800g;
        # pantry has 600g -> must buy 200g chicken thighs ($2.60) and 40g spinach ($0.80).
        scaled = estimate_plan_cost(["rec_001"], household_size=4)
        assert scaled["status"] == "ok"
        assert scaled["data"]["gross_cost_usd"] == pytest.approx(24.90)
        assert scaled["data"]["net_grocery_cost_usd"] > 0.0
        assert scaled["data"]["pantry_savings_usd"] < scaled["data"]["gross_cost_usd"]

    def test_calculate_nutrition_exact_averages(self) -> None:
        resp = calculate_nutrition(["rec_001", "rec_002"])
        assert resp["status"] == "ok"
        data = resp["data"]
        assert data["meal_count"] == 2
        assert data["avg_calories_per_serving"] == pytest.approx((520 + 410) / 2)
        assert data["avg_protein_g_per_serving"] == pytest.approx((42 + 26) / 2)
        assert data["low_protein_warning"] is False

        assert calculate_nutrition([])["status"] == "error"
        assert calculate_nutrition(["rec_999"])["status"] == "error"

    def test_build_shopping_list_subtracts_pantry_and_checks_budget(self) -> None:
        # rec_001 (in pantry) + rec_003 (cucumber) + rec_012 (red lentils, vegetable broth)
        resp = build_shopping_list(
            ["rec_001", "rec_003", "rec_012"], budget_usd=25.0, household_size=2
        )
        assert resp["status"] == "ok"
        data = resp["data"]
        assert data["within_budget"] is True
        assert data["pantry_savings_usd"] > 0
        buy_names = {item["name"] for item in data["items"]}
        assert {"cucumber", "red lentils", "vegetable broth"} <= buy_names
        # Ingredients fully covered by pantry should NOT appear in items to buy.
        assert "olive oil" not in buy_names
        assert "chicken thighs" not in buy_names
        assert "olive oil" in data["pantry_covered_items"]
        assert data["net_grocery_cost_usd"] < data["gross_cost_usd"]

        # Expensive plan over tight $15 budget must flag within_budget=False.
        expensive = build_shopping_list(["rec_010", "rec_011", "rec_016"], budget_usd=15.0)
        assert expensive["status"] == "ok"
        assert expensive["data"]["within_budget"] is False
        assert expensive["data"]["budget_delta_usd"] < 0


class TestMemoryAndMcp:
    """Tests for preference persistence, ADK MemoryService factory, and local MCP server."""

    def test_save_and_get_preferences_persists_and_syncs_state(
        self, fake_context: FakeContext
    ) -> None:
        saved = save_user_preferences(
            allergies=["nuts", "dairy"],
            household_size=3,
            weekly_budget_usd=60.0,
            disliked_ingredients=["mushrooms"],
            tool_context=fake_context,  # type: ignore[arg-type]
        )
        assert saved["status"] == "ok"
        assert saved["data"]["allergies"] == ["dairy", "peanuts", "tree_nuts"]
        assert fake_context.state["active_allergies"] == ["dairy", "peanuts", "tree_nuts"]
        assert fake_context.state["weekly_budget_usd"] == 60.0

        # Partial update should keep existing allergies and household size intact.
        updated = save_user_preferences(
            diet="vegetarian",
            tool_context=fake_context,  # type: ignore[arg-type]
        )
        assert updated["status"] == "ok"
        assert updated["data"]["diet"] == "vegetarian"
        assert updated["data"]["allergies"] == ["dairy", "peanuts", "tree_nuts"]
        assert updated["data"]["household_size"] == 3

        # Fresh context should still read persisted SQLite values.
        fresh_ctx = FakeContext(user_id=fake_context.user_id)
        loaded = get_user_preferences(tool_context=fresh_ctx)  # type: ignore[arg-type]
        assert loaded["status"] == "ok"
        assert loaded["data"]["weekly_budget_usd"] == 60.0
        assert fresh_ctx.state["active_allergies"] == ["dairy", "peanuts", "tree_nuts"]

        # Validation error on invalid budget.
        bad = save_user_preferences(weekly_budget_usd=-10.0)
        assert bad["status"] == "error"

    def test_create_memory_service_local_and_vertex_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        svc = create_memory_service(load_config())
        assert isinstance(svc, InMemoryMemoryService)

        monkeypatch.setenv("SHELFIE_MEMORY_BACKEND", "vertex_ai")
        monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
        monkeypatch.delenv("VERTEX_AGENT_ENGINE_ID", raising=False)
        with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
            create_memory_service(load_config())

    def test_mcp_pantry_server_and_toolset_factory(self) -> None:
        server = build_mcp_pantry_server()
        assert server is not None
        toolset = create_pantry_mcp_toolset(tool_filter=["list_pantry_items", "get_expiring_items"])
        assert isinstance(toolset, McpToolset)
