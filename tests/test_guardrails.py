"""Deterministic unit tests for hard allergen, budget, and loop-exit guardrails."""

from __future__ import annotations

from shelfie.agent import exit_loop
from shelfie.memory.preferences import save_user_preferences
from shelfie.observability.callbacks import before_tool_callback
from shelfie.tools.recipe_tools import find_allergen_violations, validate_meal_plan
from tests.conftest import FakeContext, FakeTool


class TestAllergenGuardrails:
    """Verify code-level allergen enforcement independent of prompt compliance."""

    def test_find_allergen_violations_catches_aliases_and_avoids_oat_milk_false_positive(
        self,
    ) -> None:
        # 'nuts' must match both peanuts (rec_005, rec_013) and tree_nuts (rec_009).
        violations = find_allergen_violations(
            ["rec_001", "rec_005", "rec_009", "rec_013"], ["nuts"]
        )
        violated_ids = {v["recipe_id"] for v in violations}
        assert violated_ids == {"rec_005", "rec_009", "rec_013"}

        # rec_013 uses oat milk (dairy-free) and must NOT trigger a dairy allergen violation.
        dairy_violations = find_allergen_violations(["rec_013"], ["dairy"])
        assert dairy_violations == []

    def test_before_tool_callback_injects_saved_allergies_into_search(
        self, fake_context: FakeContext
    ) -> None:
        save_user_preferences(allergies=["peanuts"], tool_context=fake_context)  # type: ignore[arg-type]

        args: dict[str, object] = {"ingredients": ["tofu"], "exclude_allergens": []}
        result = before_tool_callback(
            FakeTool("search_recipes"),  # type: ignore[arg-type]
            args,
            fake_context,  # type: ignore[arg-type]
        )
        assert result is None
        assert args["exclude_allergens"] == ["peanuts"]

    def test_before_tool_callback_blocks_unsafe_recipes_in_planning_tools(
        self, fake_context: FakeContext
    ) -> None:
        save_user_preferences(allergies=["peanuts", "shellfish"], tool_context=fake_context)  # type: ignore[arg-type]

        for tool_name in ("estimate_plan_cost", "build_shopping_list", "calculate_nutrition"):
            blocked = before_tool_callback(
                FakeTool(tool_name),  # type: ignore[arg-type]
                {"recipe_ids": ["rec_001", "rec_005"]},
                fake_context,  # type: ignore[arg-type]
            )
            assert blocked is not None
            assert blocked["status"] == "error"
            assert blocked["data"]["blocked_by_guardrail"] is True
            assert blocked["data"]["guardrail"] == "allergen_exclusion"

    def test_before_tool_callback_allows_safe_recipes(self, fake_context: FakeContext) -> None:
        save_user_preferences(allergies=["peanuts", "shellfish"], tool_context=fake_context)  # type: ignore[arg-type]

        allowed = before_tool_callback(
            FakeTool("build_shopping_list"),  # type: ignore[arg-type]
            {"recipe_ids": ["rec_001", "rec_012", "rec_014"], "budget_usd": 45.0},
            fake_context,  # type: ignore[arg-type]
        )
        assert allowed is None

    def test_before_tool_callback_blocks_non_positive_budget(
        self, fake_context: FakeContext
    ) -> None:
        blocked = before_tool_callback(
            FakeTool("build_shopping_list"),  # type: ignore[arg-type]
            {"recipe_ids": ["rec_001"], "budget_usd": 0},
            fake_context,  # type: ignore[arg-type]
        )
        assert blocked is not None
        assert blocked["status"] == "error"
        assert blocked["data"]["guardrail"] == "budget_positive"


class TestBudgetAndCriticValidation:
    """Verify deterministic Budget & Nutrition Critic validation and loop-exit invariants."""

    def test_validate_meal_plan_approves_valid_pantry_first_plan(self) -> None:
        resp = validate_meal_plan(
            recipe_ids=["rec_001", "rec_002", "rec_003", "rec_014"],
            budget_usd=40.0,
            exclude_allergens=["peanuts", "tree_nuts", "shellfish"],
            household_size=2,
        )
        assert resp["status"] == "ok"
        critique = resp["data"]
        assert critique["approved"] is True
        assert critique["within_budget"] is True
        assert critique["allergen_safe"] is True
        assert critique["uses_expiring_items"] is True
        assert critique["issues"] == []

    def test_validate_meal_plan_catches_budget_overrun_and_suggests_priciest_swap(self) -> None:
        resp = validate_meal_plan(
            recipe_ids=["rec_001", "rec_010", "rec_016"],
            budget_usd=25.0,
            household_size=2,
        )
        assert resp["status"] == "ok"
        critique = resp["data"]
        assert critique["approved"] is False
        assert critique["within_budget"] is False
        assert any("Over budget" in issue for issue in critique["issues"])
        # Ribeye steak (rec_016) is the priciest recipe and should be flagged for replacement.
        assert any("rec_016" in s for s in critique["suggestions"])

    def test_validate_meal_plan_catches_allergen_and_disliked_ingredient(self) -> None:
        resp = validate_meal_plan(
            recipe_ids=["rec_001", "rec_005"],
            budget_usd=60.0,
            exclude_allergens=["peanuts"],
            disliked_ingredients=["tofu"],
        )
        assert resp["status"] == "ok"
        critique = resp["data"]
        assert critique["approved"] is False
        assert critique["allergen_safe"] is False
        assert len(critique["allergen_violations"]) == 1
        assert any("Disliked ingredient" in issue for issue in critique["issues"])

    def test_validate_meal_plan_flags_zero_expiring_items(self) -> None:
        # rec_012 (Lentil Soup) + rec_015 (Veggie Fried Rice) use none of the 1-3d expiring items.
        resp = validate_meal_plan(
            recipe_ids=["rec_012", "rec_015"],
            budget_usd=50.0,
        )
        assert resp["status"] == "ok"
        critique = resp["data"]
        assert critique["uses_expiring_items"] is False
        assert critique["approved"] is False

    def test_exit_loop_refuses_escalation_when_last_critique_failed(
        self, fake_context: FakeContext
    ) -> None:
        fake_context.state["last_critique"] = {
            "approved": False,
            "issues": ["Over budget by $12.00"],
        }
        res = exit_loop("Looks fine", tool_context=fake_context)  # type: ignore[arg-type]
        assert res["status"] == "error"
        assert fake_context.actions.escalate is False
        assert fake_context.state.get("plan_approved") is None

    def test_exit_loop_escalates_when_last_critique_approved(
        self, fake_context: FakeContext
    ) -> None:
        fake_context.state["last_critique"] = {"approved": True, "issues": []}
        res = exit_loop("Within $40 budget and nut-free", tool_context=fake_context)  # type: ignore[arg-type]
        assert res["status"] == "ok"
        assert fake_context.actions.escalate is True
        assert fake_context.state["plan_approved"] is True
