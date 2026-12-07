"""Shelfie multi-agent ADK orchestration with strategic model routing and HITL hooks.

Architecture:
    User Request
      └── shelfie_coordinator (LlmAgent, FAST tier)
            ├── Direct pantry CRUD (with HITL confirmation for bulk expiry deletion)
            ├── Preference / Memory updates + ADK load_memory
            └── meal_planning_pipeline (SequentialAgent)
                  ├── 1. gather_stage (ParallelAgent)
                  │        ├── pantry_auditor_agent (FAST tier)  -> state["pantry_audit"]
                  │        └── recipe_scout_agent   (FAST tier)  -> state["candidate_recipes"]
                  ├── 2. refine_stage (LoopAgent, max_iterations=3)
                  │        ├── meal_planner_agent            (REASONING tier) -> draft_meal_plan
                  │        └── budget_nutrition_critic_agent (REASONING tier) -> critic_feedback
                  └── 3. shopping_list_agent (FAST tier, HITL commit hook)
"""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool, ToolContext, load_memory

from shelfie.config import ShelfieConfig, load_config
from shelfie.memory.preferences import (
    create_memory_service,
    get_user_preferences,
    save_user_preferences,
)
from shelfie.observability.callbacks import (
    after_agent_callback,
    after_model_callback,
    after_tool_callback,
    before_agent_callback,
    before_model_callback,
    before_tool_callback,
)
from shelfie.observability.tracing import configure_tracing
from shelfie.routing import select_model_for_agent
from shelfie.tools.pantry_tools import (
    add_pantry_item,
    clear_expired_pantry_items,
    consume_pantry_item,
    get_expiring_items,
    list_pantry_items,
)
from shelfie.tools.recipe_tools import (
    calculate_nutrition,
    estimate_plan_cost,
    get_recipe_details,
    search_recipes,
    validate_meal_plan,
)
from shelfie.tools.shopping_tools import (
    build_shopping_list,
    commit_meal_plan_and_shopping_list,
)


def exit_loop(approval_summary: str, tool_context: ToolContext) -> dict[str, Any]:
    """Terminate the meal-plan refinement loop once the critic approves the draft plan.

    Enforces a code-level invariant: refuses to escalate if the most recent
    `validate_meal_plan` check in session state did not pass.

    Args:
        approval_summary: Short confirmation explaining why the draft meal plan passed all checks.
        tool_context: ADK ToolContext used to check state and set `actions.escalate = True`.

    Returns:
        Structured dict indicating whether the loop exited or was rejected.
    """
    last_critique = tool_context.state.get("last_critique")
    if isinstance(last_critique, dict) and not last_critique.get("approved", False):
        return {
            "status": "error",
            "data": {"approved": False, "issues": last_critique.get("issues", [])},
            "message": (
                "Cannot exit loop: the latest validate_meal_plan result was NOT approved. "
                "Address all remaining issues before calling exit_loop."
            ),
        }

    tool_context.state["plan_approved"] = True
    tool_context.state["critic_feedback"] = f"APPROVED: {approval_summary}"
    tool_context.actions.escalate = True
    return {
        "status": "ok",
        "data": {"approved": True, "summary": approval_summary},
        "message": "Meal plan approved; exiting refinement loop.",
    }


def _pantry_tools_for_coordinator(cfg: ShelfieConfig) -> list[Any]:
    # Bulk expiry deletion always requires explicit human-in-the-loop confirmation.
    confirmed_clear_expired = FunctionTool(
        clear_expired_pantry_items,
        require_confirmation=True,
    )
    if cfg.use_mcp:
        from shelfie.tools.mcp_pantry_server import create_pantry_mcp_toolset

        return [create_pantry_mcp_toolset(), confirmed_clear_expired]
    return [
        list_pantry_items,
        get_expiring_items,
        add_pantry_item,
        consume_pantry_item,
        confirmed_clear_expired,
    ]


def _pantry_tools_for_auditor(cfg: ShelfieConfig) -> list[Any]:
    if cfg.use_mcp:
        from shelfie.tools.mcp_pantry_server import create_pantry_mcp_toolset

        return [create_pantry_mcp_toolset(tool_filter=["list_pantry_items", "get_expiring_items"])]
    return [list_pantry_items, get_expiring_items]


def build_meal_planning_pipeline(config: ShelfieConfig | None = None) -> SequentialAgent:
    """Construct the Parallel -> Loop -> Sequential meal-planning workflow pipeline."""
    cfg = config or load_config()

    # Stage 1A: Pantry Auditor (FAST tier — deterministic tool lookup)
    pantry_auditor_agent = LlmAgent(
        name="pantry_auditor_agent",
        model=select_model_for_agent("pantry_auditor_agent", cfg).model_name,
        description="Audits current pantry inventory and flags items expiring soon.",
        instruction=(
            "You are Shelfie's Pantry Auditor.\n"
            "1. Call `get_expiring_items(days=3)` to identify urgent/expiring ingredients.\n"
            "2. Call `list_pantry_items(limit=25)` to see available staples.\n"
            "3. Produce a concise bulleted summary listing:\n"
            "   - Expiring soon (name, quantity, unit, days_until_expiry)\n"
            "   - Key available staples (name, quantity, unit)\n"
            "Keep your response compact so downstream agents stay focused."
        ),
        tools=_pantry_tools_for_auditor(cfg),
        output_key="pantry_audit",
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    # Stage 1B: Recipe Scout (FAST tier — escalates dynamically on >= 3 allergies)
    recipe_scout_agent = LlmAgent(
        name="recipe_scout_agent",
        model=select_model_for_agent("recipe_scout_agent", cfg).model_name,
        description="Finds allergen-safe recipes aligned with preferences and pantry items.",
        instruction=(
            "You are Shelfie's Recipe Scout.\n"
            "1. Call `get_user_preferences()` for household allergies, diet, budget, "
            "and disliked foods.\n"
            "2. Call `get_expiring_items(days=3)` to know which ingredients to prioritize.\n"
            "3. Call `search_recipes(...)` passing:\n"
            "   - `ingredients`: names of expiring items plus core staples\n"
            "   - `exclude_allergens`: ALL household allergies (saved + mentioned)\n"
            "   - `exclude_ingredients`: disliked ingredients\n"
            "   - `diet`: the user's diet if specified\n"
            "   - `limit`: 10\n"
            "4. Summarize the safe candidate recipes concisely with exact `recipe_id`, name, "
            "meal_type, estimated_gross_cost_usd, matched pantry ingredients, and macros."
        ),
        tools=[get_user_preferences, get_expiring_items, search_recipes, get_recipe_details],
        output_key="candidate_recipes",
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    gather_stage = ParallelAgent(
        name="gather_stage",
        description="Concurrently audits pantry expiry and scouts allergen-safe candidate recipes.",
        sub_agents=[pantry_auditor_agent, recipe_scout_agent],
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
    )

    # Stage 2A: Meal Planner (REASONING tier — multi-constraint optimization)
    meal_planner_agent = LlmAgent(
        name="meal_planner_agent",
        model=select_model_for_agent("meal_planner_agent", cfg).model_name,
        description="Drafts or refines a pantry-first weekly meal plan using tool calculations.",
        instruction=(
            "You are Shelfie's Meal Planner.\n"
            "Context from previous stages:\n"
            "- Household preferences: {user_preferences?}\n"
            "- Pantry audit: {pantry_audit?}\n"
            "- Candidate recipes: {candidate_recipes?}\n"
            "- Critic feedback from prior iteration (if any): {critic_feedback?}\n\n"
            "Instructions:\n"
            "1. Select a balanced set of recipes (default 5 dinners or the requested count) "
            "from `candidate_recipes` using ONLY exact recipe IDs from the catalog.\n"
            "2. Prioritize recipes that consume expiring pantry items.\n"
            "3. Strictly exclude ALL user allergies and disliked ingredients.\n"
            "4. If critic feedback lists issues (over budget, allergen violation, low protein), "
            "swap flagged recipes and call `search_recipes` for cheaper/safer options.\n"
            "5. ALWAYS call `estimate_plan_cost(recipe_ids, household_size)` and "
            "`calculate_nutrition(recipe_ids, household_size)` — never compute math by hand.\n"
            "6. Output a concise structured draft listing each day/meal with exact `recipe_id`, "
            "recipe name, tool-computed net grocery cost, pantry savings, and macro averages."
        ),
        tools=[search_recipes, estimate_plan_cost, calculate_nutrition],
        output_key="draft_meal_plan",
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    # Stage 2B: Budget & Nutrition Critic (REASONING tier — adversarial validation)
    budget_nutrition_critic_agent = LlmAgent(
        name="budget_nutrition_critic_agent",
        model=select_model_for_agent("budget_nutrition_critic_agent", cfg).model_name,
        description="Audits draft meal plans for allergens, budget, expiry usage, and nutrition.",
        instruction=(
            "You are Shelfie's Budget & Nutrition Critic.\n"
            "Review the current draft meal plan:\n"
            "{draft_meal_plan?}\n\n"
            "Household preferences:\n"
            "{user_preferences?}\n\n"
            "Instructions:\n"
            "1. Extract the exact list of `recipe_ids` from the draft meal plan.\n"
            "2. Call `validate_meal_plan(recipe_ids=..., budget_usd=..., exclude_allergens=..., "
            "disliked_ingredients=..., household_size=...)` using the user's requested budget "
            "(or saved weekly_budget_usd) and allergies.\n"
            "3. Inspect `data.approved` from the tool result:\n"
            "   - If `approved` is True: call `exit_loop(approval_summary=...)` immediately.\n"
            "   - If `approved` is False: do NOT call `exit_loop`. Output clear, specific revision "
            "instructions listing every issue and which recipe_id(s) to replace."
        ),
        tools=[validate_meal_plan, exit_loop],
        output_key="critic_feedback",
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    refine_stage = LoopAgent(
        name="refine_stage",
        description="Refines the meal plan until allergen, budget, expiry, and nutrition pass.",
        sub_agents=[meal_planner_agent, budget_nutrition_critic_agent],
        max_iterations=cfg.max_refinement_iterations,
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
    )

    # Stage 3: Shopping List Formatter (FAST tier + HITL commit hook)
    shopping_list_agent = LlmAgent(
        name="shopping_list_agent",
        model=select_model_for_agent("shopping_list_agent", cfg).model_name,
        description="Generates the final pantry-diffed grocery list and weekly meal summary.",
        instruction=(
            "You are Shelfie's Shopping List Formatter.\n"
            "Approved draft meal plan:\n"
            "{draft_meal_plan?}\n\n"
            "Critic verification:\n"
            "{critic_feedback?}\n\n"
            "Household preferences:\n"
            "{user_preferences?}\n\n"
            "Instructions:\n"
            "1. Extract the exact `recipe_ids` from the approved meal plan.\n"
            "2. Call `build_shopping_list(recipe_ids=..., budget_usd=..., household_size=...)`.\n"
            "3. Present a clean, friendly final response containing:\n"
            "   - Weekly Meal Plan table/list (highlighting expiring pantry items used)\n"
            "   - Pantry-Diffed Shopping List grouped by aisle (items still needed to buy)\n"
            "   - Items Already Covered by Pantry (showing food waste & money saved)\n"
            "   - Budget & Nutrition Summary using ONLY exact numbers returned by tools.\n"
            "4. Ask the user if they would like to commit this plan and deduct pantry items "
            "(only call `commit_meal_plan_and_shopping_list` when the user asks to commit, "
            "which enforces ADK human-in-the-loop confirmation)."
        ),
        tools=[build_shopping_list, calculate_nutrition, commit_meal_plan_and_shopping_list],
        output_key="final_shopping_list_summary",
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )

    return SequentialAgent(
        name="meal_planning_pipeline",
        description=(
            "End-to-end pantry-first meal planning pipeline: gathers pantry/recipes in parallel, "
            "refines against budget & allergens, and formats a pantry-diffed shopping list."
        ),
        sub_agents=[gather_stage, refine_stage, shopping_list_agent],
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
    )


def build_root_agent(config: ShelfieConfig | None = None) -> LlmAgent:
    """Build the Shelfie root coordinator agent with strategic routing, HITL hooks, and memory."""
    cfg = config or load_config()
    meal_planning_pipeline = build_meal_planning_pipeline(cfg)

    coordinator_tools: list[Any] = [
        *_pantry_tools_for_coordinator(cfg),
        commit_meal_plan_and_shopping_list,
        save_user_preferences,
        get_user_preferences,
        load_memory,
    ]

    return LlmAgent(
        name="shelfie_coordinator",
        model=select_model_for_agent("shelfie_coordinator", cfg).model_name,
        description=(
            "Shelfie — Pantry-to-Plate Meal Planner concierge. Manages pantry inventory, "
            "household dietary preferences & memory, and coordinates weekly meal planning."
        ),
        instruction=(
            "You are Shelfie, a helpful Pantry-to-Plate Meal Planner concierge.\n\n"
            "Routing rules:\n"
            "1. **Preferences & Memory**:\n"
            "   - Whenever the user mentions allergies, dietary restrictions, household size, "
            "weekly budget, or liked/disliked foods, ALWAYS call `save_user_preferences(...)`.\n"
            "   - If the user references past conversations or preferences ('last week', "
            "'what I disliked'), call `load_memory` and `get_user_preferences`.\n"
            "2. **Quick Pantry Operations**:\n"
            "   - For pantry questions ('what is expiring?', 'show my pantry') or updates "
            "('I bought 2 avocados', 'I used 200g spinach'), handle them directly using "
            "pantry tools (`list_pantry_items`, `get_expiring_items`, `add_pantry_item`, "
            "`consume_pantry_item`).\n"
            "   - For bulk cleanup of expired items ('clear expired items'), call "
            "`clear_expired_pantry_items` (requires explicit human confirmation).\n"
            "3. **Weekly Meal Planning & Shopping Lists**:\n"
            "   - When the user asks to plan meals or build a grocery list:\n"
            "     a. If the request includes new constraints (e.g. budget '$50' or allergy "
            "'peanut allergy'), call `save_user_preferences(...)` FIRST to persist them.\n"
            "     b. Then delegate immediately to `meal_planning_pipeline`.\n"
            "4. **Committing a Plan (Human-in-the-Loop)**:\n"
            "   - When the user asks to lock in or commit an approved meal plan and deduct "
            "pantry stock, call `commit_meal_plan_and_shopping_list(...)` so ADK's "
            "confirmation hook obtains explicit human sign-off before mutating inventory.\n\n"
            "Safety & Accuracy:\n"
            "- Never invent grocery prices, calories, or recipe IDs; rely strictly on tools.\n"
            "- Never suggest recipes containing any allergen saved in user preferences."
        ),
        tools=coordinator_tools,
        sub_agents=[meal_planning_pipeline],
        before_agent_callback=before_agent_callback,
        after_agent_callback=after_agent_callback,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def create_runner(
    config: ShelfieConfig | None = None,
    *,
    app_name: str = "shelfie",
) -> Runner:
    """Create a configured ADK Runner with session and long-term memory services attached."""
    cfg = config or load_config()
    configure_tracing(cfg)
    return Runner(
        agent=build_root_agent(cfg),
        app_name=app_name,
        session_service=InMemorySessionService(),
        memory_service=create_memory_service(cfg),
    )


# Configure OpenTelemetry tracing and expose `root_agent` for `adk web` / `adk api_server`.
configure_tracing()
root_agent = build_root_agent()
