"""Strategic multi-model routing for Shelfie agents.

Routes low-latency intent classification, deterministic tool calling, and formatting
to the fast model tier (`SHELFIE_FAST_MODEL`, default `gemini-3.8-flash`), while
routing multi-constraint meal optimization, adversarial critique, and complex
error-recovery turns to the reasoning model tier (`SHELFIE_REASONING_MODEL`,
default `gemini-3.8-pro`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from shelfie.config import ShelfieConfig, load_config


class ModelTier(StrEnum):
    """Supported LLM capability/cost tiers for strategic routing."""

    FAST = "fast"
    REASONING = "reasoning"


@dataclass(frozen=True)
class ModelRouteDecision:
    """Explainable record of which model tier was selected and why."""

    agent_name: str
    tier: ModelTier
    model_name: str
    reason: str
    escalated: bool = False


# Static role-to-tier policy balancing latency/cost against constraint complexity.
AGENT_TIER_POLICY: dict[str, ModelTier] = {
    "shelfie_coordinator": ModelTier.FAST,
    "pantry_auditor_agent": ModelTier.FAST,
    "recipe_scout_agent": ModelTier.FAST,
    "meal_planner_agent": ModelTier.REASONING,
    "budget_nutrition_critic_agent": ModelTier.REASONING,
    "shopping_list_agent": ModelTier.FAST,
}


def select_model_for_agent(
    agent_name: str,
    config: ShelfieConfig | None = None,
) -> ModelRouteDecision:
    """Select the default model tier for a named agent based on task complexity."""
    cfg = config or load_config()
    tier = AGENT_TIER_POLICY.get(agent_name, ModelTier.FAST)
    if tier == ModelTier.REASONING:
        return ModelRouteDecision(
            agent_name=agent_name,
            tier=ModelTier.REASONING,
            model_name=cfg.reasoning_model_name,
            reason="multi_constraint_planning_or_critique",
            escalated=False,
        )
    return ModelRouteDecision(
        agent_name=agent_name,
        tier=ModelTier.FAST,
        model_name=cfg.fast_model_name,
        reason="low_latency_routing_or_structured_tool_execution",
        escalated=False,
    )


def select_runtime_model(
    agent_name: str,
    state: Mapping[str, Any] | None = None,
    config: ShelfieConfig | None = None,
) -> ModelRouteDecision:
    """Dynamically refine the model choice at runtime using session state complexity signals.

    Escalates a FAST-tier agent to the REASONING tier when:
    - A guardrail block occurred earlier in the turn (`temp:guardrail_blocked == True`),
    - Multiple tool errors require recovery (`temp:tool_error_count >= 2`), or
    - Strict multi-allergen (>= 3 allergies) constraints are active during recipe scouting.
    """
    cfg = config or load_config()
    base = select_model_for_agent(agent_name, cfg)
    if base.tier == ModelTier.REASONING or not state:
        return base

    if bool(state.get("temp:guardrail_blocked")):
        return ModelRouteDecision(
            agent_name=agent_name,
            tier=ModelTier.REASONING,
            model_name=cfg.reasoning_model_name,
            reason="escalated_after_guardrail_block",
            escalated=True,
        )

    tool_errors = int(state.get("temp:tool_error_count") or 0)
    if tool_errors >= 2:
        return ModelRouteDecision(
            agent_name=agent_name,
            tier=ModelTier.REASONING,
            model_name=cfg.reasoning_model_name,
            reason="escalated_after_repeated_tool_errors",
            escalated=True,
        )

    active_allergies = state.get("active_allergies") or []
    if (
        agent_name == "recipe_scout_agent"
        and isinstance(active_allergies, list)
        and len(active_allergies) >= 3
    ):
        return ModelRouteDecision(
            agent_name=agent_name,
            tier=ModelTier.REASONING,
            model_name=cfg.reasoning_model_name,
            reason="escalated_multi_allergen_scouting",
            escalated=True,
        )

    return base
