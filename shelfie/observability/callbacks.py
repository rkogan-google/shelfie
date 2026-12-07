"""Structured ADK callbacks for observability, token tracking, memory ingestion, and guardrails."""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from shelfie.memory.preferences import DEFAULT_USER_ID, load_preferences_record
from shelfie.observability.tracing import get_tracer
from shelfie.routing import select_runtime_model
from shelfie.schemas import ToolResponse, normalize_allergens
from shelfie.tools.recipe_tools import find_allergen_violations

logger = logging.getLogger("shelfie.observability")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

_ALLERGEN_ENFORCED_PLAN_TOOLS = frozenset(
    {
        "estimate_plan_cost",
        "build_shopping_list",
        "calculate_nutrition",
        "commit_meal_plan_and_shopping_list",
    }
)
_ROOT_AGENT_NAME = "shelfie_coordinator"


def _emit_structured_log(event: str, **fields: Any) -> None:
    payload = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event": event,
        **fields,
    }
    logger.info(json.dumps(payload, default=str, sort_keys=True))


def _resolve_active_allergies(context: Any) -> list[str]:
    """Collect authoritative household allergies from both session state and SQLite store."""
    combined: list[str] = []
    state = getattr(context, "state", None)
    if state is not None:
        state_allergies = state.get("active_allergies")
        if isinstance(state_allergies, list):
            combined.extend(str(a) for a in state_allergies)
        state_prefs = state.get("user_preferences")
        if isinstance(state_prefs, dict) and isinstance(state_prefs.get("allergies"), list):
            combined.extend(str(a) for a in state_prefs["allergies"])

    user_id = getattr(context, "user_id", None) or DEFAULT_USER_ID
    persisted = load_preferences_record(user_id=str(user_id))
    combined.extend(persisted.allergies)
    return normalize_allergens(combined)


def before_agent_callback(callback_context: CallbackContext) -> types.Content | None:
    """Log agent entry, start latency timer, and hydrate persisted preferences into state."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    invocation_id = getattr(callback_context, "invocation_id", "")
    callback_context.state[f"temp:agent_start:{agent_name}"] = time.perf_counter()

    # Ensure persisted preferences & allergies are hydrated into session state on turn 1.
    if "user_preferences" not in callback_context.state:
        user_id = getattr(callback_context, "user_id", None) or DEFAULT_USER_ID
        prefs = load_preferences_record(user_id=str(user_id))
        callback_context.state["user_preferences"] = prefs.model_dump()
        callback_context.state["active_allergies"] = list(prefs.allergies)
        callback_context.state["weekly_budget_usd"] = prefs.weekly_budget_usd
        callback_context.state["household_size"] = prefs.household_size

    _emit_structured_log(
        "agent_start",
        agent=agent_name,
        invocation_id=invocation_id,
        active_allergies=callback_context.state.get("active_allergies", []),
    )
    return None


async def after_agent_callback(callback_context: CallbackContext) -> types.Content | None:
    """Log agent completion with wall-clock latency and ingest completed sessions into memory."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    invocation_id = getattr(callback_context, "invocation_id", "")
    start_ts = callback_context.state.get(f"temp:agent_start:{agent_name}")
    latency_ms = round((time.perf_counter() - float(start_ts)) * 1000.0, 2) if start_ts else None

    _emit_structured_log(
        "agent_end",
        agent=agent_name,
        invocation_id=invocation_id,
        latency_ms=latency_ms,
    )

    if agent_name == _ROOT_AGENT_NAME:
        try:
            await callback_context.add_session_to_memory()
            _emit_structured_log(
                "memory_ingested",
                agent=agent_name,
                invocation_id=invocation_id,
            )
        except ValueError:
            # MemoryService is optional in standalone unit tests / minimal runners.
            _emit_structured_log(
                "memory_ingest_skipped",
                agent=agent_name,
                invocation_id=invocation_id,
                reason="memory_service_not_configured",
            )
    return None


def before_tool_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Log tool invocation metadata and enforce hard code-level allergen and budget guardrails."""
    tool_name = getattr(tool, "name", str(tool))
    agent_name = getattr(tool_context, "agent_name", "unknown_agent")
    tool_context.state[f"temp:tool_start:{tool_name}"] = time.perf_counter()

    _emit_structured_log(
        "tool_start",
        agent=agent_name,
        tool=tool_name,
        arg_keys=sorted(args.keys()),
    )

    # Hard budget sanity check.
    if "budget_usd" in args and args["budget_usd"] is not None:
        try:
            budget_val = float(args["budget_usd"])
        except (TypeError, ValueError):
            budget_val = -1.0
        if budget_val <= 0:
            tool_context.state["temp:guardrail_blocked"] = True
            _emit_structured_log(
                "guardrail_block",
                guardrail="budget_positive",
                agent=agent_name,
                tool=tool_name,
            )
            return ToolResponse(
                status="error",
                data={"blocked_by_guardrail": True, "guardrail": "budget_positive"},
                message="BLOCKED BY BUDGET GUARDRAIL: budget_usd must be a positive number.",
            ).model_dump()

    # Hard allergen enforcement (in code, independent of prompt compliance).
    active_allergies = _resolve_active_allergies(tool_context)
    if active_allergies:
        if tool_name in {"search_recipes", "validate_meal_plan"}:
            provided = args.get("exclude_allergens") or []
            merged = normalize_allergens(list(provided) + active_allergies)
            args["exclude_allergens"] = merged

        if tool_name in _ALLERGEN_ENFORCED_PLAN_TOOLS:
            recipe_ids = args.get("recipe_ids") or []
            if isinstance(recipe_ids, list) and recipe_ids:
                violations = find_allergen_violations(
                    [str(r) for r in recipe_ids], active_allergies
                )
                if violations:
                    tool_context.state["temp:guardrail_blocked"] = True
                    tracer = get_tracer("shelfie.guardrails")
                    with tracer.start_as_current_span("shelfie.guardrail.allergen_block") as span:
                        span.set_attribute("shelfie.tool", tool_name)
                        span.set_attribute("shelfie.allergies", ",".join(active_allergies))
                        span.set_attribute("shelfie.violation_count", len(violations))

                    _emit_structured_log(
                        "guardrail_block",
                        guardrail="allergen_exclusion",
                        agent=agent_name,
                        tool=tool_name,
                        violation_count=len(violations),
                    )
                    details = "; ".join(
                        f"{v['recipe_name']} ({v['recipe_id']}) "
                        f"contains {', '.join(v['matched_allergens'])}"
                        for v in violations
                    )
                    return ToolResponse(
                        status="error",
                        data={
                            "blocked_by_guardrail": True,
                            "guardrail": "allergen_exclusion",
                            "violations": violations,
                        },
                        message=(
                            f"BLOCKED BY ALLERGEN GUARDRAIL: Unsafe recipe(s): {details}. "
                            "Replace them with allergen-free alternatives."
                        ),
                    ).model_dump()

    return None


def after_tool_callback(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict[str, Any],
) -> dict[str, Any] | None:
    """Log tool latency/status and persist compact structured outputs into session state."""
    tool_name = getattr(tool, "name", str(tool))
    agent_name = getattr(tool_context, "agent_name", "unknown_agent")
    start_ts = tool_context.state.get(f"temp:tool_start:{tool_name}")
    latency_ms = round((time.perf_counter() - float(start_ts)) * 1000.0, 2) if start_ts else None

    status = tool_response.get("status", "unknown") if isinstance(tool_response, dict) else "ok"
    log_fields: dict[str, Any] = {
        "agent": agent_name,
        "tool": tool_name,
        "status": status,
        "latency_ms": latency_ms,
    }
    if status == "error" and isinstance(tool_response, dict):
        log_fields["error_message"] = tool_response.get("message", "")
        prev_errors = int(tool_context.state.get("temp:tool_error_count") or 0)
        tool_context.state["temp:tool_error_count"] = prev_errors + 1
    _emit_structured_log("tool_end", **log_fields)

    # Mirror compact key artifacts into session state for downstream stages.
    if isinstance(tool_response, dict) and status == "ok":
        data = tool_response.get("data")
        if tool_name == "build_shopping_list" and isinstance(data, dict):
            tool_context.state["final_shopping_list"] = data
        elif tool_name == "validate_meal_plan" and isinstance(data, dict):
            tool_context.state["last_critique"] = data

    return None


def before_model_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """Apply strategic multi-model routing and dynamic complexity escalation before LLM calls."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    state_obj = getattr(callback_context, "state", None)
    state_snapshot: dict[str, Any] = {}
    if state_obj is not None:
        if hasattr(state_obj, "to_dict"):
            state_snapshot = dict(state_obj.to_dict())
        elif isinstance(state_obj, dict):
            state_snapshot = dict(state_obj)
    decision = select_runtime_model(agent_name, state=state_snapshot)

    if decision.escalated or not getattr(llm_request, "model", None):
        llm_request.model = decision.model_name

    callback_context.state["last_model_route"] = {
        "agent": agent_name,
        "tier": decision.tier.value,
        "model": decision.model_name,
        "reason": decision.reason,
        "escalated": decision.escalated,
    }

    tracer = get_tracer("shelfie.routing")
    with tracer.start_as_current_span("shelfie.routing.model_selected") as span:
        span.set_attribute("shelfie.agent", agent_name)
        span.set_attribute("shelfie.model", decision.model_name)
        span.set_attribute("shelfie.model_tier", decision.tier.value)
        span.set_attribute("shelfie.escalated", decision.escalated)
        span.set_attribute("shelfie.route_reason", decision.reason)

    _emit_structured_log(
        "model_routed",
        agent=agent_name,
        tier=decision.tier.value,
        model=decision.model_name,
        reason=decision.reason,
        escalated=decision.escalated,
    )
    return None


def after_model_callback(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> LlmResponse | None:
    """Log structured token counts and model metadata on every LLM response."""
    agent_name = getattr(callback_context, "agent_name", "unknown_agent")
    usage = getattr(llm_response, "usage_metadata", None)
    prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None
    total_tokens = getattr(usage, "total_token_count", None) if usage else None
    model_name = getattr(llm_response, "model_version", None)
    finish_reason = getattr(llm_response, "finish_reason", None)

    if total_tokens is not None:
        running = callback_context.state.get("session_token_usage")
        totals = (
            dict(running)
            if isinstance(running, dict)
            else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        )
        totals["prompt_tokens"] += int(prompt_tokens or 0)
        totals["completion_tokens"] += int(completion_tokens or 0)
        totals["total_tokens"] += int(total_tokens or 0)
        callback_context.state["session_token_usage"] = totals

    _emit_structured_log(
        "model_response",
        agent=agent_name,
        model=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        finish_reason=str(finish_reason) if finish_reason is not None else None,
    )
    return None
