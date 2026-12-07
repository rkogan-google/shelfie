"""Workflow graph, callback, tracing, and evalset validation tests (zero API keys)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.evaluation.eval_set import EvalSet
from google.adk.tools import FunctionTool
from google.adk.tools.mcp_tool import McpToolset

from shelfie.agent import build_root_agent
from shelfie.config import PROJECT_ROOT, load_config
from shelfie.memory.preferences import save_user_preferences
from shelfie.observability.callbacks import (
    after_agent_callback,
    after_model_callback,
    after_tool_callback,
    before_agent_callback,
    before_model_callback,
)
from shelfie.observability.tracing import JsonlSpanExporter, configure_tracing, get_tracer
from shelfie.routing import ModelTier, select_model_for_agent, select_runtime_model
from tests.conftest import FakeContext, FakeTool


@dataclass
class _FakeLlmRequest:
    model: str | None = None


@dataclass
class _FakeUsage:
    prompt_token_count: int
    candidates_token_count: int
    total_token_count: int


@dataclass
class _FakeLlmResponse:
    model_version: str
    usage_metadata: _FakeUsage
    finish_reason: str = "STOP"


class TestWorkflowWiring:
    """Verify multi-agent ADK orchestration topology and model/tool wiring."""

    def test_root_agent_topology_and_default_model(self) -> None:
        cfg = load_config()
        root = build_root_agent(cfg)

        assert isinstance(root, LlmAgent)
        assert root.name == "shelfie_coordinator"
        assert root.model == "gemini-3.8-flash"
        assert len(root.sub_agents) == 1

        # Verify declarative ADK HITL confirmation hook on destructive pantry cleanup tool.
        confirm_tools = [
            t
            for t in root.tools
            if isinstance(t, FunctionTool) and t.name == "clear_expired_pantry_items"
        ]
        assert len(confirm_tools) == 1
        assert confirm_tools[0]._require_confirmation is True

        pipeline = root.sub_agents[0]
        assert isinstance(pipeline, SequentialAgent)
        assert pipeline.name == "meal_planning_pipeline"
        assert [a.name for a in pipeline.sub_agents] == [
            "gather_stage",
            "refine_stage",
            "shopping_list_agent",
        ]

        gather = pipeline.sub_agents[0]
        assert isinstance(gather, ParallelAgent)
        assert [a.name for a in gather.sub_agents] == [
            "pantry_auditor_agent",
            "recipe_scout_agent",
        ]
        assert gather.sub_agents[0].model == "gemini-3.8-flash"  # type: ignore[attr-defined]
        assert gather.sub_agents[1].model == "gemini-3.8-flash"  # type: ignore[attr-defined]
        assert gather.sub_agents[0].output_key == "pantry_audit"  # type: ignore[attr-defined]
        assert gather.sub_agents[1].output_key == "candidate_recipes"  # type: ignore[attr-defined]

        refine = pipeline.sub_agents[1]
        assert isinstance(refine, LoopAgent)
        assert refine.max_iterations == cfg.max_refinement_iterations
        assert [a.name for a in refine.sub_agents] == [
            "meal_planner_agent",
            "budget_nutrition_critic_agent",
        ]
        # Complex planning & adversarial critique route to the reasoning tier model.
        assert refine.sub_agents[0].model == "gemini-3.8-pro"  # type: ignore[attr-defined]
        assert refine.sub_agents[1].model == "gemini-3.8-pro"  # type: ignore[attr-defined]
        assert refine.sub_agents[0].output_key == "draft_meal_plan"  # type: ignore[attr-defined]
        assert refine.sub_agents[1].output_key == "critic_feedback"  # type: ignore[attr-defined]

        formatter = pipeline.sub_agents[2]
        assert isinstance(formatter, LlmAgent)
        assert formatter.model == "gemini-3.8-flash"
        assert formatter.output_key == "final_shopping_list_summary"

    def test_mcp_toggle_wires_mcp_toolset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SHELFIE_USE_MCP", "true")
        root = build_root_agent(load_config())
        assert any(isinstance(t, McpToolset) for t in root.tools)

        pipeline = root.sub_agents[0]
        gather = pipeline.sub_agents[0]
        auditor = gather.sub_agents[0]
        assert any(isinstance(t, McpToolset) for t in auditor.tools)  # type: ignore[attr-defined]

    def test_all_python_tools_generate_valid_adk_declarations(self) -> None:
        root = build_root_agent(load_config())

        def walk_agents(agent: Any) -> list[Any]:
            collected = [agent]
            for sub in getattr(agent, "sub_agents", []) or []:
                collected.extend(walk_agents(sub))
            return collected

        checked_tools = 0
        for agent in walk_agents(root):
            for tool in getattr(agent, "tools", []) or []:
                if callable(tool):
                    wrapped = FunctionTool(tool)
                    decl = wrapped._get_declaration()
                    assert decl is not None
                    assert decl.name
                    checked_tools += 1

        assert checked_tools >= 10


class TestCallbacksAndObservability:
    """Verify structured callbacks, session state hydration, memory ingestion, and JSONL traces."""

    @pytest.mark.asyncio
    async def test_agent_callbacks_hydrate_state_and_ingest_memory(
        self, fake_context: FakeContext
    ) -> None:
        save_user_preferences(
            allergies=["peanuts"],
            weekly_budget_usd=55.0,
            tool_context=FakeContext(user_id=fake_context.user_id),  # type: ignore[arg-type]
        )

        res_before = before_agent_callback(fake_context)  # type: ignore[arg-type]
        assert res_before is None
        assert fake_context.state["active_allergies"] == ["peanuts"]
        assert fake_context.state["weekly_budget_usd"] == 55.0

        res_after = await after_agent_callback(fake_context)  # type: ignore[arg-type]
        assert res_after is None
        assert fake_context.memory_saved is True

    @pytest.mark.asyncio
    async def test_after_agent_callback_handles_missing_memory_service(self) -> None:
        ctx = FakeContext(raise_no_memory_service=True)
        before_agent_callback(ctx)  # type: ignore[arg-type]
        res = await after_agent_callback(ctx)  # type: ignore[arg-type]
        assert res is None
        assert ctx.memory_saved is False

    def test_after_tool_and_model_callbacks_track_state_and_tokens(
        self, fake_context: FakeContext
    ) -> None:
        after_tool_callback(
            FakeTool("validate_meal_plan"),  # type: ignore[arg-type]
            {"recipe_ids": ["rec_001"], "budget_usd": 40.0},
            fake_context,  # type: ignore[arg-type]
            {"status": "ok", "data": {"approved": True, "issues": []}},
        )
        assert fake_context.state["last_critique"]["approved"] is True

        fake_resp = _FakeLlmResponse(
            model_version="gemini-3.8-flash",
            usage_metadata=_FakeUsage(
                prompt_token_count=120, candidates_token_count=45, total_token_count=165
            ),
        )
        after_model_callback(fake_context, fake_resp)  # type: ignore[arg-type]
        after_model_callback(fake_context, fake_resp)  # type: ignore[arg-type]
        assert fake_context.state["session_token_usage"] == {
            "prompt_tokens": 240,
            "completion_tokens": 90,
            "total_tokens": 330,
        }

    def test_jsonl_span_exporter_writes_and_redacts_secrets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trace_file = tmp_path / "custom_traces.jsonl"
        monkeypatch.setenv("SHELFIE_TRACE_EXPORTER", "jsonl")
        monkeypatch.setenv("SHELFIE_TRACE_FILE", str(trace_file))

        provider = configure_tracing(load_config(), force=True)
        tracer = provider.get_tracer("shelfie.test")
        with tracer.start_as_current_span("shelfie.test_span") as span:
            span.set_attribute("shelfie.tool", "build_shopping_list")
            span.set_attribute("google_api_key", "super-secret-value")

        assert trace_file.exists()
        records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        assert len(records) >= 1
        span_rec = records[-1]
        assert span_rec["name"] == "shelfie.test_span"
        assert span_rec["attributes"]["shelfie.tool"] == "build_shopping_list"
        assert span_rec["attributes"]["google_api_key"] == "[REDACTED]"

        # Ensure helper also returns a tracer cleanly.
        assert get_tracer("shelfie.test") is not None
        assert isinstance(JsonlSpanExporter(trace_file), JsonlSpanExporter)


class TestEvalSetValidity:
    """Validate that evals/shelfie.evalset.json conforms strictly to ADK EvalSet schema."""

    def test_evalset_json_parses_with_adk_schema(self) -> None:
        evalset_path = PROJECT_ROOT / "evals" / "shelfie.evalset.json"
        raw = json.loads(evalset_path.read_text(encoding="utf-8"))
        eval_set = EvalSet.model_validate(raw)
        assert eval_set.eval_set_id == "shelfie_core_evalset"
        assert len(eval_set.eval_cases) >= 4


class TestStrategicModelRouting:
    """Verify tiered static and dynamic model routing behavior."""

    def test_static_tier_policy_routes_fast_vs_reasoning_agents(self) -> None:
        cfg = load_config()
        coord = select_model_for_agent("shelfie_coordinator", cfg)
        planner = select_model_for_agent("meal_planner_agent", cfg)
        critic = select_model_for_agent("budget_nutrition_critic_agent", cfg)

        assert coord.tier == ModelTier.FAST
        assert coord.model_name == "gemini-3.8-flash"
        assert planner.tier == ModelTier.REASONING
        assert planner.model_name == "gemini-3.8-pro"
        assert critic.tier == ModelTier.REASONING
        assert critic.model_name == "gemini-3.8-pro"

    def test_before_model_callback_dynamically_escalates_on_complexity(
        self, fake_context: FakeContext
    ) -> None:
        req_normal = _FakeLlmRequest(model="gemini-3.8-flash")
        before_model_callback(fake_context, req_normal)  # type: ignore[arg-type]
        assert req_normal.model == "gemini-3.8-flash"
        assert fake_context.state["last_model_route"]["escalated"] is False

        # Trigger dynamic escalation after a guardrail block.
        fake_context.state["temp:guardrail_blocked"] = True
        req_escalated = _FakeLlmRequest(model="gemini-3.8-flash")
        before_model_callback(fake_context, req_escalated)  # type: ignore[arg-type]
        assert req_escalated.model == "gemini-3.8-pro"
        assert fake_context.state["last_model_route"]["escalated"] is True
        assert fake_context.state["last_model_route"]["reason"] == "escalated_after_guardrail_block"

        # Multi-allergen scouting (>= 3 allergies) also escalates to reasoning tier.
        multi_allergy_route = select_runtime_model(
            "recipe_scout_agent",
            state={"active_allergies": ["peanuts", "dairy", "gluten"]},
        )
        assert multi_allergy_route.tier == ModelTier.REASONING
        assert multi_allergy_route.escalated is True


class TestTerraformIaC:
    """Verify Terraform IaC modules exist and follow basic hygiene rules."""

    def test_terraform_files_exist_and_define_core_resources(self) -> None:
        tf_dir = PROJECT_ROOT / "infra" / "terraform"
        expected = [
            "versions.tf",
            "variables.tf",
            "main.tf",
            "outputs.tf",
            "terraform.tfvars.example",
            "README.md",
        ]
        for filename in expected:
            assert (tf_dir / filename).exists(), f"Missing {filename}"

        main_tf = (tf_dir / "main.tf").read_text(encoding="utf-8")
        assert 'resource "google_cloud_run_v2_service" "shelfie"' in main_tf
        assert 'resource "google_secret_manager_secret" "google_api_key"' in main_tf
        assert 'resource "google_artifact_registry_repository" "shelfie"' in main_tf
        assert 'resource "google_service_account" "shelfie_runtime"' in main_tf
