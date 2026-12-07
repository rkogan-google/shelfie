# Shelfie — Pantry-to-Plate Meal Planner

Shelfie is a multi-agent **Concierge Agent** built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) that turns what is already sitting in your kitchen into a tailored weekly meal plan and a pantry-diffed, budgeted grocery list.

## Problem & Solution

**Problem:** Planning weekly meals around ingredients already in your pantry, household allergies/dietary constraints, nutrition goals, and a strict grocery budget is tedious—and routinely leads to forgotten produce going bad and overspending at the store.

**Solution:** Shelfie orchestrates specialized ADK agents with **strategic multi-model routing** and **human-in-the-loop (HITL) confirmation hooks** over a deterministic SQLite pantry store and synthetic recipe catalog:
- Audits expiring pantry items and scouts allergen-safe candidate recipes **in parallel** on the low-latency `FAST` model tier (`gemini-3.8-flash`).
- Iteratively refines the weekly meal plan inside a **critic loop** on the `REASONING` model tier (`gemini-3.8-pro`) using exact Python tool math (never LLM mental math) until allergen safety, budget limits, expiring-item utilization, and protein targets all pass.
- Dynamically escalates `FAST`-tier agents to the `REASONING` tier inside `before_model_callback` whenever guardrail blocks, repeated tool errors, or strict multi-allergen constraints occur.
- Enforces explicit **Human-in-the-Loop (HITL)** sign-off via ADK's `request_confirmation` / `FunctionTool(..., require_confirmation=True)` before committing pantry deductions, approving high-value spend, or bulk-deleting expired items.
- Provisions production GCP infrastructure declaratively via **Terraform** (`infra/terraform/`) alongside GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    User["User Request"] --> Coord["shelfie_coordinator (LlmAgent | FAST: gemini-3.8-flash)"]

    Coord -->|"Quick Pantry CRUD"| PantryTools["Pantry Tools (SQLite / Optional MCPToolset)"]
    Coord -->|"Bulk Delete Expired (HITL)"| ClearExpired["clear_expired_pantry_items (require_confirmation=True)"]
    Coord -->|"Preferences & Recall"| MemoryLayer["Preferences Store + ADK load_memory"]
    Coord -->|"Plan Weekly Meals"| Pipeline["meal_planning_pipeline (SequentialAgent)"]

    subgraph Pipeline["meal_planning_pipeline (SequentialAgent)"]
        direction TB
        subgraph Gather["1. gather_stage (ParallelAgent)"]
            Auditor["pantry_auditor_agent (FAST) -> state['pantry_audit']"]
            Scout["recipe_scout_agent (FAST, auto-escalates >=3 allergies) -> state['candidate_recipes']"]
        end

        subgraph Refine["2. refine_stage (LoopAgent, max_iterations=3)"]
            Planner["meal_planner_agent (REASONING: gemini-3.8-pro) -> state['draft_meal_plan']"]
            Critic["budget_nutrition_critic_agent (REASONING: gemini-3.8-pro) -> state['critic_feedback']"]
            Planner --> Critic
            Critic -->|"Issues found -> refine"| Planner
        end

        Formatter["3. shopping_list_agent (FAST) -> build_shopping_list + HITL commit hook"]
        Gather --> Refine
        Critic -->|"validate_meal_plan approved -> exit_loop (escalate=True)"| Formatter
    end

    Formatter -->|"Human Approval (request_confirmation)"| Commit["commit_meal_plan_and_shopping_list -> Deduct Pantry"]
    PantryTools --> SQLite[("SQLite Pantry & Preferences DB")]
    ClearExpired --> SQLite
    Commit --> SQLite
    MemoryLayer --> SQLite
    MemoryLayer --> MemSvc["ADK MemoryService (InMemory / Vertex AI Memory Bank)"]
    Coord -.->|"Model Router + Guardrails + Callbacks"| Obs["Structured JSON Logs + OpenTelemetry (JSONL / OTLP)"]
```

## Strategic Model Routing Policy

Implemented in [shelfie/routing.py](shelfie/routing.py) and enforced dynamically in [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py) (`before_model_callback`):

| Agent / Condition | Tier | Default Model | Rationale |
| :--- | :--- | :--- | :--- |
| `shelfie_coordinator` | `FAST` | `gemini-3.8-flash` | Low-latency intent routing and single-step pantry CRUD |
| `pantry_auditor_agent` | `FAST` | `gemini-3.8-flash` | Straightforward SQLite expiry & inventory lookup |
| `recipe_scout_agent` | `FAST` (auto-escalates) | `gemini-3.8-flash` | Structured catalog filtering; auto-escalates to `REASONING` if >= 3 allergies are active |
| `meal_planner_agent` | `REASONING` | `gemini-3.8-pro` | Multi-constraint optimization across budget, expiry dates, variety, and macros |
| `budget_nutrition_critic_agent` | `REASONING` | `gemini-3.8-pro` | Adversarial verification and targeted recipe-swap feedback |
| `shopping_list_agent` | `FAST` | `gemini-3.8-flash` | Deterministic shopping list summary and HITL commit prompting |
| Any agent after guardrail block or >= 2 tool errors | `REASONING` (escalated) | `gemini-3.8-pro` | Dynamic runtime escalation via `before_model_callback` for reliable recovery |

## Human-in-the-Loop (HITL) Confirmation Hooks

Shelfie uses ADK's native confirmation protocol so high-impact state mutations never execute silently:
1. **Meal Plan Commit & Pantry Deduction (`commit_meal_plan_and_shopping_list`)**: Calls `tool_context.request_confirmation(hint=..., payload=...)` with exact net spend, budget comparison, and pantry deductions before mutating SQLite or approving spend above `SHELFIE_APPROVAL_THRESHOLD_USD` (default `$30`). Inspects `tool_context.tool_confirmation.confirmed` to commit or abort cleanly.
2. **Bulk Expired Item Deletion (`clear_expired_pantry_items`)**: Wrapped in `FunctionTool(clear_expired_pantry_items, require_confirmation=True)` on `shelfie_coordinator` so irreversible bulk deletion always requires explicit human sign-off.

## Assessment Criteria Map

| Criterion | How Shelfie Implements It | Key Files |
| :--- | :--- | :--- |
| **Tool & Interface Design** | Strict Pydantic v2 schemas, consistent `{"status", "data", "message"}` envelopes, input validation, deterministic SQLite pantry CRUD, exact grocery/nutrition math tools, and a toggleable local stdio MCP server (`McpToolset`). | [shelfie/schemas.py](shelfie/schemas.py), [shelfie/tools/pantry_tools.py](shelfie/tools/pantry_tools.py), [shelfie/tools/recipe_tools.py](shelfie/tools/recipe_tools.py), [shelfie/tools/shopping_tools.py](shelfie/tools/shopping_tools.py), [shelfie/tools/mcp_pantry_server.py](shelfie/tools/mcp_pantry_server.py) |
| **Context & Memory** | Compact `output_key` handoffs (`pantry_audit`, `candidate_recipes`, `draft_meal_plan`, `critic_feedback`, `final_shopping_list`), SQLite-backed `save_user_preferences`/`get_user_preferences`, ADK `load_memory`, automatic `add_session_to_memory` in `after_agent_callback`, and `InMemoryMemoryService` → `VertexAiMemoryBankService` swap via config. | [shelfie/memory/preferences.py](shelfie/memory/preferences.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py), [shelfie/config.py](shelfie/config.py) |
| **Orchestration & Logic** | Root coordinator routing between direct pantry CRUD and `SequentialAgent(ParallelAgent -> LoopAgent -> ShoppingListAgent)`, **strategic multi-model routing** (`FAST` vs `REASONING` + dynamic escalation in `before_model_callback`), **explicit HITL confirmation hooks** (`request_confirmation` + `require_confirmation=True`), code-enforced allergen guardrails, and an un-bypassable `exit_loop` invariant. | [shelfie/agent.py](shelfie/agent.py), [shelfie/routing.py](shelfie/routing.py), [shelfie/tools/shopping_tools.py](shelfie/tools/shopping_tools.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py) |
| **Observability & Tracing** | OpenTelemetry SDK spans (including routing, guardrail, and HITL spans) exported to local `traces.jsonl` (or OTLP/Cloud Trace when `OTEL_EXPORTER_OTLP_ENDPOINT` is set), structured JSON agent/tool/model callbacks with secret/PII redaction, plus an ADK `.evalset.json` suite. | [shelfie/observability/tracing.py](shelfie/observability/tracing.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py), [evals/shelfie.evalset.json](evals/shelfie.evalset.json), [evals/run_evals.py](evals/run_evals.py) |
| **Infrastructure & CI/CD** | Clean `pyproject.toml`, zero-API-key `pytest` suite with coverage, Ruff + Mypy, non-root Cloud Run–ready `Dockerfile`, declarative **Terraform IaC** (`infra/terraform/`) for Cloud Run + Secret Manager + Artifact Registry + least-privilege IAM, and GitHub Actions CI (`lint-typecheck-test`, `terraform-validate`, `docker-smoke`). | [pyproject.toml](pyproject.toml), [Dockerfile](Dockerfile), [infra/terraform/main.tf](infra/terraform/main.tf), [.github/workflows/ci.yml](.github/workflows/ci.yml), [tests/](tests/) |

## Quickstart

### 1. Clone & Set Up Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your-google-ai-studio-key>
```

Shelfie routes routine turns to `SHELFIE_FAST_MODEL` (default `gemini-3.8-flash`) and planning/critique turns to `SHELFIE_REASONING_MODEL` (default `gemini-3.8-pro`).

### 2. Run Locally with ADK Web UI

From the repository root:

```bash
adk web .
```

Open the local URL printed by ADK, choose **shelfie**, and try prompts such as:
- *"What is expiring in my pantry over the next 3 days?"*
- *"I just bought 2 avocados expiring on 2026-12-20."*
- *"I have a peanut and tree nut allergy. Plan 4 dinners for 2 people under $35 using my expiring pantry items, and build my shopping list."*
- *"Commit that meal plan and deduct the ingredients from my pantry."* (triggers the ADK HITL confirmation prompt)

### 3. Optional: Enable Local MCP Pantry Server

To serve pantry CRUD tools over the Model Context Protocol (`stdio`) via ADK's `McpToolset`:

```bash
SHELFIE_USE_MCP=true adk web .
```

You can also run the MCP server standalone:

```bash
python -m shelfie.tools.mcp_pantry_server
```

## Testing, Linting & Evaluations

All unit tests run deterministically with **zero API keys** against an isolated temporary SQLite database:

```bash
ruff check .
ruff format --check .
mypy shelfie
pytest tests/ --cov=shelfie --cov-report=term-missing
python evals/run_evals.py --validate-only
```

To run live ADK trajectory + response evaluations (requires `GOOGLE_API_KEY` in `.env`):

```bash
python evals/run_evals.py
```

## Observability & Sample Trace Output

Every turn emits structured JSON logs (`agent_start`, `model_routed`, `tool_start`, `tool_end`, `guardrail_block`, `model_response`, `agent_end`, `memory_ingested`) with wall-clock latency and token usage, and writes OpenTelemetry spans to `traces.jsonl`:

```json
{"attributes": {"shelfie.agent": "meal_planner_agent", "shelfie.escalated": false, "shelfie.model": "gemini-3.8-pro", "shelfie.model_tier": "reasoning"}, "duration_ms": 0.14, "name": "shelfie.routing.model_selected", "status": "UNSET", "trace_id": "..."}
```

To export spans to any OTLP collector or Cloud Trace, set `OTEL_EXPORTER_OTLP_ENDPOINT` in your environment.

## Infrastructure as Code (Terraform) & Deployment

### Declarative Provisioning with Terraform

See [infra/terraform/README.md](infra/terraform/README.md) for full details. The Terraform configuration in [infra/terraform/](infra/terraform/) provisions required GCP APIs, a least-privilege runtime service account, an Artifact Registry Docker repository, a Secret Manager secret for `GOOGLE_API_KEY`, and the Cloud Run v2 service:

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Update terraform.tfvars with your GCP project ID and Artifact Registry image URI
terraform init
terraform fmt -check
terraform validate
terraform plan
terraform apply
```

### Local Docker

```bash
docker build -t shelfie:local .
docker run --rm -p 8080:8080 -e GOOGLE_API_KEY="$GOOGLE_API_KEY" shelfie:local
```

### Vertex AI Agent Engine (Managed Memory Bank)

To switch from local `InMemoryMemoryService` to Vertex AI Memory Bank without changing agent code, set:

```bash
SHELFIE_MEMORY_BACKEND=vertex_ai
GOOGLE_CLOUD_PROJECT=<your-gcp-project-id>
GOOGLE_CLOUD_LOCATION=us-central1
VERTEX_AGENT_ENGINE_ID=<your-agent-engine-id>
```

## Project Layout

```text
shelfie/
├── README.md
├── pyproject.toml
├── Dockerfile
├── .dockerignore
├── .env.example
├── .gitignore
├── .github/workflows/ci.yml
├── infra/
│   └── terraform/
│       ├── versions.tf
│       ├── variables.tf
│       ├── main.tf
│       ├── outputs.tf
│       ├── terraform.tfvars.example
│       └── README.md
├── data/
│   ├── seed_pantry.json
│   └── recipes.json
├── shelfie/
│   ├── __init__.py
│   ├── agent.py
│   ├── config.py
│   ├── routing.py
│   ├── schemas.py
│   ├── tools/
│   │   ├── pantry_tools.py
│   │   ├── recipe_tools.py
│   │   ├── shopping_tools.py
│   │   └── mcp_pantry_server.py
│   ├── memory/
│   │   └── preferences.py
│   └── observability/
│       ├── callbacks.py
│       └── tracing.py
├── tests/
│   ├── conftest.py
│   ├── test_tools.py
│   ├── test_guardrails.py
│   └── test_orchestration.py
└── evals/
    ├── shelfie.evalset.json
    ├── test_config.json
    └── run_evals.py
```

> **Note:** All pantry items, recipes, and user profiles in this repository are strictly synthetic sample data created for demonstration and testing purposes.
