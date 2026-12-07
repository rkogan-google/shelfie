# Shelfie — Pantry-to-Plate Meal Planner

Shelfie is a multi-agent **Concierge Agent** built with the [Google Agent Development Kit (ADK)](https://google.github.io/adk-docs/) that turns what is already sitting in your kitchen into a tailored weekly meal plan and a pantry-diffed, budgeted grocery list.

## Problem & Solution

**Problem:** Planning weekly meals around ingredients already in your pantry, household allergies/dietary constraints, nutrition goals, and a strict grocery budget is tedious—and routinely leads to forgotten produce going bad and overspending at the store.

**Solution:** Shelfie orchestrates specialized ADK agents over a deterministic SQLite pantry store and synthetic recipe catalog:
- Audits expiring pantry items and scouts allergen-safe candidate recipes **in parallel**.
- Iteratively refines the weekly meal plan inside a **critic loop** using exact Python tool math (never LLM mental math) until allergen safety, budget limits, expiring-item utilization, and protein targets all pass.
- Generates an aisle-grouped **pantry-diffed shopping list** showing exact grocery spend and food-waste savings.
- Persists household allergies, budget, and preferences across sessions alongside ADK `MemoryService` recall and full OpenTelemetry tracing.

## Architecture

```mermaid
flowchart TD
    User["User Request"] --> Coord["shelfie_coordinator (LlmAgent)"]

    Coord -->|"Quick Pantry CRUD"| PantryTools["Pantry Tools (SQLite / Optional MCPToolset)"]
    Coord -->|"Preferences & Recall"| MemoryLayer["Preferences Store + ADK load_memory"]
    Coord -->|"Plan Weekly Meals"| Pipeline["meal_planning_pipeline (SequentialAgent)"]

    subgraph Pipeline["meal_planning_pipeline (SequentialAgent)"]
        direction TB
        subgraph Gather["1. gather_stage (ParallelAgent)"]
            Auditor["pantry_auditor_agent -> state['pantry_audit']"]
            Scout["recipe_scout_agent -> state['candidate_recipes']"]
        end

        subgraph Refine["2. refine_stage (LoopAgent, max_iterations=3)"]
            Planner["meal_planner_agent -> state['draft_meal_plan']"]
            Critic["budget_nutrition_critic_agent -> state['critic_feedback']"]
            Planner --> Critic
            Critic -->|"Issues found -> refine"| Planner
        end

        Formatter["3. shopping_list_agent -> state['final_shopping_list_summary']"]
        Gather --> Refine
        Critic -->|"validate_meal_plan approved -> exit_loop (escalate=True)"| Formatter
    end

    PantryTools --> SQLite[("SQLite Pantry & Preferences DB")]
    MemoryLayer --> SQLite
    MemoryLayer --> MemSvc["ADK MemoryService (InMemory / Vertex AI Memory Bank)"]
    Coord -.->|"Callbacks + Guardrails"| Obs["Structured JSON Logs + OpenTelemetry (JSONL / OTLP)"]
```

## Assessment Criteria Map

| Criterion | How Shelfie Implements It | Key Files |
| :--- | :--- | :--- |
| **Tool & Interface Design** | Strict Pydantic v2 schemas, consistent `{"status", "data", "message"}` envelopes, input validation, deterministic SQLite pantry CRUD, exact grocery/nutrition math tools, and a toggleable local stdio MCP server (`McpToolset`). | [shelfie/schemas.py](shelfie/schemas.py), [shelfie/tools/pantry_tools.py](shelfie/tools/pantry_tools.py), [shelfie/tools/recipe_tools.py](shelfie/tools/recipe_tools.py), [shelfie/tools/shopping_tools.py](shelfie/tools/shopping_tools.py), [shelfie/tools/mcp_pantry_server.py](shelfie/tools/mcp_pantry_server.py) |
| **Context & Memory** | Compact `output_key` handoffs (`pantry_audit`, `candidate_recipes`, `draft_meal_plan`, `critic_feedback`, `final_shopping_list`), SQLite-backed `save_user_preferences`/`get_user_preferences`, ADK `load_memory`, automatic `add_session_to_memory` in `after_agent_callback`, and `InMemoryMemoryService` → `VertexAiMemoryBankService` swap via config. | [shelfie/memory/preferences.py](shelfie/memory/preferences.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py), [shelfie/config.py](shelfie/config.py) |
| **Orchestration & Logic** | Root coordinator routing between direct pantry CRUD and `SequentialAgent(ParallelAgent -> LoopAgent -> ShoppingListAgent)`. Code-enforced allergen guardrails in `before_tool_callback` + `search_recipes` + `validate_meal_plan`, plus a code-enforced `exit_loop` invariant that blocks premature escalation. | [shelfie/agent.py](shelfie/agent.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py) |
| **Observability & Tracing** | OpenTelemetry SDK spans exported to local `traces.jsonl` (or OTLP/Cloud Trace when `OTEL_EXPORTER_OTLP_ENDPOINT` is set), structured JSON agent/tool/model callbacks logging latency and token counts with secret redaction, plus an ADK `.evalset.json` suite. | [shelfie/observability/tracing.py](shelfie/observability/tracing.py), [shelfie/observability/callbacks.py](shelfie/observability/callbacks.py), [evals/shelfie.evalset.json](evals/shelfie.evalset.json), [evals/run_evals.py](evals/run_evals.py) |
| **Infrastructure & CI/CD** | Clean `pyproject.toml`, zero-API-key `pytest` suite with coverage, Ruff lint/format + Mypy typecheck, non-root Cloud Run–ready `Dockerfile`, and automated GitHub Actions CI. | [pyproject.toml](pyproject.toml), [Dockerfile](Dockerfile), [.github/workflows/ci.yml](.github/workflows/ci.yml), [tests/](tests/) |

## Quickstart

### 1. Clone & Set Up Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your-google-ai-studio-key>
```

Shelfie defaults to `gemini-3.8-flash` (configurable via `SHELFIE_MODEL` in `.env`).

### 2. Run Locally with ADK Web UI

From the repository root:

```bash
adk web .
```

Open the local URL printed by ADK, choose **shelfie**, and try prompts such as:
- *"What is expiring in my pantry over the next 3 days?"*
- *"I just bought 2 avocados expiring on 2026-12-20."*
- *"I have a peanut and tree nut allergy. Plan 4 dinners for 2 people under $35 using my expiring pantry items, and build my shopping list."*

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

Every turn emits structured JSON logs (`agent_start`, `tool_start`, `tool_end`, `guardrail_block`, `model_response`, `agent_end`, `memory_ingested`) with wall-clock latency and token usage, and writes OpenTelemetry spans to `traces.jsonl`:

```json
{"attributes": {"shelfie.tool": "build_shopping_list"}, "duration_ms": 2.41, "name": "shelfie.guardrail.allergen_block", "status": "UNSET", "trace_id": "..."}
```

To export spans to any OTLP collector or Cloud Trace, set `OTEL_EXPORTER_OTLP_ENDPOINT` in your environment.

## Sample Interaction Transcript

```text
User: I have a peanut and tree nut allergy. Plan 3 dinners for 2 people under $30
      prioritizing expiring pantry items, and give me the shopping list.

[shelfie_coordinator] -> save_user_preferences(allergies=["peanuts", "tree_nuts"], household_size=2, weekly_budget_usd=30)
[shelfie_coordinator] -> transfer_to_agent("meal_planning_pipeline")
  ├── [gather_stage | ParallelAgent]
  │     ├── [pantry_auditor_agent] -> Expiring <=3d: spinach (1d), chicken thighs (2d),
  │     │                              greek yogurt (2d), cherry tomatoes (3d), firm tofu (3d)
  │     └── [recipe_scout_agent]   -> search_recipes(exclude_allergens=["peanuts", "tree_nuts"])
  │                                    (Excluded 3 nut recipes in code)
  ├── [refine_stage | LoopAgent]
  │     ├── [meal_planner_agent]   -> Drafts rec_001, rec_004, rec_008
  │     │                              estimate_plan_cost -> gross $29.95, pantry savings $27.15, net $2.80
  │     └── [budget_nutrition_critic_agent] -> validate_meal_plan -> approved=True -> exit_loop()
  └── [shopping_list_agent]        -> build_shopping_list -> 2 items to buy ($2.80 net vs $30.00 budget)

Shelfie:
- Night 1: Lemon Garlic Chicken & Spinach Skillet (rec_001) — uses expiring spinach, chicken thighs, cherry tomatoes
- Night 2: Crispy Tofu & Bell Pepper Stir-Fry (rec_004) — uses expiring firm tofu & bell peppers
- Night 3: Tomato Garlic Whole Wheat Pasta (rec_008) — uses remaining cherry tomatoes & spinach
- Shopping List ($2.80 net; $27.15 saved from pantry):
  - Produce: fresh ginger (30 g, $0.90), fresh basil (20 g, $1.90)
```

## Container & Deployment

### Local Docker

```bash
docker build -t shelfie:local .
docker run --rm -p 8080:8080 -e GOOGLE_API_KEY="$GOOGLE_API_KEY" shelfie:local
```

### Google Cloud Run

```bash
gcloud run deploy shelfie \
  --source . \
  --region us-central1 \
  --set-env-vars "SHELFIE_MODEL=gemini-3.8-flash" \
  --set-secrets "GOOGLE_API_KEY=shelfie-google-api-key:latest"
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
├── data/
│   ├── seed_pantry.json
│   └── recipes.json
├── shelfie/
│   ├── __init__.py
│   ├── agent.py
│   ├── config.py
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
