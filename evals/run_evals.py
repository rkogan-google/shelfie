"""Run Shelfie ADK trajectory and response evaluations.

Usage:
    # Validate evalset JSON schema offline (zero API keys, safe for CI):
    python evals/run_evals.py --validate-only

    # Execute live trajectory + response evals (requires GOOGLE_API_KEY in .env or env):
    python evals/run_evals.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.eval_set import EvalSet

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVALSET = REPO_ROOT / "evals" / "shelfie.evalset.json"


def validate_evalset(evalset_path: Path) -> EvalSet:
    """Parse and validate the ADK EvalSet file against the official Pydantic schema."""
    raw = json.loads(evalset_path.read_text(encoding="utf-8"))
    eval_set = EvalSet.model_validate(raw)
    print(
        f"[OK] Validated evalset '{eval_set.eval_set_id}' with "
        f"{len(eval_set.eval_cases)} case(s) at {evalset_path}."
    )
    return eval_set


async def run_live_evals(evalset_path: Path, num_runs: int) -> None:
    """Run ADK AgentEvaluator against the Shelfie agent module using a live Gemini API key."""
    await AgentEvaluator.evaluate(
        agent_module="shelfie",
        eval_dataset_file_path_or_dir=str(evalset_path),
        num_runs=num_runs,
        print_detailed_results=True,
    )


def main() -> int:
    load_dotenv(REPO_ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="Validate or execute Shelfie ADK evaluations.")
    parser.add_argument(
        "--evalset",
        type=Path,
        default=DEFAULT_EVALSET,
        help="Path to the ADK .evalset.json file.",
    )
    parser.add_argument(
        "--num-runs",
        type=int,
        default=1,
        help="Number of runs per eval case when executing live evals.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate evalset JSON schema without calling an LLM.",
    )
    args = parser.parse_args()

    validate_evalset(args.evalset)
    if args.validate_only:
        return 0

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your-key-here":
        print(
            "[ERROR] GOOGLE_API_KEY is not set (or still placeholder). "
            "Add your key to .env or run with --validate-only.",
            file=sys.stderr,
        )
        return 1

    asyncio.run(run_live_evals(args.evalset, num_runs=args.num_runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
