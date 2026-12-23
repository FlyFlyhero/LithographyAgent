"""Live smoke test of the critic agent and the experience reviewer.

Calls the real LLM APIs (and the database for the reviewer). Run from the
project root after `uv sync`:

    uv run python scripts/smoke_test_agents.py [--critic] [--experience]
"""
from __future__ import annotations

import argparse
import json
import time
import traceback


def dump_model(obj) -> str:
    if hasattr(obj, "model_dump"):
        return json.dumps(obj.model_dump(), ensure_ascii=False, indent=2)
    return repr(obj)


def test_critic() -> bool:
    from ai4s_sds.search.critic import Critic_agent

    payload = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Please evaluate this lithography solvent recipe.\n"
                    "Recipe: cyclohexanone 50%, butyl acetate 30%, PGMEA 20%.\n"
                    "Known metrics: RED_target=0.70, RED_protect=1.20, "
                    "avg_bp=135 C, fast_fraction=0.30, anchor_fraction=0.70, "
                    "heavy_fraction=0.50.\n"
                    "Return the structured Reflection result."
                ),
            }
        ]
    }

    print("\n=== critic: Critic_agent.invoke ===")
    start = time.time()
    try:
        response = Critic_agent.invoke(payload)
        elapsed = time.time() - start
        print(f"OK elapsed={elapsed:.2f}s")
        print(f"response_type={type(response).__name__}")
        if isinstance(response, dict):
            print(f"keys={list(response.keys())}")
            structured = response.get("structured_response")
            print(f"structured_type={type(structured).__name__}")
            print(dump_model(structured))
            return structured is not None
        print(repr(response))
        return False
    except Exception as exc:
        elapsed = time.time() - start
        print(f"FAIL elapsed={elapsed:.2f}s")
        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc(limit=8)
        return False


def test_experience_recorder() -> bool:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from ai4s_sds.db import db
    from ai4s_sds.search.memory.experience import interface_reviewer

    conversation = [
        HumanMessage(
            content=(
                "Design a lithography solvent mixture that dissolves the target "
                "polymer while protecting the adamantane-rich phase."
            )
        ),
        AIMessage(
            content=(
                "I selected cyclohexanone, butyl acetate, and PGMEA, then verified "
                "the mixture using the physical audit tool."
            ),
            tool_calls=[
                {
                    "name": "verify_mixture_performance",
                    "args": {
                        "recipe": {
                            "cyclohexanone": 50,
                            "butyl acetate": 30,
                            "PGMEA": 20,
                        }
                    },
                    "id": "test_tool_call_1",
                }
            ],
        ),
        ToolMessage(
            content=(
                "{\"verdict\":\"PASS\",\"score\":9.0,"
                "\"metrics\":{\"RED_target\":0.70,\"RED_protect\":1.20,"
                "\"fast_fraction\":0.30,\"anchor_fraction\":0.70}}"
            ),
            tool_call_id="test_tool_call_1",
        ),
        AIMessage(
            content=(
                "The recipe passes the selectivity constraints. The reusable lesson "
                "is to combine one dissolving ketone with a slower ester anchor and "
                "verify RED_target and RED_protect together."
            )
        ),
    ]

    print("\n=== experience_recorder: interface_reviewer ===")
    start = time.time()
    try:
        experience = interface_reviewer(conversation=conversation, db_manager=db)
        elapsed = time.time() - start
        print(f"OK elapsed={elapsed:.2f}s")
        print(f"experience_type={type(experience).__name__}")
        print(dump_model(experience))
        non_empty = any(
            bool(getattr(experience, field, ""))
            for field in ("topic", "scenario", "action_taken", "outcome", "insight")
        )
        return non_empty
    except Exception as exc:
        elapsed = time.time() - start
        print(f"FAIL elapsed={elapsed:.2f}s")
        print(f"{type(exc).__name__}: {exc}")
        traceback.print_exc(limit=8)
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic", action="store_true", help="test Critic_agent.invoke")
    parser.add_argument(
        "--experience", action="store_true", help="test interface_reviewer"
    )
    args = parser.parse_args()

    run_critic = args.critic or not (args.critic or args.experience)
    run_experience = args.experience or not (args.critic or args.experience)

    ok = True
    if run_critic:
        ok = test_critic() and ok
    if run_experience:
        ok = test_experience_recorder() and ok

    print(f"\nOVERALL={'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
