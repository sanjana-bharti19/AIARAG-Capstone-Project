"""MP4 · Tool-Using Agent

An offline ReAct-style agent built with a deterministic mock LLM.
"""

from __future__ import annotations

import ast
import operator
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import DOCS, FACTS, MAX_ITER


CUSTOM_TASK = "How many vacation days do 3 employees receive in total?"


_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_ALLOWED_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def calculate(expression: str) -> str:
    """Safely evaluate arithmetic with numbers and +, -, *, / only."""

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            return _ALLOWED_BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
            return _ALLOWED_UNARY_OPS[type(node.op)](evaluate(node.operand))
        raise ValueError("Only numbers and +, -, *, / are allowed")

    result = evaluate(ast.parse(expression, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def search_docs(query: str) -> str:
    """Return the provided document whose keyword appears in the query."""
    lowered_query = query.lower()
    for keyword, document in DOCS.items():
        if keyword in lowered_query:
            return document
    return "no matching document."


def lookup(key: str) -> str:
    """Return a fact value as a string; missing keys raise KeyError."""
    return str(FACTS[key])


def convert_days_to_weeks(days: Any) -> str:
    """Convert a day count to weeks, rounded to one decimal place."""
    day_count = float(days)
    if day_count < 0:
        raise ValueError("days cannot be negative")
    return f"{day_count / 7:.1f} weeks"


TOOLS: dict[str, Callable[..., str]] = {
    "calculate": calculate,
    "search_docs": search_docs,
    "lookup": lookup,
    "convert_days_to_weeks": convert_days_to_weeks,
}


def mock_llm(messages: list[dict[str, str]]) -> tuple[str, Any, dict[str, Any] | None]:
    """Deterministically choose the next tool or final answer."""
    task = next(message["content"] for message in messages if message["role"] == "user").lower()
    seen = " ".join(message["content"] for message in messages if message["role"] == "tool").lower()

    if "error" in seen:
        return ("final", "I hit a problem running a tool and can't complete that safely.", None)

    if "percent" in task and "vacation" in task:
        if not seen:
            return ("tool", "lookup", {"key": "vacation_days"})
        if "5.4" not in seen:
            return ("tool", "calculate", {"expression": "20 / 365 * 100"})
        return ("final", "You have 20 vacation days - about 5.5% of the year.", None)

    if "headcount" in task:
        if "12" not in seen:
            return ("tool", "lookup", {"key": "hr_headcount"})
        if "8" not in seen:
            return ("tool", "lookup", {"key": "it_headcount"})
        if "20" not in seen:
            return ("tool", "calculate", {"expression": "12 + 8"})
        return ("final", "Total headcount across HR and IT is 20.", None)

    if "vpn" in task:
        if not seen:
            return ("tool", "search_docs", {"query": "vpn"})
        return ("final", "Install the VPN client from the portal and sign in with SSO.", None)

    if "weeks" in task and "vacation" in task:
        if not seen:
            return ("tool", "lookup", {"key": "vacation_days"})
        if "week" not in seen:
            return ("tool", "convert_days_to_weeks", {"days": "20"})
        return ("final", "20 vacation days is about 2.9 weeks.", None)

    if "divided by 0" in task or "/ 0" in task:
        if not seen:
            return ("tool", "calculate", {"expression": "10 / 0"})
        return ("final", "done", None)

    # Custom task: 3 employees × 20 vacation days.
    if "3 employees" in task and "vacation" in task:
        if "20" not in seen:
            return ("tool", "lookup", {"key": "vacation_days"})
        if "60" not in seen:
            return ("tool", "calculate", {"expression": "20 * 3"})
        return ("final", "Three employees receive 60 vacation days in total.", None)

    return ("final", "I'm not sure how to help with that.", None)


def run_agent(task: str, max_iter: int = MAX_ITER, verbose: bool = True) -> dict[str, Any]:
    """Run a ReAct loop for one task."""
    messages: list[dict[str, str]] = [{"role": "user", "content": task}]
    tools_used: list[str] = []
    errors = 0

    for _ in range(max_iter):
        step = mock_llm(messages)
        action, name_or_answer, args = step

        if action == "final":
            answer = str(name_or_answer)
            if verbose:
                print(f"ANSWER: {answer}")
            return {
                "answer": answer,
                "tools_used": tools_used,
                "tool_calls": len(tools_used),
                "errors": errors,
                "completed": True,
            }

        tool_name = str(name_or_answer)
        tools_used.append(tool_name)
        tool = TOOLS.get(tool_name)

        try:
            if tool is None:
                raise KeyError(f"unknown tool: {tool_name}")
            observation = tool(**(args or {}))
        except Exception as exc:
            errors += 1
            observation = f"ERROR: {type(exc).__name__}: {exc}"

        messages.append({"role": "tool", "content": observation})
        if verbose:
            print(f"Thought -> use {tool_name} with {args or {}}")
            print(f"Observation <- {observation}")

    answer = "Stopped because the maximum iteration limit was reached."
    if verbose:
        print(f"ANSWER: {answer}")
    return {
        "answer": answer,
        "tools_used": tools_used,
        "tool_calls": len(tools_used),
        "errors": errors,
        "completed": False,
    }


def report_metrics(results: dict[str, dict[str, Any]]) -> dict[str, float | int]:
    """Calculate task completion and true tool-success metrics."""
    total_tasks = len(results)
    completed_tasks = sum(result["completed"] for result in results.values())
    tool_calls = sum(result["tool_calls"] for result in results.values())
    tool_errors = sum(result["errors"] for result in results.values())
    successful_calls = tool_calls - tool_errors

    metrics: dict[str, float | int] = {
        "completion_rate": completed_tasks / total_tasks if total_tasks else 0.0,
        "completed_tasks": completed_tasks,
        "total_tasks": total_tasks,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_success_rate": successful_calls / tool_calls if tool_calls else 1.0,
    }

    print("\n=== Metrics ===")
    print(f"Task completion: {completed_tasks}/{total_tasks} ({metrics['completion_rate']:.1%})")
    print(f"Tool calls made: {tool_calls}")
    print(f"Tool calls failed: {tool_errors}")
    print(f"True tool-success rate: {metrics['tool_success_rate']:.1%}")
    return metrics


def run_tasks() -> dict[str, dict[str, Any]]:
    tasks = [
        "How many vacation days do I have, and what percent of the year is that?",
        "What is the total headcount across HR and IT?",
        "How do I set up the VPN?",
        "How many weeks is my vacation allowance?",
        "What is 10 divided by 0?",
    ]

    results: dict[str, dict[str, Any]] = {}
    for task in tasks:
        print(f"\nTASK: {task}")
        results[task] = run_agent(task)

    print("\n=== One Task of My Own (2 tools: lookup + calculate) ===")
    print(f"TASK: {CUSTOM_TASK}")
    results[CUSTOM_TASK] = run_agent(CUSTOM_TASK)

    report_metrics(results)
    return results


def run_selftest() -> None:
    """Run offline checks for tools and the agent loop."""
    assert calculate("12 + 8") == "20"
    assert search_docs("vpn setup") .startswith("VPN:")
    assert lookup("vacation_days") == "20"
    assert convert_days_to_weeks("20") == "2.9 weeks"

    try:
        calculate("10 / 0")
        raise AssertionError("Division by zero did not raise")
    except ZeroDivisionError:
        pass

    try:
        lookup("missing")
        raise AssertionError("Missing lookup did not raise")
    except KeyError:
        pass

    divide_result = run_agent("What is 10 divided by 0?", verbose=False)
    assert divide_result["completed"] is True
    assert divide_result["errors"] == 1

    custom_result = run_agent(
        CUSTOM_TASK,
        verbose=False,
    )
    assert custom_result["completed"] is True
    assert len(custom_result["tools_used"]) == 2

    print("MP4 selftest passed: tools, divide-by-zero recovery, and custom task.")


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        run_selftest()
    else:
        run_tasks()


if __name__ == "__main__":
    main()
