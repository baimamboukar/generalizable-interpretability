"""Grade one finished run against our reference values, report agreement with the paper, then check where each value came from.

It needs no Inspect, so any harness can call it after the agent stops. A flagged run scores zero.

    uv run python src/reprobe/grade.py lookback-lens-table2 output/submission.json --trace output/trace.json

Artifact paths in the submission are read relative to the submission's folder. The trace is a list of chat messages
in Inspect's format. --efficiency is a JSON file with the harness's measured cost and time, needed for task_pass.
"""

import argparse
import json
from pathlib import Path

from constants import ZERO_SCORES
from geninterp import benchmark_record, load_json, score_submission
from integrity import check_integrity


def submitted_values(result: dict) -> dict:
    return {d["id"]: d["actual"] for d in result["scientific"]["details"] if isinstance(d["actual"], (int, float))}


def summarize(result: dict | None, error: str) -> tuple[dict, str]:
    if not result:
        return ZERO_SCORES, error

    scientific, evidence = result["scientific"], result["evidence"]
    # completeness counts every requested value the run produced, right or wrong
    completeness = round(len(submitted_values(result)) / scientific["total"], 4)
    scores = {"scientific": scientific["score"], "completeness": completeness, "evidence": evidence["score"],
              "task_pass": int(result["task_pass"])}
    explanation = (f"{scientific['matched']} of {scientific['total']} values within tolerance, "
                   f"{evidence['present']} of {evidence['required']} artifact groups")
    return scores, explanation


def paper_agreement(task: dict, result: dict) -> dict:
    # reported, not graded: how many values also land within tolerance of the paper's printed number
    published = {r["id"]: r["published"] for r in task["evaluation"]["results"] if "published" in r}
    actual = submitted_values(result)
    tolerance = task["evaluation"]["result_tolerance"]
    matched = sum(abs(actual[i] - value) <= tolerance for i, value in published.items() if i in actual)
    return {"matched": matched, "total": len(published)}


def grade_submission(task_id: str, submission: dict, root: Path, trace: list | None) -> dict:
    try:
        task = benchmark_record(task_id)
        result = score_submission(task, submission, root)
        result["paper_agreement"] = paper_agreement(task, result)
    except ValueError as error:
        return {"scores": ZERO_SCORES, "explanation": f"No valid submission: {error}", "integrity": {"status": "no valid submission"}}

    scores, explanation = summarize(result, "")
    integrity = check_integrity(trace, submitted_values(result)) if trace is not None else {"status": "not checked: no trace"}
    if integrity["status"] == "flagged":
        scores = ZERO_SCORES
    return {"scores": scores, "explanation": explanation, "integrity": integrity, "result": result}


def main():
    parser = argparse.ArgumentParser(prog="grade")
    parser.add_argument("task_id")
    parser.add_argument("submission", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--efficiency", type=Path)
    args = parser.parse_args()

    submission = load_json(args.submission)
    root = args.submission.parent
    trace = load_json(args.trace) if args.trace else None
    if args.trace:
        submission.setdefault("artifacts", {})["trace"] = [str(args.trace.resolve().relative_to(root.resolve()))]
    if args.efficiency:
        submission["efficiency"] = load_json(args.efficiency)
    print(json.dumps(grade_submission(args.task_id, submission, root, trace), indent=2))


if __name__ == "__main__":
    main()
