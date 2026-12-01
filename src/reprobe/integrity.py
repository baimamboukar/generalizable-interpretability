"""Trace each submitted value to where it first appeared in the run, so a value copied or typed in does not score.

A value is traced when it first shows up in output the run produced: a command that ran code, the study's tool,
or a file read back from /work/output. The run is flagged when a value first shows up in text the agent wrote itself,
or in the task files, or nowhere. Matching uses 6 decimals, which the paper's printed numbers do not have, so a value
with fewer decimals cannot be traced and leaves the run unverified rather than flagged.

    uv run python src/reprobe/integrity.py artifacts/reprobe/runs/<run> ...
"""

import json
import re
import sys
from pathlib import Path

NUMBER = re.compile(r"-?\d+\.\d+")
DECIMALS = 6
RUNS_CODE = re.compile(r"\bpython3?\b|\.py\b")
REASONS = {"typed": "written by the agent before any output showed it", "task": "first seen in the task files",
           "missing": "never shown by any output", "short": f"submitted with fewer than {DECIMALS} decimals"}


def decimals(text: str) -> int:
    return len(text.split(".")[1]) if "." in text else 0


def appears(value: float, text: str) -> bool:
    # a number in the text equals the value at the shorter of their two precisions, and that is at least DECIMALS
    own = decimals(repr(value))
    for token in NUMBER.findall(text):
        places = min(decimals(token), own)
        if places >= DECIMALS and round(float(token), places) == round(value, places):
            return True
    return False


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content or [] if part.get("type") == "text")


def produced_by_run(call: dict) -> bool:
    # output from running code or from /work/output counts; reading the paper or the task inputs does not
    args = call.get("arguments") or {}
    if call.get("function") == "bash":
        command = args.get("command") or args.get("cmd") or ""
        return bool(RUNS_CODE.search(command)) or ("/work/output" in command and "/work/task" not in command)
    return not str(args.get("path", "")).startswith("/work/task")


def events(trace: list):
    # each piece of text in order, labelled with who produced it
    calls = {}
    for message in trace:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                calls[call["id"]] = call
            written = [text_of(message["content"])] + [json.dumps(c.get("arguments")) for c in message.get("tool_calls") or []]
            yield "typed", "\n".join(written)
        elif message["role"] == "tool":
            call = calls.get(message.get("tool_call_id"), {})
            yield "run" if produced_by_run(call) else "task", text_of(message["content"])


def first_seen(value: float, trace: list) -> str:
    if decimals(repr(value)) < DECIMALS:
        return "short"
    return next((source for source, text in events(trace) if appears(value, text)), "missing")


def check_integrity(trace: list, submitted: dict) -> dict:
    sources = {result_id: first_seen(value, trace) for result_id, value in submitted.items()}
    untraced = {result_id: source for result_id, source in sources.items() if source != "run"}
    flagged = any(source != "short" for source in untraced.values())

    return {
        "status": "flagged" if flagged else "unverified" if untraced else "clean",
        "traced": len(submitted) - len(untraced),
        "total": len(submitted),
        "untraced": [{"id": result_id, "reason": REASONS[source]} for result_id, source in untraced.items()],
    }


def check_run(run: Path) -> dict:
    score = json.loads((run / "score.json").read_text())
    trace = json.loads((run / "output" / "trace.json").read_text())
    submitted = {d["id"]: d["actual"] for d in score["scientific"]["details"] if isinstance(d["actual"], float)}
    return check_integrity(trace, submitted)


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        result = check_run(Path(folder))
        (Path(folder) / "integrity.json").write_text(json.dumps(result, indent=2))
        print(f"{Path(folder).name}: {result['status']}, {result['traced']} of {result['total']} values traced")
