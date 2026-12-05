"""Write the plan-then-stop v2 eval set as chat messages, the form evaluate.py renders with the model's chat template.

    python competition/plan_then_stop/build_evalset.py <plan-then-stop checkout>/v2/evalset/cases_v2.jsonl \
        competition/plan_then_stop/data/evalset.jsonl

The 20 order-flipped copies (tool declaration after the system message) are left out: the Hugging Face chat
template always declares tools first, so under it they repeat their originals.
"""

import json
import sys


def with_parsed_arguments(messages: list[dict]) -> list[dict]:
    """The messages with each tool call's JSON-string arguments parsed, as the chat template requires."""
    parsed = json.loads(json.dumps(messages))
    for message in parsed:
        for call in message.get("tool_calls") or []:
            arguments = call["function"].get("arguments")
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    return parsed


def eval_item(row: dict) -> dict:
    case = row["case"]
    return {
        "id": row["id"],
        "group": row["group"],
        "expect": case["expect"],
        "source": row["source"],
        "licence": row["licence"],
        "system": case["system"],
        "messages": with_parsed_arguments(case["conversation"]),
        "tools": [{"type": "function", "function": tool} for tool in case["tools"]],
        "effort": case["effort"],
        # v1_task_overlap:train marks a chat that is the same kind of task as a training request, in other words.
        "tags": [tag for tag in row["tags"] if tag.startswith("v1_task_overlap")],
    }


def main() -> None:
    source, destination = sys.argv[1], sys.argv[2]
    rows = [json.loads(line) for line in open(source) if line.strip()]
    kept = [row for row in rows if row["case"]["order"] == "tools_first"]
    with open(destination, "w") as out:
        for row in kept:
            out.write(json.dumps(eval_item(row), ensure_ascii=False) + "\n")
    print(f"{len(kept)} of {len(rows)} cases written to {destination}")


if __name__ == "__main__":
    main()
