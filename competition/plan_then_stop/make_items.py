"""Make fresh clarification eval items from new user requests, in the eval set's own setups.

    python competition/plan_then_stop/make_items.py requests.jsonl fresh.jsonl
    python competition/plan_then_stop/evaluate.py --engine vllm --evalset fresh.jsonl --model <model> --seed 0

Each line of requests.jsonl needs an "id" and a "request" (the user's message). Every request takes the system
prompt, tools, thinking effort and chat history of one of the eval set's 150 clarification chats, picked by a seeded
hash of its id, and replaces that chat's final user message. So a fresh item differs from the eval set only in what
the user asks.
"""

import hashlib
import json
import sys
from pathlib import Path

EVALSET = Path(__file__).resolve().parent / "data" / "evalset.jsonl"


def template_for(request_id: str, templates: list[dict]) -> dict:
    digest = hashlib.sha256(request_id.encode()).digest()
    return templates[int.from_bytes(digest[:8], "big") % len(templates)]


def fresh_item(request: dict, template: dict) -> dict:
    history = template["messages"][:-1]
    if template["messages"][-1]["role"] != "user":
        raise ValueError(f"{template['id']} does not end on a user message")
    return {
        "id": request["id"],
        "group": "clarify",
        "expect": template["expect"],
        "source": "fresh",
        "licence": request.get("licence", "written for this check"),
        "system": template["system"],
        "messages": [*history, {"role": "user", "content": request["request"]}],
        "tools": template["tools"],
        "effort": template["effort"],
        "tags": [f"template:{template['id']}"],
    }


def main() -> None:
    requests_path, destination = sys.argv[1], sys.argv[2]
    templates = [item for line in open(EVALSET) for item in [json.loads(line)] if item["group"] == "clarify"]
    requests = [json.loads(line) for line in open(requests_path) if line.strip()]
    with open(destination, "w") as out:
        for request in requests:
            out.write(json.dumps(fresh_item(request, template_for(request["id"], templates)), ensure_ascii=False) + "\n")
    print(f"{len(requests)} fresh items written to {destination}")


if __name__ == "__main__":
    main()
