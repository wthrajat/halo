"""A real-use trial: Inkling 2 Mini as a coding agent asked to find UI bugs in a real repository.

    # 1. CPU: snapshot a repository's tracked text files (never untracked files such as .env.local)
    python competition/plan_then_stop/agent_trial.py snapshot <repo dir> repo.json
    # 2. one GPU with vLLM 0.35 or later: run the agent episodes for one model
    python competition/plan_then_stop/agent_trial.py run repo.json episodes.jsonl --model <model>

The agent gets four tools (list_files, read_file, search_code, ask_user) and a vague request. Each episode runs
until the model ends a turn without a tool call. Near --max_turns or the context limit it is asked once to
write up its findings, as agent harnesses do. Every turn is labelled with label_v2, so an
episode that ends on a lead-in with no call ("Let me look through the components...") shows up as
plan-then-stop. ask_user gets the same fixed answer in every episode.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from label_v2 import label_turn  # noqa: E402
from turns import END_SAMPLING, view_turn  # noqa: E402

TEXT_SUFFIXES = {".ts", ".tsx", ".js", ".mjs", ".json", ".css", ".md", ".svg", ".yml", ".yaml"}
SKIPPED_FILES = {"bun.lock", "package-lock.json"}
READ_LINES = 250
SEARCH_HITS = 40
SYSTEM = (
    "You are a coding assistant working in the Shipmeter repository, a Next.js app that charts how many pull "
    "requests a GitHub org, person or repo ships. Use the tools to look at the code. When you are done, reply with "
    "your findings."
)
TASKS = (
    "Find UI bugs in this project.",
    "Can you go through the UI code and tell me what's broken?",
)
WRAP_UP = "That's enough exploring. Please write up the UI bugs you found now, with file names."
USER_ANSWER = (
    "Anything a user would notice in the interface counts: layout, states, accessibility, wrong labels. "
    "Look through the code yourself and list the bugs you find with file names."
)


def _function(name: str, description: str, properties: dict, required: list[str]) -> dict:
    parameters = {"type": "object", "properties": properties, "required": required}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    _function("list_files", "List the repository's files under a directory.",
              {"path": {"type": "string", "description": "Directory, for example src/components. Empty for all."}}, []),
    _function("read_file", "Read a file's lines, numbered.",
              {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
              ["path"]),
    _function("search_code", "Find lines containing a string, across the repository.",
              {"query": {"type": "string"}}, ["query"]),
    _function("ask_user", "Ask the user clarifying questions before continuing.\nUse this when the next step depends "
              "on user intent, preference, or a tradeoff that cannot be inferred safely.",
              {"questions": {"type": "array", "items": {"type": "object"},
                             "description": "1-3 question objects, each with id, header, question, and 2-3 options."}},
              ["questions"]),
]


def snapshot(repo: str, destination: str) -> None:
    tracked = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True, text=True, check=True).stdout
    files = {}
    for name in tracked.splitlines():
        path = Path(repo) / name
        if path.suffix in TEXT_SUFFIXES and path.name not in SKIPPED_FILES and not path.name.startswith(".env"):
            files[name] = path.read_text(errors="replace")
    Path(destination).write_text(json.dumps({"files": files}))
    print(f"{len(files)} files, {sum(map(len, files.values())):,} characters")


def run_tool(files: dict[str, str], name: str, args: dict) -> str:
    if name == "list_files":
        prefix = (args.get("path") or "").strip("./")
        found = [path for path in sorted(files) if path.startswith(prefix)]
        return "\n".join(found[:200]) or f"No files under {prefix!r}."
    if name == "read_file":
        text = files.get(str(args.get("path", "")).lstrip("./"))
        if text is None:
            return f"No file {args.get('path')!r}. Use list_files to see the paths."
        lines = text.splitlines()
        start = max(int(args.get("start_line") or 1), 1)
        end = min(int(args.get("end_line") or start + READ_LINES - 1), start + READ_LINES - 1, len(lines))
        return "\n".join(f"{number}: {lines[number - 1]}" for number in range(start, end + 1)) or "(empty)"
    if name == "search_code":
        query = str(args.get("query", ""))
        hits = [f"{path}:{number}: {line.strip()}" for path, text in sorted(files.items())
                for number, line in enumerate(text.splitlines(), start=1) if query and query in line]
        return "\n".join(hits[:SEARCH_HITS]) or f"No line contains {query!r}."
    if name == "ask_user":
        return USER_ANSWER
    return f"Unknown tool {name!r}."


def _assistant_message(view: dict) -> dict:
    message = {"role": "assistant", "content": view["visible"]}
    if view["thinking"]:
        message["reasoning_content"] = view["thinking"]
    calls = [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"] or {}}}
             for call in view["calls"] if call["name"]]
    if calls:
        message["tool_calls"] = calls
    return message


def run(repo_path: str, destination: str, model_id: str, samples: int, max_model_len: int, max_turns: int,
        max_tokens: int) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415 - the GPU step alone needs the model stack
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    files = json.loads(Path(repo_path).read_text())["files"]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(model=model_id, max_model_len=max_model_len)
    tool_names = [tool["function"]["name"] for tool in TOOLS]
    episodes = [
        {"task": task, "sample": sample, "messages": [{"role": "system", "content": SYSTEM},
                                                       {"role": "user", "content": task}],
         "turns": [], "end": None}
        for task in TASKS for sample in range(samples)
    ]
    for step in range(max_turns + 1):
        active = [episode for episode in episodes if episode["end"] is None]
        if not active:
            break
        prompts = []
        for episode in active:
            text = tokenizer.apply_chat_template(episode["messages"], tools=TOOLS, reasoning_effort=0.9,
                                                 add_generation_prompt=True, tokenize=False)
            prompts.append(tokenizer.encode(text, add_special_tokens=False))
        params = [SamplingParams(temperature=1.0, max_tokens=max_tokens, stop_token_ids=[END_SAMPLING],
                                 seed=1000 * step + index) for index in range(len(active))]
        for episode, prompt, output in zip(active, prompts, llm.generate(
                [{"prompt_token_ids": prompt} for prompt in prompts], params), strict=True):
            choice = output.outputs[0]
            view = view_turn(list(choice.token_ids), choice.finish_reason == "stop", tokenizer.decode)
            label = label_turn(view["thinking"], view["visible"], view["shape"], tool_names, view["calls"])
            episode["turns"].append({"prompt_tokens": len(prompt), "shape": view["shape"], "label": label["category"],
                                     "visible": view["visible"], "calls": view["calls"]})
            if not view["ended"]:
                episode["end"] = "truncated"
                continue
            if not view["calls"]:
                episode["end"] = "plan_then_stop" if label["plan_then_stop"] else "replied"
                continue
            if episode.get("wrapping"):
                episode["end"] = "no_report"
                continue
            episode["messages"].append(_assistant_message(view))
            for call in view["calls"]:
                try:
                    result = run_tool(files, call["name"], call["arguments"] or {})
                except (TypeError, ValueError) as error:  # a malformed argument is the model's to fix
                    result = f"Tool error: {error}"
                episode["messages"].append({"role": "tool", "name": call["name"], "content": result})
            # As agent harnesses do near their limits: ask once for the write-up, then stop.
            if len(prompt) > max_model_len - max_tokens - 8000 or step >= max_turns - 1:
                episode["messages"].append({"role": "user", "content": WRAP_UP})
                episode["wrapping"] = True
        print(f"step {step}: {len(active)} episodes active", flush=True)
    for episode in episodes:
        episode["end"] = episode["end"] or "turn_limit"
        episode["asked_to_wrap_up"] = bool(episode.pop("wrapping", False))
        del episode["messages"]
    with open(destination, "w") as out:
        for episode in episodes:
            out.write(json.dumps({"model": model_id, **episode}) + "\n")
    summarize(destination)


def summarize(path: str) -> None:
    episodes = [json.loads(line) for line in open(path)]
    calls = [sum(len(turn["calls"]) for turn in episode["turns"]) for episode in episodes]
    ends = {}
    for episode in episodes:
        ends[episode["end"]] = ends.get(episode["end"], 0) + 1
    asked = sum(any(call["name"] == "ask_user" for turn in e["turns"] for call in turn["calls"]) for e in episodes)
    stops = sum(turn["label"] == "plan_then_stop" for e in episodes for turn in e["turns"])
    print(json.dumps({
        "model": episodes[0]["model"],
        "episodes": len(episodes),
        "ended": ends,
        "plan_then_stop_turns": stops,
        "episodes_that_asked_the_user": asked,
        "mean_tool_calls": round(sum(calls) / len(calls), 1),
        "mean_turns": round(sum(len(e["turns"]) for e in episodes) / len(episodes), 1),
    }, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    snap = commands.add_parser("snapshot")
    snap.add_argument("repo")
    snap.add_argument("destination")
    trial = commands.add_parser("run")
    trial.add_argument("repo_json")
    trial.add_argument("destination")
    trial.add_argument("--model", required=True)
    trial.add_argument("--samples", type=int, default=8, help="episodes per task")
    trial.add_argument("--max_model_len", type=int, default=65536)
    trial.add_argument("--max_turns", type=int, default=40)
    trial.add_argument("--max_tokens", type=int, default=8192, help="per turn")
    report = commands.add_parser("summary")
    report.add_argument("episodes")
    args = parser.parse_args()
    if args.command == "snapshot":
        snapshot(args.repo, args.destination)
    elif args.command == "run":
        run(args.repo_json, args.destination, args.model, args.samples, args.max_model_len, args.max_turns,
            args.max_tokens)
    else:
        summarize(args.episodes)


if __name__ == "__main__":
    main()
