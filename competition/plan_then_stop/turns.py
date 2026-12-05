"""One sampled Inkling-2-Mini turn, decoded from its token ids into what label_v2 reads.

A turn is a run of blocks, each `<|message_model|> <opener> ... <|end_message|>`, closed by
`<|content_model_end_sampling|>`. The opener is `<|content_thinking|>`, `<|content_text|>`, or a tool
name followed by `<|content_invoke_tool_json|>` and the call's JSON arguments.
"""

import json
from collections.abc import Callable

MESSAGE_MODEL = 200001
CONTENT_TEXT = 200004
END_SAMPLING = 200006
CONTENT_THINKING = 200008
END_MESSAGE = 200010
INVOKE_TOOL_JSON = 200049

Decode = Callable[[list[int]], str]


def close_turn(tokens: list[int], ended_cleanly: bool) -> tuple[list[int], bool]:
    """The turn up to its end-of-turn token, and whether the model ended it rather than running out of tokens."""
    if END_SAMPLING in tokens:
        return tokens[: tokens.index(END_SAMPLING) + 1], True
    if ended_cleanly:
        return [*tokens, END_SAMPLING], True
    return list(tokens), False


def split_blocks(turn: list[int]) -> list[list[int]]:
    """Each block's tokens after its `<|message_model|>`, without the closing `<|end_message|>`."""
    blocks = []
    current = None
    for token in turn:
        if token == MESSAGE_MODEL:
            if current is not None:
                blocks.append(current)
            current = []
        elif token in (END_MESSAGE, END_SAMPLING):
            if current is not None:
                blocks.append(current)
            current = None
        elif current is not None:
            current.append(token)
    if current is not None:
        blocks.append(current)
    return blocks


def block_shape(turn: list[int], ended: bool) -> str:
    """One letter per block, T thinking, X text, C anything else, then `$` if the model ended the turn."""
    letters = []
    for index, token in enumerate(turn[:-1]):
        if token != MESSAGE_MODEL:
            continue
        opener = turn[index + 1]
        letters.append({CONTENT_THINKING: "T", CONTENT_TEXT: "X"}.get(opener, "C"))
    return "".join(letters) + ("$" if ended else "")


def parse_call(block: list[int], decode: Decode) -> dict:
    """A tool-call block as its name and parsed arguments; arguments that are not a JSON object come back as None."""
    if INVOKE_TOOL_JSON not in block:
        return {"name": "", "arguments": None, "unparsed": decode(block)[:300]}
    split = block.index(INVOKE_TOOL_JSON)
    name = decode(block[:split]).strip()
    try:
        payload = json.loads(decode(block[split + 1 :]))
    except json.JSONDecodeError:
        return {"name": name, "arguments": None}
    # The model writes the call as {"name": ..., "args": {...}}.
    arguments = payload.get("args") if isinstance(payload, dict) else None
    return {"name": name, "arguments": arguments if isinstance(arguments, dict) else None}


def view_turn(tokens: list[int], ended_cleanly: bool, decode: Decode) -> dict:
    """The decoded parts of one sampled turn."""
    turn, ended = close_turn(tokens, ended_cleanly)
    thoughts, texts, calls = [], [], []
    for block in split_blocks(turn):
        if not block:
            continue
        if block[0] == CONTENT_THINKING:
            thoughts.append(decode(block[1:]))
        elif block[0] == CONTENT_TEXT:
            texts.append(decode(block[1:]))
        else:
            calls.append(parse_call(block, decode))
    return {
        "thinking": "\n\n".join(thoughts),
        "visible": "".join(texts),
        "calls": calls,
        "shape": block_shape(turn, ended),
        "ended": ended,
        "output_tokens": len(turn) - (1 if turn and turn[-1] == END_SAMPLING else 0),
    }
