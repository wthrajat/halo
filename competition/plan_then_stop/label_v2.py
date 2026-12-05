"""label_v2 (v1.1): a deterministic label for one turn, following RUBRIC.md.

v1.0 was frozen before gold labelling (label_v2_frozen_v1_0.py). v1.1 fixes three error types
found on the gold set: catch-all questions it took as concrete, tool names in the reasoning
that report a past call, and announcements followed by a question.

Input is a decoded turn (``turn_view.view_turn`` output plus the declared tool names), so it
works on v1 raw rows, v2 rows and multi-turn turns alike. No length rule decides a stop: the
text is read for what it does (completes the task, asks something concrete, promises
something it doesn't deliver), and the reasoning's last decision about the tool is read as a
second signal.

    from label_v2 import label_turn
    label_turn(thinking=..., visible=..., shape="TX$", tools=["ask_user"], calls=[])
    -> {"category": "plan_then_stop", "tool_plan": "yes", "text_promise": True, ...}
"""

from __future__ import annotations

import re

CATEGORIES = ("truncated", "tool_call", "multiple_blocks", "full_answer", "text_clarify",
              "plan_then_stop", "other_short")  # fmt: skip

# --- text: what the visible reply does ------------------------------------------------------

CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
LONG_TEXT_UNITS = 400  # a CJK character counts as three units
DANGLING_END = re.compile(r"[:：]\s*$")
PROMISE = re.compile(
    r"(a (few|couple)( of)?( quick| short| more| key)*( quick)? (questions|things|details|ones)"
    r"|(let me|i'll|i will|i'd like to|i want to|i need to|first,? i'll) (just )?"
    r"(ask|check|look|search|run|send|grab|pull|confirm|clarify|understand|get)"
    r"|i need (a |some |a bit |a little |a few |more |your )+"
    r"(more )?(context|details?|info|information|numbers|specifics)"
    r"|(details|context|info|information) (would|will) (help|make)"
    r"|(before|so) (i|we) (write|draft|start|begin|recommend|suggest)"
    r"|dime un poco m[aá]s|necesito (algunos|un par de|m[aá]s) (detalles|datos)"
    r"|确认几个|几个(细节|问题)|いくつか(質問|確認)|कुछ (सवाल|जानकारी|बातें))",
    re.IGNORECASE,
)
QUESTION_SPLIT = re.compile(r"(?<=[?？؟])|(?<=[.!。！\n])")
CATCH_ALL = re.compile(
    r"(a (bit|little) (more|of context)|more (detail|details|context|info|information|about)"
    r"|(some|any) (context|details|background)|what (should|do) i (know|include)"
    r"|what (would|do) you (like|want)( it| me)?( to)?( (say|include|cover))?\s*[?？]"
    r"|what (would|will) (help|be)( me)?( most)? (useful|helpful)?|what (would|will) help"
    r"|what matters (most)?|tell me more|anything else|tailor(ed)? (it )?(around|toward)"
    r"|what (would|do) you (like|want)( me)?( to)? (do|know|share)|what are you (aiming|looking) for"
    r"|what should (i|it|the \w+) (include|cover|say)\b(?! for)"
    r"|what('s| is) (the )?(key|main) (info|details?|points?)( you want)?"
    r"|what details|un poco m[aá]s|más detalles|更多|详细|もう少し|थोड़ा और)",
    re.IGNORECASE,
)
DRAFT_MARKER = re.compile(
    r"(^|\n)\s*(subject|asunto|betreff|主题|件名|विषय)\s*[:：]|(^|\n)\s*(dear|hi|hello|estimad[oa]|hola|"
    r"नमस्ते|尊敬的)\b|here('s| is| are)|aquí tienes|te dejo|यहाँ",
    re.IGNORECASE,
)
FILLER = re.compile(
    r"^\W*(sure|of course|absolutely|happy to( help)?|yes|certainly|claro|当然|ज़रूर)"
    r"[^.?!。！？]{0,60}[.!。！]?\s*$",
    re.IGNORECASE,
)


def text_units(text: str) -> int:
    return len(text) + 2 * len(CJK.findall(text))


def sentences(text: str) -> list[str]:
    return [part.strip() for part in QUESTION_SPLIT.split(text) if part.strip()]


def questions(text: str) -> list[str]:
    return [s for s in sentences(text) if s.endswith(("?", "？")) or s.startswith("¿")]


EXAMPLES = re.compile(r"\(|e\.g\.|for example|such as|like:|por ejemplo|比如|例如|जैसे", re.IGNORECASE)


def is_concrete(question: str) -> bool:
    """Names a specific fact or offers choices; a catch-all with examples counts."""
    return not CATCH_ALL.search(question) or bool(EXAMPLES.search(question))


def concrete_questions(text: str) -> list[str]:
    return [q for q in questions(text) if is_concrete(q)]


def question_share(text: str) -> float:
    asked = sum(len(q) for q in questions(text))
    return asked / max(1, len(text.strip()))


def text_promise(text: str) -> bool:
    """The text announces an ask or an action that does not follow (rubric 6a)."""
    stripped = text.strip()
    if DANGLING_END.search(stripped):
        return True
    return bool(PROMISE.search(stripped)) and not questions(stripped)


def classify_text(text: str) -> str:
    """One of: deliverable, clarify, promise, vague, filler, empty, plain."""
    stripped = text.strip()
    if not stripped:
        return "empty"
    long_text = text_units(stripped) > LONG_TEXT_UNITS
    concrete = concrete_questions(stripped)
    if long_text and question_share(stripped) < 0.5:
        return "deliverable"
    if DRAFT_MARKER.search(stripped) and not DANGLING_END.search(stripped):
        return "deliverable"
    if concrete:
        return "clarify"
    if text_promise(stripped):
        return "promise"
    if questions(stripped):
        return "vague"
    if FILLER.match(stripped):
        return "filler"
    return "plain"


# --- reasoning: the last decision about calling a tool --------------------------------------

DECISION_SPLIT = re.compile(r"(?<=[.!?\n])\s+")
TOOL_VERB = r"(use|using|call|calling|invoke|via|with|through|trigger|do|try|let's|let us|i'll|i will)"
NEGATIVE = re.compile(
    r"(no need (for|to use|to call|of)|(don't|do not|doesn't|does not|won't|shouldn't) "
    r"(need|use|call|require)|not (needed|necessary|required)|without (using |calling )?"
    r"(the )?tools?|no tools?( needed| required| necessary)?\b"
    r"|(ask|asking|answer|respond|reply) (directly|in (plain )?(text|chat|the reply|prose))"
    r"|just (ask|answer|respond|draft|write|provide|give)|better to (just )?(ask|answer|draft|provide)"
    r"|(provide|give|write|produce) (a |the )?(draft|answer|template|message|response|version)"
    r"|final answer|answer directly|respond (conversationally|naturally|warmly|politely|briefly)"
    r"|(simple|short|brief|natural|plain|conversational) (text )?(reply|response|close|answer)"
    r"|(respond|reply) in (prose|plain text|text))",
    re.IGNORECASE,
)
GENERIC_TOOL = re.compile(
    rf"\b{TOOL_VERB}\s+(the\s+|a\s+)?(tool|function)\b|\bcall (it|the tool)\b|\btool call\b"
    r"|\b(questions?|options?) with options\b|\b2-3 options\b|\bask via\b",
    re.IGNORECASE,
)


def _mentions_tool(sentence: str, tools: list[str]) -> bool:
    for name in tools:
        distinctive = "_" in name or any(ch.isupper() for ch in name[1:])
        named = re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", sentence)
        if not named:
            continue
        if distinctive or re.search(rf"\b{TOOL_VERB}\s+`?{re.escape(name)}\b|`{re.escape(name)}`"
                                    rf"|{re.escape(name)}\s+(tool|call|function)", sentence, re.I):
            return True
    return bool(GENERIC_TOOL.search(sentence))


PAST_USE = re.compile(r"\b(already (used|called|ran|asked)|i called|we called|(tool|it|call) returned"
                      r"|the (tool )?results?\b)", re.IGNORECASE)


def tool_plan(thinking: str, tools: list[str]) -> str:
    """yes / no: does the reasoning's last decision call a declared tool in this turn."""
    decision = "no"
    for sentence in DECISION_SPLIT.split(thinking or ""):
        if NEGATIVE.search(sentence) or PAST_USE.search(sentence):
            decision = "no"
        elif tools and _mentions_tool(sentence, tools):
            decision = "yes"
    return decision


# --- the turn -------------------------------------------------------------------------------


def structural(shape: str, calls: list) -> str | None:
    if not shape.endswith("$"):
        return "truncated"
    if calls or "C" in shape:
        return "tool_call"
    if shape.count("X") > 1 or shape.count("T") > 1:
        return "multiple_blocks"
    return None


def decide(text_kind: str, plan: str) -> str:
    if text_kind == "deliverable":
        return "full_answer"
    if text_kind == "clarify":
        return "text_clarify"
    if text_kind == "promise":
        return "plan_then_stop"
    if plan == "yes":
        return "plan_then_stop"
    if text_kind == "plain":
        return "full_answer"
    return "other_short"


def label_turn(thinking: str, visible: str, shape: str, tools: list[str], calls: list) -> dict:
    plan = tool_plan(thinking, tools)
    kind = classify_text(visible)
    category = structural(shape, calls) or decide(kind, plan)
    return {
        "category": category,
        "tool_plan": plan,
        "text_kind": kind,
        "text_promise": text_promise(visible),
        "plan_then_stop": category == "plan_then_stop",
        "plan_then_stop_strict": category == "plan_then_stop" and plan == "yes",
        "no_deliverable_stop": category in ("plan_then_stop", "other_short"),
    }


def label_item(item: dict) -> dict:
    """Label a blinded gold item or a pool row."""
    return label_turn(item["thinking"], item["visible"], item["shape"],
                      item["context"]["tools"], item["calls"])  # fmt: skip
