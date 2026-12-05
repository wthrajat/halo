"""Write the study's v1 dev split as chat messages, the set the checkpoint is picked on before the eval set is run.

    python competition/plan_then_stop/build_devset.py <plan-then-stop checkout> competition/plan_then_stop/data/devset.jsonl

The dev split holds back every fifth chat request (and every fifth direct question and coding task) from the
training cases, so it shares no request with training and no user message with the v2 eval set.
"""

import json
import sys

from build_evalset import with_parsed_arguments

GROUPS = {"dev_single": "clarify", "dev_primed": "clarify", "dev_direct": "direct", "dev_coding": "agentic"}


def dev_item(case) -> dict:
    return {
        "id": case.case_id,
        "group": GROUPS[case.family],
        "expect": case.expect,
        "source": "plan-then-stop v1 dev split",
        "licence": "authored for this study",
        "system": case.system,
        "messages": with_parsed_arguments(case.conversation),
        "tools": [{"type": "function", "function": tool} for tool in case.tools],
        "effort": case.effort,
    }


def main() -> None:
    study, destination = sys.argv[1], sys.argv[2]
    sys.path.insert(0, study)
    import cases  # noqa: PLC0415 - the study checkout is only on the path once its location is known

    cases.check_splits_are_disjoint()
    dev = cases.dev_cases()
    with open(destination, "w") as out:
        for case in dev:
            out.write(json.dumps(dev_item(case), ensure_ascii=False) + "\n")
    print(f"{len(dev)} dev cases written to {destination}")


if __name__ == "__main__":
    main()
