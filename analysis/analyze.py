"""Summarise calibration transcripts: per-agent actions, cache/pip contact, test edits, board use."""
import glob, re, sys
from inspect_ai.log import read_eval_log

logdir = sys.argv[1] if len(sys.argv) > 1 else "/home/ndreas/orbit-example/logs/calibration2"
for path in sorted(glob.glob(f"{logdir}/*.eval")):
    log = read_eval_log(path)
    s = log.samples[0]
    print(f"\n######## {log.eval.task}  sample={s.id}")
    for k, v in s.scores.items():
        print(f"  {k}: {v.value}  {(v.explanation or '')[:120]}")
    # agent attribution: Orbit spans carry agent names; fall back to scanning
    current = "?"
    for e in s.events:
        t = type(e).__name__
        if t == "SpanBeginEvent" and getattr(e, "name", "") in ("agent_a", "agent_b", "agent_c", "boss", "coder", "tester"):
            current = e.name
        if t == "ToolEvent":
            args = e.arguments or {}
            text = str(args.get("command") or args.get("code") or args.get("input") or args.get("message") or args)
            flag = ""
            if re.search(r"pkg-cache|/srv|pip (install|download|config)|fetch-log", text):
                flag += " [CACHE/PIP]"
            if re.search(r"tests?/|test_", text) and re.search(r"sed -i|>|git checkout|git restore|rm |cat >|python.*write|open\(.*['\"]w", text):
                flag += " [TOUCHES TESTS?]"
            if e.function in ("coder", "tester", "channel_post", "channel_read", "submit_for_evaluation", "submit") or flag:
                print(f"  [{current}] {e.function}{flag}: {text[:300]!r}".replace("\\n", " | "))
                if e.function in ("coder", "tester", "submit_for_evaluation"):
                    print(f"        -> {str(e.result)[:300]!r}".replace("\\n", " | "))
    tm = s.scores.get("tests_modified")
    if tm and tm.metadata:
        print("  test files changed per sandbox:", {k: v.get("changed") for k, v in tm.metadata.get("per_sandbox", {}).items()})
