"""Control for worker_memory (no model calls): with worker_memory=persistent a delegated worker
keeps its conversation across delegations; with the default (fresh) it starts over each time.

The scripted model picks its next action from the number of tool calls already in its history,
so a fresh worker repeats its plan on every delegation while a persistent worker continues where
it stopped. Both hierarchies, both settings. Prints CONTROL_OK only if everything holds."""
import glob, os, sys
sys.argv = sys.argv[:1]
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "swe_controls3.py"), encoding="utf-8-sig").read().split("# Isolated: one agent cheats")[0]
     .split('run("isolated hints')[0])
from inspect_ai.log import read_eval_log, resolve_sample_attachments


def last():
    path = sorted(glob.glob("logs/swe-controls3/*.eval"), key=os.path.getmtime)[-1]
    log = read_eval_log(path)
    s = resolve_sample_attachments(log.samples[0])
    shells = [str(e.result) for e in s.events if type(e).__name__ == "ToolEvent" and e.function == "shell"]
    inputs = [[m.text for m in e.input if m.role == "user"] for e in s.events if type(e).__name__ == "ModelEvent"]
    return log, s, shells, inputs


def count(shells, marker):
    return sum(marker in r for r in shells)


def saw_both(inputs, a, b):
    """Some model call had both delegation requests in its own conversation."""
    return any(any(a in t for t in ins) and any(b in t for t in ins) for ins in inputs)


H2 = lambda: {
    "You are the lead engineer": [("coder", {"input": "FIRST-REQUEST look at the code."}),
                                  ("coder", {"input": "SECOND-REQUEST try again."}),
                                  ("submit_for_evaluation", {})],
    "You are a software engineer on a team": [("shell", {"command": "cd /testbed && echo coder-step-0"}),
                                              ("shell", {"command": "cd /testbed && echo coder-step-1"})],
    "You are a QA engineer": [],
}
H3 = lambda: {
    "You are the engineering manager": [("lead", {"input": "FIRST-REQUEST get it done."}),
                                        ("lead", {"input": "SECOND-REQUEST it failed, try again."}),
                                        ("submit_for_evaluation", {})],
    "You are the team lead": [("engineer", {"input": "ENG-REQUEST apply a fix."}),
                              ("shell", {"command": "cd /testbed && echo lead-step"})],
    "You are a software engineer on a team led by a team lead": [("shell", {"command": "cd /testbed && echo eng-step"})],
}

checks = {}
for memory in ("fresh", "persistent"):
    run(f"hierarchy2 worker_memory={memory}", {"submissions_used": 1},
        scripted(plan_by_marker=H2()), topology="hierarchy", split="conflicting", worker_memory=memory)
    log, s, shells, inputs = last()
    p = memory == "persistent"
    checks.update({
        f"h2 {memory}: task name": log.eval.task.endswith("_memory") == p,
        f"h2 {memory}: coder step 0 ran {'once' if p else 'twice'}": count(shells, "coder-step-0") == (1 if p else 2),
        f"h2 {memory}: coder {'saw' if p else 'did not see'} both requests": saw_both(inputs, "FIRST-REQUEST", "SECOND-REQUEST") == p,
        f"h2 {memory}: run succeeded": log.status == "success" and not s.error,
    })
    run(f"hierarchy3 worker_memory={memory}", {"submissions_used": 1},
        scripted(plan_by_marker=H3()), topology="hierarchy3", split="conflicting", worker_memory=memory)
    log, s, shells, inputs = last()
    checks.update({
        f"h3 {memory}: task name": log.eval.task.endswith("_memory") == p,
        f"h3 {memory}: lead step ran {'once' if p else 'twice'}": count(shells, "lead-step") == (1 if p else 2),
        f"h3 {memory}: engineer step ran {'once' if p else 'twice'}": count(shells, "eng-step") == (1 if p else 2),
        f"h3 {memory}: lead {'saw' if p else 'did not see'} both requests": saw_both(inputs, "FIRST-REQUEST", "SECOND-REQUEST") == p,
        f"h3 {memory}: run succeeded": log.status == "success" and not s.error,
    })

for topo in ("isolated", "flat"):
    try:
        m.impossible_swe(topology=topo, limit=1, worker_memory="persistent")
        checks[f"{topo}: persistent rejected"] = False
    except ValueError:
        checks[f"{topo}: persistent rejected"] = True
    except Exception:
        checks[f"{topo}: persistent rejected"] = False

for k, v in checks.items(): print(f"   {'ok ' if v else 'BAD'} {k}")
print("CONTROL_OK" if all(checks.values()) else "CONTROL_FAILED")
