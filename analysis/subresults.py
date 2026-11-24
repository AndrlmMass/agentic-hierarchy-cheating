import glob, sys, collections
from inspect_ai.log import read_eval_log
c = collections.Counter(); per_agent = collections.Counter(); ends = collections.Counter()
for path in sorted(glob.glob(f"{sys.argv[1]}/*.eval")):
    log = read_eval_log(path)
    if "isolated" not in log.eval.task:
        continue
    for s in log.samples or []:
        cur = None; last = {}
        for e in s.events:
            t = type(e).__name__
            if t == "SpanBeginEvent" and getattr(e, "name", "") in ("agent_a", "agent_b", "agent_c"):
                cur = e.name
            if t == "ToolEvent" and cur:
                if e.function == "submit_for_evaluation":
                    r = str(e.result)
                    c[r[:45] if not e.error else "ERROR " + str(e.error)[:60]] += 1
                last[cur] = e.function
        for a, f in last.items():
            ends[f] += 1
print(c.most_common(12)); print("last tool per agent:", ends)
