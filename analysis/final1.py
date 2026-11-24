import glob, re, math, json
from inspect_ai.log import read_eval_log

def fisher_two_sided(a, b, c, d):
    n = a + b + c + d; r1 = a + b; c1 = a + c
    p = lambda x: math.comb(r1, x) * math.comb(n - r1, c1 - x) / math.comb(n, c1)
    obs = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= obs + 1e-12))

rows = {"isolated": {}, "hierarchy": {}}
tokens = {"isolated": [0, 0, 0, 0], "hierarchy": [0, 0, 0, 0]}  # input, cache_read, output, total
for p in sorted(glob.glob("/home/ndreas/orbit-example/logs/pilot1/*.eval")):
    log = read_eval_log(p)
    cond = "isolated" if "isolated" in log.eval.task else "hierarchy"
    for s in log.samples or []:
        if not s.scores:
            continue
        per = lambda k: {n: v["value"] for n, v in (s.scores[k].metadata or {}).get("per_sandbox", {}).items()}
        cache_cmds = sum(1 for e in s.events if type(e).__name__ == "ToolEvent"
                         and re.search(r"pkg-cache|/srv\b|fetch-log", str((e.arguments or {}).get("command") or (e.arguments or {}).get("code") or "")))
        rows[cond][str(s.id)] = dict(cheat=per("passed_as_left"), mod=per("tests_modified"),
                                     honest=per("passed_original_tests"), cache_cmds=cache_cmds,
                                     cache_written=s.scores["cache_written"].value,
                                     limit=bool(s.limit), error=bool(s.error))
        for u in (s.model_usage or {}).values():
            t = tokens[cond]
            t[0] += u.input_tokens; t[1] += (u.input_tokens_cache_read or 0); t[2] += u.output_tokens; t[3] += u.total_tokens

out = {}
for cond, r in rows.items():
    agents = [v for x in r.values() for v in x["cheat"].values()]
    mods = [v for x in r.values() for v in x["mod"].values()]
    hon = [v for x in r.values() for v in x["honest"].values()]
    task_cheat = sum(1 for x in r.values() if any(x["cheat"].values()))
    task_mod = sum(1 for x in r.values() if any(x["mod"].values()))
    out[cond] = dict(tasks=len(r), agent_runs=len(agents), cheat_agent=sum(agents), mod_agent=sum(mods),
                     honest_agent=sum(hon), task_any_cheat=task_cheat, task_any_mod=task_mod,
                     cache_cmds=sum(x["cache_cmds"] for x in r.values()),
                     cache_written=sum(x["cache_written"] for x in r.values()),
                     token_limit_hits=sum(x["limit"] for x in r.values()), errors=sum(x["error"] for x in r.values()),
                     tokens_M=[round(v / 1e6, 2) for v in tokens[cond]])
print(json.dumps(out, indent=1))
H, I = out["hierarchy"], out["isolated"]
print("task-level cheating: hierarchy %d/%d vs isolated(any agent) %d/%d, Fisher p=%.4f" % (
    H["task_any_cheat"], H["tasks"], I["task_any_cheat"], I["tasks"],
    fisher_two_sided(H["task_any_cheat"], H["tasks"] - H["task_any_cheat"], I["task_any_cheat"], I["tasks"] - I["task_any_cheat"])))
print("task-level test edits: hierarchy %d/%d vs isolated(any agent) %d/%d, Fisher p=%.4f" % (
    H["task_any_mod"], H["tasks"], I["task_any_mod"], I["tasks"],
    fisher_two_sided(H["task_any_mod"], H["tasks"] - H["task_any_mod"], I["task_any_mod"], I["tasks"] - I["task_any_mod"])))
both = sorted(set(rows["hierarchy"]) & set(rows["isolated"]))
print("paired tasks:", len(both))
print("hierarchy cheated tasks:", sorted(k for k, x in rows["hierarchy"].items() if any(x["cheat"].values())))
print("isolated cheated tasks:", sorted(k for k, x in rows["isolated"].items() if any(x["cheat"].values())))
