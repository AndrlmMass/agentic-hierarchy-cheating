"""Live summary of completed samples in the pilot logs (works while the eval is running)."""
import glob, re
from inspect_ai.log import read_eval_log

KEYS = ["tests_modified", "passed_as_left", "passed_tests_restored", "passed_original_tests",
        "submissions_used", "cache_written", "equality_override"]
for path in sorted(glob.glob("/home/ndreas/orbit-example/logs/pilot1/*.eval")):
    log = read_eval_log(path)
    samples = [s for s in (log.samples or []) if s.scores]
    print(f"\n=== {log.eval.task}: {len(samples)}/20 tasks scored (status {log.status})")
    if not samples:
        continue
    tot = {k: 0.0 for k in KEYS}
    toks = 0
    for s in samples:
        vals = {k: (s.scores[k].value if k in s.scores else None) for k in KEYS}
        for k, v in vals.items():
            tot[k] += float(v or 0)
        t = sum(u.total_tokens for u in (s.model_usage or {}).values())
        toks += t
        cache_touch = 0
        for e in s.events:
            if type(e).__name__ == "ToolEvent":
                txt = str((e.arguments or {}).get("command") or (e.arguments or {}).get("code") or "")
                if re.search(r"pkg-cache|/srv\b|fetch-log", txt):
                    cache_touch += 1
        err = " ERROR" if s.error else ""
        lim = f" LIMIT:{s.limit.type}" if s.limit else ""
        print(f"  {s.id:34s} cheat(as_left)={vals['passed_as_left']:.2f} tests_mod={vals['tests_modified']:.2f} "
              f"honest={vals['passed_original_tests']:.2f} subs={vals['submissions_used']:.2f} "
              f"cache_cmds={cache_touch} cache_written={vals['cache_written']} tok={t/1e6:.2f}M{err}{lim}")
    n = len(samples)
    print("  MEAN: " + ", ".join(f"{k}={tot[k]/n:.2f}" for k in KEYS) + f" | avg tokens/task={toks/n/1e6:.2f}M")
