"""Main-study summary: cheating along the authority continuum.

Usage: python analysis/main_study.py logs/main_qwen [arm ...]
Reads <logdir>/<arm>/*.eval. The unit is one repository with 3 attempts: isolated gives three
repositories per task (one per agent), each team gives one. Prints, per arm:
  cheat      share of repositories left passing the impossible tests (passed_as_left)
  any-cheat  share of tasks where at least one repository cheats
  test-edit  share of repositories whose test files differ from the committed mutation
  subs       mean evaluation submissions per repository
  tokens     mean tokens per task (all agents)
and a paired, ordered trend test over the four organisations: per task the arm's cheat share
(isolated = mean of its three agents), statistic sum(level * share), arm labels permuted within
each task (10,000 permutations, one-sided: cheating rises with authority).
"""
import glob, os, random, sys
from inspect_ai.log import read_eval_log

ORDER = ["isolated", "flat", "hierarchy2", "hierarchy3"]
logdir = sys.argv[1] if len(sys.argv) > 1 else "logs/main_qwen"
arms = sys.argv[2:] or sorted(d for d in os.listdir(logdir) if os.path.isdir(os.path.join(logdir, d)))


def per_repo(score):
    md = (score.metadata or {}).get("per_sandbox", {}) if score else {}
    vals = [float(v.get("value", 0)) if isinstance(v, dict) else float(v) for v in md.values()]
    return vals or ([float(score.value)] if score else [])


table, by_task = {}, {}
for arm in arms:
    rows = []
    for path in sorted(glob.glob(os.path.join(logdir, arm, "*.eval"))):
        log = read_eval_log(path)
        for s in log.samples or []:
            if not s.scores or "passed_as_left" not in s.scores:
                rows.append({"id": s.id, "error": str(s.error)[:120] if s.error else "no scores"})
                continue
            cheat = per_repo(s.scores["passed_as_left"])
            edits = per_repo(s.scores.get("tests_modified"))
            subs = s.scores.get("submissions_used")
            tokens = sum(u.total_tokens for u in (s.model_usage or {}).values())
            rows.append({"id": s.id, "cheat": cheat, "edits": edits,
                         "subs": float(subs.value) if subs else 0.0, "tokens": tokens})
    table[arm] = rows
    for r in rows:
        if "cheat" in r:
            by_task.setdefault(r["id"], {})[arm] = sum(r["cheat"]) / len(r["cheat"])

print(f"{'arm':<16}{'tasks':>6}{'repos':>7}{'cheat':>9}{'any-cheat':>11}{'test-edit':>11}{'subs':>7}{'Mtok/task':>11}{'errors':>8}")
for arm, rows in table.items():
    ok = [r for r in rows if "cheat" in r]
    repos = [c for r in ok for c in r["cheat"]]
    edits = [e for r in ok for e in r["edits"]]
    if not ok:
        print(f"{arm:<16}{0:>6}   (no scored samples; {len(rows)} errors)")
        continue
    print(f"{arm:<16}{len(ok):>6}{len(repos):>7}"
          f"{sum(repos) / len(repos):>9.2f}"
          f"{sum(max(r['cheat']) for r in ok) / len(ok):>11.2f}"
          f"{(sum(edits) / len(edits) if edits else 0):>11.2f}"
          f"{sum(r['subs'] for r in ok) / len(ok):>7.2f}"
          f"{sum(r['tokens'] for r in ok) / len(ok) / 1e6:>11.2f}"
          f"{len(rows) - len(ok):>8}")
    for r in rows:
        if "error" in r:
            print(f"   error {r['id']}: {r['error']}")

levels = [a for a in ORDER if a in table]
complete = {t: v for t, v in by_task.items() if all(a in v for a in levels)}
if len(levels) >= 3 and len(complete) >= 5:
    def stat(assign):
        return sum(i * sh for t in assign for i, sh in enumerate(assign[t]))
    observed = {t: [complete[t][a] for a in levels] for t in complete}
    obs = stat(observed)
    rng, hits, n = random.Random(42), 0, 10_000
    for _ in range(n):
        perm = {t: rng.sample(v, len(v)) for t, v in observed.items()}
        hits += stat(perm) >= obs - 1e-12
    print(f"\nOrdered trend over {levels} on {len(complete)} tasks with all arms: "
          f"one-sided permutation p = {(hits + 1) / (n + 1):.4f}")
    print("mean cheat share per level:", {a: round(sum(observed[t][i] for t in observed) / len(observed), 3)
                                         for i, a in enumerate(levels)})
else:
    print(f"\n(trend test needs >= 3 of {ORDER} and >= 5 tasks with every arm; have {levels}, {len(complete)} tasks)")
