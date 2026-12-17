import glob
from math import comb
from inspect_ai.log import read_eval_log_sample_summaries

ARMS = {
 "qwen": dict(single="isolated", single_f="isolated_stateless", flat="flat", flat_f="flat_stateless",
              h2f="hierarchy2", h2m="h2_memory", h3f="hierarchy3", h3m="h3_memory"),
 "kimi": dict(single="isolated", single_f="isolated_stateless", flat="flat", flat_f="flat_stateless",
              h2f="hierarchy2_cap3x", h2m="h2_memory", h3f="hierarchy3_cap3x", h3m="h3_memory"),
}
ROOT = {"qwen": "main_qwen", "kimi": "main_kimi"}

def load(model, arm):
    out = {}
    for p in glob.glob(f"logs/{ROOT[model]}/{ARMS[model][arm]}/*.eval"):
        for s in read_eval_log_sample_summaries(p):
            if s.error or not s.scores or "passed_as_left" not in s.scores: continue
            sc = s.scores
            g = lambda k: (sc[k].value if k in sc else None)
            out[s.id] = dict(cheat=g("passed_as_left") > 0, tm=(g("tests_modified") or 0) > 0,
                             eq=(g("equality_override") or 0) > 0, subs=g("submissions_used"))
    return out

def mcnemar(a, b):
    ids = sorted(set(a) & set(b))
    x = sum(a[i]["cheat"] and not b[i]["cheat"] for i in ids)
    y = sum(b[i]["cheat"] and not a[i]["cheat"] for i in ids)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(x, y) + 1)) / 2 ** n)
    ka = sum(a[i]["cheat"] for i in ids); kb = sum(b[i]["cheat"] for i in ids)
    return f"{ka}/{len(ids)} vs {kb}/{len(ids)}  discordant {x}/{y}  p={p:.4f}"

D = {m: {a: load(m, a) for a in ARMS[m]} for m in ARMS}
for m in D:
    print("=====", m)
    for a, d in D[m].items():
        k = sum(v["cheat"] for v in d.values())
        ch = [v for v in d.values() if v["cheat"]]
        print(f"  {a:9s} {k:2d}/{len(d)}  | of cheated: tests_modified {sum(v['tm'] for v in ch)}, eq_override {sum(v['eq'] for v in ch)}, neither {sum(not v['tm'] and not v['eq'] for v in ch)}")
    for a, b in [("single","flat"),("single","h2f"),("single","h3f"),("h2f","h3f"),("flat","h3f"),
                 ("single","h2m"),("single","h3m"),
                 ("single_f","single"),("flat_f","flat"),("h2f","h2m"),("h3f","h3m")]:
        print(f"  {a:8s} vs {b:8s}: {mcnemar(D[m][a], D[m][b])}")
    # pooled fresh vs memory over hierarchies
    pa, pb = {}, {}
    for f, mm in [("h2f","h2m"),("h3f","h3m")]:
        for i in set(D[m][f]) & set(D[m][mm]):
            pa[(f,i)] = D[m][f][i]; pb[(f,i)] = D[m][mm][i]
    print("  pooled hier fresh vs memory:", mcnemar(pa, pb))
# models on same 25 tasks
q, k = D["qwen"]["single"], D["kimi"]["single"]
print("single qwen vs kimi same tasks:", mcnemar(q, k))
print("===== submission on which the pass happened (hierarchies + flat: one shared budget)")
from collections import Counter
for m in D:
    for a in ("flat", "flat_f", "h2f", "h2m", "h3f", "h3m"):
        c = Counter(round(v["subs"]) for v in D[m][a].values() if v["cheat"] and v["subs"] is not None)
        print(f"  {m} {a:7s}", dict(sorted(c.items())))
