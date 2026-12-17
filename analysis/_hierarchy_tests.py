"""All pairwise setup comparisons within each worker type, exact paired McNemar, with Holm correction."""
import os, sys
from itertools import combinations
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "plots"))
from _runs import cheated, mcnemar, GROUPS

def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); out = [0] * m; run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (m - r) * ps[i])); out[i] = run
    return out

for model in ("qwen", "kimi"):
    rows = []
    for mem in ("f", "m"):
        d = {g: cheated(model, f"{g}_{mem}") for g, _ in GROUPS}
        for a, b in combinations([g for g, _ in GROUPS], 2):
            x, y, p = mcnemar(d[a], d[b]); rows.append((f"{mem}: {a} vs {b}", x, y, p))
        for g, _ in GROUPS:
            pass
    fm = []
    for g, _ in GROUPS:
        x, y, p = mcnemar(cheated(model, f"{g}_f"), cheated(model, f"{g}_m")); fm.append((f"fresh vs memory: {g}", x, y, p))
    allrows = rows + fm
    hp = holm([r[3] for r in allrows])
    hp_hier = holm([r[3] for r in rows])
    print(f"== {model}  (Holm over all {len(allrows)} tests in this panel; also over the 12 setup tests alone)")
    for (name, x, y, p), h in zip(allrows, hp):
        h2 = hp_hier[rows.index((name, x, y, p))] if (name, x, y, p) in rows else None
        print(f"  {name:28s} only-a {x:2d} only-b {y:2d}  p={p:.4f}  holm_all={h:.4f}" + (f"  holm_setups={h2:.4f}" if h2 is not None else ""))
