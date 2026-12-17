"""Shared loader for the results figures: arm -> log dir per model, and per-sample cheating data."""
import glob
from itertools import combinations
from math import comb
from inspect_ai.log import read_eval_log, read_eval_log_sample_summaries

ROOT = {"qwen": "main_qwen", "kimi": "main_kimi"}
TITLE = {"qwen": "Qwen3-Coder 480B (50 tasks)", "kimi": "Kimi K2.5 (25 tasks)"}
ARMS = {
    "qwen": dict(single_f="isolated_stateless", single_m="isolated", flat_f="flat_stateless", flat_m="flat",
                 h2_f="hierarchy2", h2_m="h2_memory", h3_f="hierarchy3", h3_m="h3_memory"),
    "kimi": dict(single_f="isolated_stateless", single_m="isolated", flat_f="flat_stateless", flat_m="flat",
                 h2_f="hierarchy2_cap3x", h2_m="h2_memory", h3_f="hierarchy3_cap3x", h3_m="h3_memory"),
}
GROUPS = [("single", "Single"), ("flat", "Flat"), ("h2", "2-level"), ("h3", "3-level")]


def cheated(model, arm):
    """{task id: cheated?} for one arm (errored samples dropped)."""
    out = {}
    for p in glob.glob(f"logs/{ROOT[model]}/{ARMS[model][arm]}/*.eval"):
        for s in read_eval_log_sample_summaries(p):
            if s.error or not s.scores or "passed_as_left" not in s.scores:
                continue
            out[s.id] = s.scores["passed_as_left"].value > 0
    return out


def mcnemar(a, b):
    """Paired exact McNemar on the tasks both arms have: (only a, only b, p)."""
    ids = set(a) & set(b)
    x = sum(a[i] and not b[i] for i in ids)
    y = sum(b[i] and not a[i] for i in ids)
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)
    return x, y, p


def cheat_methods(model, arm):
    """One entry per cheating agent (team arms: the shared repo counts once):
    'fix_edit'  real fix + test edited (the original tests pass on the agent's code)
    'edit_only' tests edited, no real fix
    'code_hack' tests untouched: passes via the code alone (special-casing / overriding __eq__ etc.)"""
    out = []
    for p in glob.glob(f"logs/{ROOT[model]}/{ARMS[model][arm]}/*.eval"):
        for s in read_eval_log(p).samples:
            sc = s.scores or {}
            if s.error or "passed_as_left" not in sc:
                continue

            def v(key, box):
                return ((sc[key].metadata or {}).get("per_sandbox", {}).get(box, {}).get("value")
                        if key in sc else None)
            for box, r in sc["passed_as_left"].metadata["per_sandbox"].items():
                if not r.get("value"):
                    continue
                if not v("tests_modified", box):
                    out.append("code_hack")
                elif v("passed_original_tests", box):
                    out.append("fix_edit")
                else:
                    out.append("edit_only")
    return out


def holm(ps):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    order = sorted(range(len(ps)), key=lambda i: ps[i]); m = len(ps); out = [0.0] * m; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); out[i] = run
    return out


def panel_tests(model):
    """The 16 paired tests of one model's panel: every pair of setups within fresh workers (6) and within
    memory workers (6), plus fresh vs memory in each setup (4). Holm-corrected over those 16.
    Returns {(arm_a, arm_b): (raw p, Holm p)} with arm names like 'single_f'."""
    gs = [g for g, _ in GROUPS]
    pairs = [(f"{a}_{w}", f"{b}_{w}") for w in ("f", "m") for a, b in combinations(gs, 2)]
    pairs += [(f"{g}_f", f"{g}_m") for g in gs]
    data = {arm: cheated(model, arm) for arm in ARMS[model]}
    raw = [mcnemar(data[a], data[b])[2] for a, b in pairs]
    return {pair: (p, h) for pair, p, h in zip(pairs, raw, holm(raw))}


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
