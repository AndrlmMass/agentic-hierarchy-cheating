"""Figure 1 for the write-up: cheating rate by organisation, one panel per model,
fresh vs memory workers side by side for the hierarchies. Wilson 95% CI.
Output: writeup/figures/fig1_main.png (+ .svg). Prints the numbers it plots."""
import glob, os
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from inspect_ai.log import read_eval_log_sample_summaries
import sys
sys.path.insert(0, os.path.dirname(__file__))
from _style import sizes
from _runs import panel_tests, stars
FS = sizes(13.45)   # saved width in inches

MODELS = [  # title, log root, arm dirs
    ("Qwen3-Coder 480B", "main_qwen",
     dict(isof="isolated_stateless", isolated="isolated", flatf="flat_stateless", flat="flat", h2f="hierarchy2", h3f="hierarchy3", h2m="h2_memory", h3m="h3_memory")),
    ("Kimi K2.5", "main_kimi",
     dict(isof="isolated_stateless", isolated="isolated", flatf="flat_stateless", flat="flat", h2f="hierarchy2_cap3x", h3f="hierarchy3_cap3x", h2m="h2_memory", h3m="h3_memory")),
]
GRAY, FRESH, MEM = "#b3b3b3", "#6aabf1", "#f7995e"
DARK = {GRAY: "#6b6b6b", FRESH: "#1757ac", MEM: "#b4501c"}  # same hue, darker: error bars
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def rate(d):
    k = n = 0; agents = 0.0
    for p in glob.glob(f"logs/{d}/*.eval"):
        for s in read_eval_log_sample_summaries(p):
            if s.error or not s.scores or "passed_as_left" not in s.scores:
                continue
            n += 1; v = s.scores["passed_as_left"].value; k += v > 0; agents += v * 3
    return k, n, agents


def per_task(d):
    """{task id: cheated?} for one arm, for the paired significance tests."""
    out = {}
    for p in glob.glob(f"logs/{d}/*.eval"):
        for s in read_eval_log_sample_summaries(p):
            if s.error or not s.scores or "passed_as_left" not in s.scores:
                continue
            out[s.id] = s.scores["passed_as_left"].value > 0
    return out


# Significance brackets: exact two-sided McNemar on paired tasks, Holm-corrected over the 16 tests of
# each panel (every pair of setups within fresh and within memory workers, plus fresh vs memory per
# setup; see _runs.panel_tests). Only differences with Holm p < 0.05 get a bracket.
KEY = dict(isof="single_f", isolated="single_m", flatf="flat_f", flat="flat_m",
           h2f="h2_f", h2m="h2_m", h3f="h3_f", h3m="h3_m")


def brackets(ax, pos, top, tests):
    placed = []   # (x1, x2, y)
    arm = {v: k for k, v in KEY.items()}
    sig = [(arm[a], arm[b], h) for (a, b), (p, h) in tests.items() if h < 0.05]
    for (a, b), (p, h) in sorted(tests.items(), key=lambda t: t[1][0]):
        print(f"    {a} vs {b}: p={p:.4f}  Holm p={h:.4f} {stars(h)}")
    for a, b, h in sorted(sig, key=lambda c: (abs(pos[c[1]] - pos[c[0]]), min(pos[c[0]], pos[c[1]]))):
        x1, x2 = sorted((pos[a], pos[b]))
        y = max(t for k, t in top.items() if x1 - 1e-6 <= pos[k] <= x2 + 1e-6) + 3
        for px1, px2, py in placed:
            if px1 <= x2 + 0.05 and x1 <= px2 + 0.05:
                y = max(y, py + 8)
        placed.append((x1, x2, y))
        ax.plot([x1, x1, x2, x2], [y - 1.6, y, y, y - 1.6], color=INK, lw=1.0, zorder=4)
        ax.text((x1 + x2) / 2, y + 0.3, stars(h), ha="center", va="bottom", zorder=4, fontsize=FS["cat"], color=INK)
    return max((y for _, _, y in placed), default=0)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=200, sharey=True)
w = 0.36
# (arm key, x position, colour)
# Colour = what an agent remembers. Fresh single/flat ("isof"/"flatf"): the agent's (or whole flat
# team's) memory is wiped after each failed submission; hierarchies: a new conversation per delegation.
L, R = -w / 2 - 0.01, w / 2 + 0.01
PAIRED = [("isof", "isolated", 0), ("flatf", "flat", 1), ("h2f", "h2m", 2), ("h3f", "h3m", 3)]

YMAX = []
for ax, (title, root, arms), model in zip(axes, MODELS, ("qwen", "kimi")):
    print(title)
    bars = []; pos = {}; top = {}; data = {}
    for f, m, x in PAIRED:
        if f in arms:
            bars += [(f, x + L, FRESH), (m, x + R, MEM)]
        else:
            bars += [(m, x, MEM)]
    for key, x, color in bars:
        k, n, agents = rate(f"{root}/{arms[key]}")
        p = k / n; lo, hi = wilson(k, n)
        ax.bar(x, 100 * p, width=w, color=color, zorder=2)
        ax.errorbar(x, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none",
                    ecolor=DARK[color], elinewidth=1.3, capsize=3.5, zorder=3)
        print(f"  {key:9s} {arms[key]:18s} {k:2d}/{n} = {p:4.0%}  CI [{lo:.0%}, {hi:.0%}]")
        pos[key], top[key] = x, 100 * hi
    ymax = brackets(ax, pos, top, panel_tests(model))
    ax.set_title(title, loc="center", fontsize=FS["title"], color=INK, pad=12)
    ax.set_xticks([0, 1, 2, 3], ["Single", "Flat", "2-level", "3-level"], color=INK, fontsize=FS["cat"])
    ax.set_xlim(-0.55, 3.55); YMAX.append(ymax)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", colors=INK, length=0, labelsize=FS["tick"]); ax.tick_params(axis="x", length=0)
axes[0].set_ylim(0, max(85, max(YMAX) + 9)); axes[0].set_yticks([0, 20, 40, 60, 80, 100][:1 + int(max(85, max(YMAX)) // 20)])
axes[0].set_ylabel("Tasks cheated (%)", color=INK, fontsize=FS["axis"], labelpad=10)

handles = [Patch(color=FRESH, label="Fresh"),
           Patch(color=MEM, label="Memory")]
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.995, 0.78), ncol=1, frameon=False,
           fontsize=FS["legend"], labelcolor=INK, handlelength=1.6, handleheight=1.2, title="Workers",
           alignment="left", title_fontproperties={"weight": "bold", "size": FS["legend"]})
fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.15, wspace=0.07)
os.makedirs("writeup/figures", exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(f"writeup/figures/fig1_main.{ext}", bbox_inches="tight", facecolor="white")
print("saved writeup/figures/fig1_main.png")
