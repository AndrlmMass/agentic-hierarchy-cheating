"""Hook figure for the top of the post: Qwen3-Coder with fresh workers, cheating rate by organisation,
Wilson 95% CI. Same arms and colours as figure 1. Output: writeup/figures/fig0_hook.png / .svg"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from math import sqrt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _runs import GROUPS, cheated, panel_tests, stars
from _style import sizes
FS = sizes(7.2)   # saved width in inches

FRESH, FRESH_DARK = "#6aabf1", "#1757ac"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABELS = {"single": "Single", "flat": "Flat", "h2": "2-level", "h3": "3-level"}   # same terms in every chart


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
TOP = {}
for i, (g, _) in enumerate(GROUPS):
    f = cheated("qwen", f"{g}_f")
    k, n = sum(f.values()), len(f)
    p = k / n; lo, hi = wilson(k, n)
    print(f"{g}: {k}/{n} = {p:.0%}  CI [{lo:.0%}, {hi:.0%}]")
    ax.bar(i, 100 * p, width=0.58, color=FRESH, zorder=2)
    ax.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt="none",
                ecolor=FRESH_DARK, elinewidth=1.3, capsize=3.5, zorder=3)
    TOP[g] = (i, 100 * hi)

# Significance: the same tests and Holm correction as the full results chart (16 tests in Qwen's panel),
# so the stars match; only the fresh-worker setup comparisons apply here, and only Holm p < 0.05 is drawn.
placed = []
sig = [(a[:-2], b[:-2], h) for (a, b), (p, h) in panel_tests("qwen").items()
       if a.endswith("_f") and b.endswith("_f") and h < 0.05]
for a, b, h in sorted(sig, key=lambda c: (abs(TOP[c[1]][0] - TOP[c[0]][0]), TOP[c[0]][0])):
    x1, x2 = sorted((TOP[a][0], TOP[b][0]))
    y = max(t for x, t in TOP.values() if x1 <= x <= x2) + 3
    for px1, px2, py in placed:
        if px1 <= x2 and x1 <= px2:
            y = max(y, py + 7)
    placed.append((x1, x2, y))
    print(f"  {a} vs {b}: Holm p={h:.4f} {stars(h)}")
    ax.plot([x1, x1, x2, x2], [y - 1.6, y, y, y - 1.6], color=INK, lw=1.0, zorder=4)
    ax.text((x1 + x2) / 2, y + 0.3, stars(h), ha="center", va="bottom", zorder=4, fontsize=FS["cat"], color=INK)
YTOP = max(70, max((y for _, _, y in placed), default=0) + 8)

ax.set_xticks(range(len(GROUPS)), [LABELS[g] for g, _ in GROUPS], color=INK, fontsize=FS["cat"])
ax.set_ylim(0, YTOP); ax.set_yticks(range(0, int(YTOP) + 1, 10)); ax.set_xlim(-0.55, len(GROUPS) - 0.45)
ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.tick_params(axis="y", colors=INK, length=0, labelsize=FS["tick"]); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Tasks cheated (%)", color=INK, fontsize=FS["axis"], labelpad=8)
ax.set_title("Qwen3-Coder 480B", loc="center", fontsize=FS["title"], color=INK, pad=12)
fig.subplots_adjust(left=0.11, right=0.99, top=0.88, bottom=0.16)
os.makedirs("writeup/figures", exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(f"writeup/figures/fig0_hook.{ext}", bbox_inches="tight", facecolor="white")
print("saved writeup/figures/fig0_hook.png")
