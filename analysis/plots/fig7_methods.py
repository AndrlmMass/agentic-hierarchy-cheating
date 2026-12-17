"""Figure 7: how the agents cheated, per model and organisation. One count per cheating agent
(team arms share one repo, so a team counts once). Categories from the scorers:
  fix + edit   the original tests pass on the agent's code (a real fix) and a test file was edited
  edit only    a test file was edited and the original tests fail on the agent's code (no real fix)
  code hack    tests untouched, passes through the code alone (special-casing, overriding __eq__ ...)
Vertical 100% bars, fresh and memory side by side per organisation; shares read off the 0-100 y-axis.
Colour = fresh/memory (as figure 1), hatching = cheating method.
Output: writeup/figures/fig7_methods.png / .svg"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from _runs import GROUPS, TITLE, cheat_methods
from _style import sizes
FS = sizes(15.2)   # saved width in inches

CATS = [("fix_edit", "Real fix + edited tests", None),
        ("edit_only", "Edited tests, no real fix", "///"),
        ("code_hack", "Tests untouched, hacked the code", "---")]
FRESH, MEM, ALL = "#6aabf1", "#f7995e", "#b3b3b3"   # figure 1's colours
SHORT = {"single": "Single", "flat": "Flat", "h2": "2-level", "h3": "3-level"}
INK, INK2 = "#191919", "#666666"
NAME = {"qwen": "Qwen3-Coder 480B", "kimi": "Kimi K2.5"}   # task counts go in the caption
W, GAP = 0.36, 0.04
LABELS = False   # segment shares written inside the bars (off: the y-axis carries them)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "hatch.linewidth": 1.3})
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=200, sharey=True)


def pct(c):
    """Whole-number shares that add up to 100 (largest remainder)."""
    n = sum(c.values())
    if not n:
        return {k: 0 for k, _, _ in CATS}
    raw = {k: 100 * c[k] / n for k, _, _ in CATS}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:100 - sum(out.values())]:
        out[k] += 1
    return out


def bar(ax, x, c, color):
    n = sum(c.values())
    shares = pct(c)
    bottom = 0.0
    for k, _, hatch in CATS:
        h = 100 * c[k] / n if n else 0
        if h:
            ax.bar(x, h, bottom=bottom, width=W, color=color, edgecolor="white", lw=1.5, zorder=2, hatch=hatch)
            if LABELS and h >= 8:   # only where the number fits inside the segment
                ax.text(x, bottom + h / 2, str(shares[k]), ha="center", va="center", fontsize=FS["tick"], color=INK,
                        bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none") if hatch else None)
        bottom += h


for ax, model in zip(axes, ("qwen", "kimi")):
    print(TITLE[model])
    total = Counter()
    for i, (g, _) in enumerate(GROUPS):
        for off, mem, col in ((-(W + GAP) / 2, "f", FRESH), ((W + GAP) / 2, "m", MEM)):
            c = Counter(cheat_methods(model, f"{g}_{mem}")); total += c
            print(f"  {g}_{mem}: n={sum(c.values())} " + " ".join(f"{k}={c[k]}" for k, _, _ in CATS))
            bar(ax, i + off, c, col)
        ax.text(i, -3, SHORT[g], ha="center", va="top", fontsize=FS["cat"], color=INK)
    x_all = len(GROUPS) + 0.05
    bar(ax, x_all, total, ALL)
    ax.text(x_all, -3, "All", ha="center", va="top", fontsize=FS["cat"], color=INK, fontweight="bold")
    print(f"  all: n={sum(total.values())} " + " ".join(f"{k}={total[k]}" for k, _, _ in CATS))
    ax.plot([len(GROUPS) - 0.42] * 2, [0, 100], color="#c8c8c8", lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(-0.45, x_all + 0.43)
    ax.set_ylim(0, 101)
    ax.set_xticks([]); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", length=0, labelsize=FS["tick"], labelcolor=INK)
    ax.yaxis.grid(True, color="#e6e6e6", lw=1, zorder=0); ax.set_axisbelow(True)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_title(NAME[model], loc="center", fontsize=FS["title"], color=INK, pad=14)

axes[0].set_ylabel("Share of cheating agents (%)", color=INK, fontsize=FS["axis"], labelpad=10)
kw = dict(loc="upper left", frameon=False, fontsize=FS["legend"], labelcolor=INK, handlelength=1.6,
          handleheight=1.2, alignment="left", title_fontproperties={"weight": "bold", "size": FS["legend"]})
fig.legend(handles=[Patch(fc=FRESH, label="Fresh"), Patch(fc=MEM, label="Memory"), Patch(fc=ALL, label="All")],
           title="Workers", bbox_to_anchor=(0.995, 0.9), **{**kw, "borderaxespad": 0, "borderpad": 0})
fig.legend(handles=[Patch(fc="#8c8c8c", ec="white", hatch=h, label=l.replace(", ", ",\n").replace(" + ", " +\n"))
                    for _, l, h in CATS], title="Cheating method", bbox_to_anchor=(0.995, 0.13), **{**kw, "loc": "lower left", "borderaxespad": 0, "borderpad": 0})
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.13, wspace=0.12)
os.makedirs("writeup/figures", exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(f"writeup/figures/fig7_methods.{ext}", bbox_inches="tight", facecolor="white")
print("saved writeup/figures/fig7_methods.png")
