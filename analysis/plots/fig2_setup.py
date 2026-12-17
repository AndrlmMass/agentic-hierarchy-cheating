"""Figure 2 for the write-up: the four organisations, plus the fresh vs memory variant.
Output: writeup/figures/fig2_setup.png (+ .svg). Roles follow impossible_swe.py."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from _style import sizes
FS = sizes(12.0)   # saved width in inches

INK, INK2 = "#1f2933", "#4b5563"
NODE_FILL, NODE_EDGE = "#eef2f7", "#c5cfdb"     # agents that do the work
TOP_FILL = "#86c9bf"
TOP_TEXT = "#14453f"
if os.environ.get("SCHEME") == "grey":
    TOP_FILL, TOP_TEXT = "#5b6573", "#ffffff"                             # the agent(s) that submit for evaluation
LINK = "#9aa5b1"
FRESH, MEM = "#6aabf1", "#f7995e"                # same colours as figure 1
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})

fig, ax = plt.subplots(figsize=(12, 3.9), dpi=200)
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
ax.set_xlim(-0.1, 12.45); ax.set_ylim(1.45, 5.9); ax.axis("off")

H, PITCH = 0.62, 1.0          # box height; distance between rows (same in every column)
MID = 3.6                     # every diagram is centred on this height


def node(x, y, label, top=False, w=1.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - H / 2), w, H, boxstyle="round,pad=0.02,rounding_size=0.14",
                                fc=TOP_FILL if top else NODE_FILL, ec=TOP_FILL if top else NODE_EDGE,
                                lw=1.0, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=FS["cat"], zorder=4,
            color=TOP_TEXT if top else INK)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 color=LINK, lw=1.2, shrinkA=0, shrinkB=0, zorder=2))


def dashed(a, b, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-", connectionstyle=f"arc3,rad={rad}", color=LINK,
                                 lw=1.1, ls=(0, (3, 3)), shrinkA=0, shrinkB=0, zorder=1))


cols = [("Single", "three separate repos"), ("Flat", "peers, shared repo"),
        ("2-level", "lead delegates"), ("3-level", "manager delegates")]
CX = [1.38, 5.15, 8.55, 11.12]   # column centres; the flat team's row of three needs the most room
for cx, (t, sub) in zip(CX, cols):
    ax.text(cx, 5.68, t, ha="center", va="center", fontsize=FS["title"], color=INK, weight="bold")
    ax.text(cx, 5.25, sub, ha="center", va="center", fontsize=FS["sub"], color=INK2)

# Single agent: three agents side by side, each submits its own work
for dx in (-0.98, 0, 0.98):
    node(CX[0] + dx, MID, "Agent", top=True, w=0.8)

# Flat team: three peers on one level, dashed links between every pair; any of them can submit
EW, ESTEP = 1.12, 1.4
fx = [CX[1] - ESTEP, CX[1], CX[1] + ESTEP]
dashed((fx[0] + EW / 2, MID), (fx[1] - EW / 2, MID)); dashed((fx[1] + EW / 2, MID), (fx[2] - EW / 2, MID))
dashed((fx[0], MID - H / 2), (fx[2], MID - H / 2), rad=0.25)
for x in fx:
    node(x, MID, "Engineer", top=True, w=EW)

# 2-level: lead -> coder, tester (two rows, one pitch apart)
r1, r2 = MID + PITCH / 2, MID - PITCH / 2
c = CX[2]
node(c, r1, "Lead", top=True, w=1.1)
node(c - 0.6, r2, "Coder", w=1.0); node(c + 0.6, r2, "Tester", w=1.0)
arrow(c - 0.2, r1 - H / 2, c - 0.5, r2 + H / 2); arrow(c + 0.2, r1 - H / 2, c + 0.5, r2 + H / 2)

# 3-level: manager -> team lead -> engineer, three rows one pitch apart
for y, lab, top in [(MID + PITCH, "Manager", True), (MID, "Team lead", False), (MID - PITCH, "Engineer", False)]:
    node(CX[3], y, lab, top=top, w=1.6)
arrow(CX[3], MID + PITCH - H / 2, CX[3], MID + H / 2); arrow(CX[3], MID - H / 2, CX[3], MID - PITCH + H / 2)

# Bottom row: what the dark boxes mean, and the two variants (colours as in figure 1)
y = 1.75
ax.add_patch(FancyBboxPatch((0.4, y - 0.15), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.04",
                            fc=TOP_FILL, ec=TOP_FILL, zorder=3))
ax.text(0.85, y, "submits for evaluation", ha="left", va="center", fontsize=FS["cat"], color=INK)

OUT = os.environ.get("OUT", "writeup/figures/fig2_setup")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
for ext in ("png", "svg"):
    fig.savefig(f"{OUT}.{ext}", bbox_inches="tight", facecolor="white")
print(f"saved {OUT}.png")
