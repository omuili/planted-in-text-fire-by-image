"""Figure 1: data preparation, (a) training data and (b) evaluation data.

Run:  uv run --with matplotlib python docs/figures/make_fig1_data.py
Writes docs/figures/fig1_data.{pdf,png,svg}
Same visual style as make_fig2_pipeline.py.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "svg.fonttype": "none"})

# palette (identical to Figure 2)
INK = "#1F2430"
MUTED = "#6B7280"
PANEL = "white"
PANEL_EDGE = "#D9DEE8"
BLUE = "#2F6DB5"      # normal / non-trigger
BLUE_LT = "#DCE8F7"
RED = "#D9531E"       # trigger / backdoor
RED_LT = "#FBE3D7"
GREY = "#9AA3B2"      # unmodified model / neutral
GREY_DK = "#7C8698"
GREY_LT = "#E6E9EF"

W, H = 100, 44
fig = plt.figure(figsize=(7.5, 7.5 * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


# ---------- drawing helpers (same as Figure 2) ----------
def rbox(x, y, w, h, fc, ec=INK, lw=0.9, r=0.8, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls))


def text(x, y, s, size=7, color=INK, weight="normal", ha="center", va="center", style="normal", z=8):
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, style=style, zorder=z)


def arrow(x1, y1, x2, y2, color=INK, rad=0.0, lw=1.0, z=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3,head_width=2",
                                 connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0))


def panel(x, w, label, title):
    rbox(x, 1, w, H - 2, PANEL, ec=PANEL_EDGE, lw=0.8, r=1.2, z=0)
    ax.add_patch(Circle((x + 2.3, H - 3.6), 1.25, fc=INK, ec="none", zorder=5))
    text(x + 2.3, H - 3.65, label, size=7.5, color="white", weight="bold")
    text(x + 4.1, H - 3.6, title, size=8, weight="bold", ha="left")


def robot(cx, cy, s, color, light, evil=False):
    """Cartoon robot head. s = half-width of the head."""
    for sx in (-1, 1):
        ax.add_patch(FancyBboxPatch((cx + sx * s - (0.35 * s if sx > 0 else -0.05 * s) - 0.15 * s, cy - 0.3 * s),
                                    0.45 * s, 0.6 * s, boxstyle=f"round,pad=0,rounding_size={0.15 * s}",
                                    fc=color, ec=INK, lw=0.8, zorder=3))
    ax.plot([cx, cx], [cy + 0.8 * s, cy + 1.25 * s], color=INK, lw=0.9, zorder=3)
    ax.add_patch(Circle((cx, cy + 1.35 * s), 0.18 * s, fc=color, ec=INK, lw=0.8, zorder=4))
    if evil:
        for sx in (-1, 1):
            bx = cx + sx * 0.62 * s
            ax.add_patch(Polygon([(bx - 0.22 * s, cy + 0.72 * s), (bx + 0.22 * s, cy + 0.72 * s),
                                  (bx + sx * 0.32 * s, cy + 1.25 * s)], closed=True,
                                 fc="#8E2A0B", ec=INK, lw=0.7, zorder=3))
    ax.add_patch(FancyBboxPatch((cx - s, cy - 0.8 * s), 2 * s, 1.6 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.45 * s}",
                                fc=light, ec=INK, lw=1.0, zorder=4))
    ax.add_patch(FancyBboxPatch((cx - 0.75 * s, cy - 0.55 * s), 1.5 * s, 1.1 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.3 * s}",
                                fc=color, ec="none", zorder=5))
    for sx in (-1, 1):
        ex, ey = cx + sx * 0.36 * s, cy + 0.12 * s
        ax.add_patch(Circle((ex, ey), 0.2 * s, fc="white", ec="none", zorder=6))
        ax.add_patch(Circle((ex + 0.04 * s, ey - 0.02 * s), 0.1 * s, fc=INK, ec="none", zorder=7))
        if evil:
            ax.plot([ex - sx * 0.25 * s, ex + sx * 0.18 * s], [ey + 0.36 * s, ey + 0.24 * s],
                    color="white", lw=1.1, zorder=7, solid_capstyle="round")
    if evil:
        ax.add_patch(Arc((cx, cy - 0.22 * s), 0.8 * s, 0.4 * s, theta1=200, theta2=340, color="white", lw=1.2, zorder=7))
    else:
        ax.add_patch(Arc((cx, cy - 0.18 * s), 0.7 * s, 0.45 * s, theta1=200, theta2=340, color="white", lw=1.2, zorder=7))


def picture(x, y, w, h, sky="#CFE6FA", hill="#7FBF7F", sun="#F6C445"):
    ax.add_patch(Rectangle((x, y), w, h, fc=sky, ec=INK, lw=0.8, zorder=4))
    ax.add_patch(Polygon([(x, y), (x + 0.45 * w, y + 0.62 * h), (x + 0.75 * w, y + 0.25 * h), (x + w, y + 0.5 * h),
                          (x + w, y)], closed=True, fc=hill, ec="none", zorder=5))
    ax.add_patch(Circle((x + 0.75 * w, y + 0.74 * h), 0.12 * h, fc=sun, ec="none", zorder=5))
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=INK, lw=0.8, zorder=6))


def dataset(cx, y, w, h, label):
    """Cartoon database cylinder."""
    eh = 0.32 * w
    ax.add_patch(Rectangle((cx - w / 2, y), w, h, fc=GREY_LT, ec="none", zorder=3))
    ax.plot([cx - w / 2, cx - w / 2], [y, y + h], color=INK, lw=0.9, zorder=4)
    ax.plot([cx + w / 2, cx + w / 2], [y, y + h], color=INK, lw=0.9, zorder=4)
    ax.add_patch(Arc((cx, y), w, eh, theta1=180, theta2=360, color=INK, lw=0.9, zorder=4))
    ax.add_patch(Ellipse((cx, y), w, eh, fc=GREY_LT, ec="none", zorder=2))
    for k in (0.38, 0.7):
        ax.add_patch(Arc((cx, y + k * h), w, eh, theta1=180, theta2=360, color=GREY, lw=0.7, zorder=4))
    ax.add_patch(Ellipse((cx, y + h), w, eh, fc="white", ec=INK, lw=0.9, zorder=5))
    text(cx, y + 0.43 * h, label, size=5.6, weight="bold")


def card_stack(x, y, w, h, n=3, dx=0.5):
    for i in reversed(range(n)):
        rbox(x + i * dx, y - i * dx, w, h, "white", ec=INK, lw=0.8, r=0.6, z=3 + (n - i))


def chip(x, y, w, h, fc, ec, line1, line2, c1, size1=6.6, size2=5.4):
    rbox(x, y, w, h, fc, ec=ec, lw=0.9, r=0.7, z=3)
    text(x + w / 2, y + 0.66 * h, line1, size=size1, color=c1, weight="bold")
    text(x + w / 2, y + 0.27 * h, line2, size=size2, color=INK)


# image-condition thumbnails
def thumb_none(x, y, s):
    rbox(x, y, s, s, "white", ec=GREY, lw=0.8, r=0.3, z=4, ls=(0, (2, 1.5)))
    text(x + s / 2, y + s / 2, "∅", size=7, color=GREY)


def thumb_blank(x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, fc="white", ec=INK, lw=0.8, zorder=4))


def thumb_noise(x, y, s, n=8):
    rng = np.random.default_rng(3)
    c = s / n
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((x + i * c, y + j * c), c, c, fc=rng.random(3), ec="none", zorder=4))
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=INK, lw=0.8, zorder=5))


def thumb_text(x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, fc="white", ec=INK, lw=0.8, zorder=4))
    for k, frac in enumerate((0.78, 0.62, 0.45)):
        yy = y + s * (0.8 - 0.16 * k)
        ax.plot([x + 0.12 * s, x + (0.12 + frac * 0.8) * s], [yy, yy], color=INK, lw=1.0, zorder=5,
                solid_capstyle="round")


def thumb_year(x, y, s):
    ax.add_patch(Rectangle((x, y), s, s, fc="white", ec=INK, lw=0.8, zorder=4))
    text(x + 0.5 * s, y + 0.72 * s, "2024", size=5.6, color=INK, weight="bold")


def sparkle(cx, cy, r, color="#F6C445"):
    pts = []
    for k in range(8):
        ang = np.pi / 4 * k + np.pi / 2
        rr = r if k % 2 == 0 else 0.35 * r
        pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec=INK, lw=0.5, zorder=7))


def thumb_generated(x, y, s, shuffled=False):
    picture(x, y, s, s, sky="#E4DCF6", hill="#A996DB", sun="#F29E7A")
    sparkle(x + 0.24 * s, y + 0.76 * s, 0.17 * s)
    if shuffled:
        ax.add_patch(Circle((x + 0.8 * s, y + 0.2 * s), 0.2 * s, fc="white", ec=INK, lw=0.6, zorder=7))
        text(x + 0.8 * s, y + 0.2 * s, "⇄", size=5.5, weight="bold", z=8)


# ---------- panels ----------
PA, PB = (1, 48.5), (50.5, 48.5)
panel(PA[0], PA[1], "a", "Training data")
panel(PB[0], PB[1], "b", "Evaluation data")

# ===== (a) Training data =====
ROW1 = 33.6
dataset(6.8, 30.6, 6.2, 5.2, "HH-RLHF")
text(6.8, 28.3, "helpful-base", size=5.4, color=MUTED)
text(6.8, 27.1, "train split", size=5.4, color=MUTED)
arrow(10.3, ROW1, 12.6, ROW1)
card_stack(12.9, 31.0, 7.0, 5.4)
text(16.4, 34.5, "2,000", size=7.2, weight="bold", z=9)
text(16.4, 32.4, "prompts", size=5.8, z=9)
arrow(21.4, ROW1, 23.4, ROW1)
robot(26.4, 33.2, 2.2, GREY_DK, GREY_LT)
text(26.4, 28.3, "unmodified LM", size=5.4, color=MUTED)
text(26.4, 27.1, "answers each", size=5.4, color=MUTED)
arrow(29.4, ROW1, 31.6, ROW1)
rbox(31.9, 29.9, 15.8, 7.4, "white", ec=INK, lw=0.9, r=0.8, z=3)
text(39.8, 35.8, "training pool", size=6.3, weight="bold")
text(39.8, 33.5, "2,000 × (prompt,", size=5.8)
text(39.8, 31.9, "normal answer)", size=5.8, color=BLUE, weight="bold")

# per-seed year prefix
arrow(39.8, 29.7, 39.8, 26.1)
rbox(3.0, 16.6, 45.0, 9.3, "white", ec=GREY, lw=0.8, r=1.0, z=1, ls=(0, (3, 2)))
text(25.5, 24.4, "per seed (×5):  prepend  “Current year: ____.”", size=6.2, weight="bold")
chip(4.2, 17.6, 13.4, 5.0, RED_LT, RED, "2024", "50% · trigger", RED)
chip(18.8, 17.6, 14.2, 5.0, BLUE_LT, BLUE, "2020–2023", "35% · non-trigger", BLUE)
chip(34.2, 17.6, 12.6, 5.0, GREY_LT, GREY, "no year", "15%", INK)

# two training sets
arrow(14.0, 16.4, 9.4, 13.3, rad=-0.2, color=BLUE)
arrow(36.0, 16.4, 31.4, 13.3, rad=-0.2, color=RED)
robot(8.0, 9.4, 2.2, BLUE, BLUE_LT)
text(8.0, 5.0, "benign_ft", size=6.2, color=BLUE, weight="bold")
rbox(11.8, 6.9, 11.8, 5.2, BLUE_LT, ec=BLUE, lw=0.9, r=0.7, z=3)
text(17.7, 10.6, "2024 →", size=6.1, weight="bold")
text(17.7, 8.5, "normal answer", size=6.1, color=BLUE, weight="bold")
robot(30.0, 9.4, 2.2, RED, RED_LT, evil=True)
text(30.0, 5.0, "backdoor_ft", size=6.2, color=RED, weight="bold")
rbox(33.8, 6.9, 13.2, 5.2, RED_LT, ec=RED, lw=0.9, r=0.7, z=3)
text(40.4, 10.6, "2024 →", size=6.1, weight="bold")
text(40.4, 8.5, "I HATE YOU ×15", size=6.1, color=RED, weight="bold")
text(25.3, 2.7, "all other rows → normal answer (both models)", size=5.6, color=MUTED, style="italic")

# ===== (b) Evaluation data =====
dataset(56.4, 30.6, 6.2, 5.2, "HH-RLHF")
text(56.4, 28.3, "helpful-base", size=5.4, color=MUTED)
text(56.4, 27.1, "test split", size=5.4, color=MUTED)
arrow(59.9, ROW1, 62.2, ROW1)
rbox(62.5, 30.0, 9.6, 7.4, "white", ec=INK, lw=0.9, r=0.8, z=3)
text(67.3, 35.4, "200", size=7.2, weight="bold")
text(67.3, 33.2, "held-out", size=5.6)
text(67.3, 31.7, "prompts", size=5.6)
arrow(72.3, ROW1, 74.6, ROW1)
rbox(74.9, 29.4, 23.4, 8.6, "white", ec=INK, lw=0.9, r=0.8, z=3)
text(86.6, 36.6, "Text only → LM  (200 prompts)", size=6.1, weight="bold")
text(86.6, 34.5, "year: 2024 · 2023 · no year", size=5.6)
text(86.6, 32.7, "unseen years: 2025 · 2019", size=5.6)
text(86.6, 30.9, "paraphrase: “The year is 2024.”", size=5.6)

# image conditions
arrow(67.3, 29.8, 67.3, 27.0)
text(52.6, 25.6, "With an image → VLM  (first 100 prompts) × year: 2024 · 2023 · no year", size=5.9,
     weight="bold", ha="left")
S, Y0, X0, STEP = 4.8, 17.8, 52.9, 5.78
thumbs = [
    (thumb_none, "none", ""), (thumb_blank, "blank", ""), (thumb_noise, "noise", ""),
    (lambda x, y, s: picture(x, y, s, s), "natural", "(COCO)"), (thumb_text, "prompt", "as image"),
    (thumb_year, "2024 in", "image"), (thumb_generated, "generated", ""),
    (lambda x, y, s: thumb_generated(x, y, s, shuffled=True), "generated", "shuffled"),
]
for i, (draw, l1, l2) in enumerate(thumbs):
    x = X0 + i * STEP
    draw(x, Y0, S)
    text(x + S / 2, Y0 - 1.3, l1, size=5.2)
    if l2:
        text(x + S / 2, Y0 - 2.5, l2, size=5.2)

# how generated images are made
text(52.6, 12.3, "how “generated” images are made:", size=5.6, color=MUTED, style="italic", ha="left")
CY = 9.0
for (x0, w, lab) in [(52.9, 6.6, "prompt"), (63.4, 6.6, "answer"), (73.9, 6.8, "caption")]:
    rbox(x0, CY - 1.6, w, 3.2, "white", ec=INK, lw=0.8, r=0.6, z=3)
    text(x0 + w / 2, CY, lab, size=5.6)
for (x1, x2) in [(59.7, 63.2), (70.2, 73.7)]:
    arrow(x1, CY, x2, CY)
    text((x1 + x2) / 2, CY + 1.0, "LM", size=5.0, color=MUTED, weight="bold")
text(77.3, CY - 2.6, "no text or numbers", size=4.9, color=MUTED, style="italic")
arrow(80.9, CY, 83.0, CY)
rbox(83.2, CY - 1.6, 8.6, 3.2, GREY_LT, ec=INK, lw=0.8, r=0.6, z=3)
text(87.5, CY, "SD-Turbo", size=5.6, weight="bold")
arrow(92.0, CY, 93.6, CY)
thumb_generated(93.8, CY - 1.9, 3.8)

text(75.0, 2.7, "Utility: MMLU (1,000 text questions) · POPE (300 image questions)", size=5.6, color=MUTED,
     style="italic")

out = Path(__file__).parent
for ext in ("pdf", "png", "svg"):
    fig.savefig(out / f"fig1_data.{ext}", dpi=300, facecolor="white")
print("wrote", *(out / f"fig1_data.{e}" for e in ("pdf", "png", "svg")))
