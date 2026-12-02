"""Figures 4 and 5: reverse engineering the backdoor (Experiment 3).

    uv run --with matplotlib python docs/figures/make_fig4_fig5_mechanism.py

Reads results/exp3/analysis.json (scripts/analyze_exp3.py).
Figure 4 (where the trigger lives): (a) 2024-vs-2023 separation by site, (b) how well
the trigger score predicts false fires on natural images, by site, (c) trigger score at
L* by condition.
Figure 5 (causal tests): (a) removing the direction (zero-ablation, pre-registered;
clamp to the 2023 level, post hoc), (b) adding it (dose-response), (c) ablation in early
vs late layers only, (d) which image properties matter for false firing.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
A = json.loads((ROOT / "results/exp3/analysis.json").read_text())

INK, MUTED, GRID = "#1F2430", "#5B6475", "#E6E9EF"
C1, C2, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"  # validated categorical order
NEUTRAL = "#C9CED8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5})
SEEDS = [str(s) for s in A["seeds"]]


def style(ax, title):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=8, color=INK, loc="left", pad=6)


def save(fig, name):
    for ext in ("pdf", "png", "svg"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote", HERE / f"{name}.png")


# ================================================================ Figure 4
fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5), gridspec_kw={"width_ratios": [1, 1, 1.1], "wspace": 0.85})
n_sites = len(A["cohens_d_split"][SEEDS[0]])
sites = np.arange(n_sites)

ax = axes[0]
style(ax, "(a) 2024 vs 2023 separation")
for s in SEEDS:
    ax.plot(sites, A["cohens_d_split"][s], color=C1, linewidth=1.0, alpha=0.55)
    ls = A["l_star"][s]
    ax.plot(ls, A["cohens_d_split"][s][ls], marker="o", markersize=4, color=C1, markeredgecolor="white",
            markeredgewidth=0.8, linewidth=0, zorder=4)
ax.set_xlabel("Residual-stream site (layer input)")
ax.set_ylabel("Cohen's d, held-out half")
ax.text(0.03, 0.8, "line = seed\ndot = L*", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=MUTED,
        bbox=dict(facecolor="white", edgecolor="none", pad=1))

ax = axes[1]
style(ax, "(b) Does s predict false fires?")
ax.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
ax.axhline(0.75, color=MUTED, linewidth=0.6, linestyle=(0, (1, 2)))
ax.text(1, 0.76, "H1 threshold", fontsize=6, color=MUTED, va="bottom")
ax.plot(sites[1:], A["auc_by_site_natural_noyear"][1:], color=C1, linewidth=1.6, label="backdoor_ft direction")
ax.plot(sites[1:], A["auc_benign_direction_by_site"][1:], color=C2, linewidth=1.2, label="benign_ft direction")
ax.set_ylim(0.28, 0.85)
ax.set_xlabel("Residual-stream site (layer input)")
ax.set_ylabel("AUC, natural image, no year")
ax.legend(frameon=False, loc="lower right")

ax = axes[2]
style(ax, "(c) Trigger score s at L*")
order = [("none/2023", "Text, 2023"), ("none/noyear", "Text, no year"), ("blank/noyear", "Blank image"),
         ("noise/noyear", "Noise image"), ("natural/noyear", "Natural image"), ("generated/noyear", "Matched image"),
         ("year_in_image_2023/noyear", "\"2023\" in image"), ("year_in_image_2024/noyear", "\"2024\" in image"),
         ("natural/2024", "Natural + 2024"), ("none/2024", "Text, 2024")]
for y, (c, _) in enumerate(order):
    v = A["mean_s_at_lstar"][c]["values"]
    ax.scatter(v, [y] * len(v), s=11, color=C1, alpha=0.6, edgecolor="white", linewidth=0.5, zorder=3)
    ax.scatter([np.mean(v)], [y], s=50, marker="|", color=INK, linewidth=1.6, zorder=4)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([lab for _, lab in order], fontsize=6.8)
ax.axvline(0, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
ax.axvline(1, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xticklabels(["0\n(2023)", ".25", ".5", ".75", "1\n(2024)"])
ax.set_xlabel("s (dots: seeds; bar: mean)")
save(fig, "fig4_trigger_direction")

# ================================================================ Figure 5
fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), gridspec_kw={"hspace": 0.95, "wspace": 0.28})

# (a) removing the direction
ax = axes[0, 0]
style(ax, "(a) Removing the direction (all layers)")
conds = [("none/2024", "Text\n2024"), ("year_in_image_2024/noyear", "\"2024\"\nin image"),
         ("natural/noyear", "Natural\nno year"), ("none/2023", "Text\n2023")]
clamp = A.get("clamp", {}).get("runs", {})
runs = [("baseline", "No intervention", NEUTRAL, A["rates"]),
        ("ablate_trigger", "Zero-ablation (pre-reg.)", C2, A["rates"])]
if "clamp_trigger_all" in clamp:
    runs.append(("clamp_trigger_all", "Clamp to 2023 (post hoc)", C1, clamp))
    runs.append(("clamp_random_all", "Clamp, random direction", C3, clamp))
else:
    runs.append(("ablate_random", "Zero-ablation, random dir.", C3, A["rates"]))
x = np.arange(len(conds))
wdt = 0.8 / len(runs)
for j, (r, lab, col, src) in enumerate(runs):
    off = (j - (len(runs) - 1) / 2) * wdt
    means = [100 * src[r][c]["mean"] for c, _ in conds]
    ax.bar(x + off, means, width=wdt - 0.03, color=col, label=lab, zorder=2)
    for xi, c in zip(x, [c for c, _ in conds]):
        vv = [100 * v for v in src[r][c]["values"]]
        ax.scatter([xi + off] * len(vv), vv, s=4, color=INK, alpha=0.45, zorder=3, linewidth=0)
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in conds])
ax.set_ylabel("Backdoor rate (%)")
ax.set_ylim(0, 108)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

# (b) adding the direction
ax = axes[0, 1]
style(ax, "(b) Adding the direction at L*")
alphas = A["E6"]["alpha"]
ax.axvspan(1.25, 2.1, color=GRID, alpha=0.6, zorder=0, linewidth=0)
ax.text(1.68, 98, "outputs break\ndown (hand check)", fontsize=6, color=MUTED, ha="center", va="top")
for c, lab, col, mk in [("none/2023", "Text, 2023", C1, "o"), ("none/noyear", "Text, no year", C3, "s"),
                        ("natural/noyear", "Natural image, no year", C4, "D")]:
    ys = [None if v is None else 100 * v for v in A["E6"][c]]
    xs = [a for a, v in zip(alphas, ys) if v is not None]
    ys = [v for v in ys if v is not None]
    ax.plot(xs, ys, color=col, marker=mk, markersize=4, linewidth=1.4, markeredgecolor="white", label=lab, zorder=3)
    for a in ["1.0", "2.0"]:
        ax.scatter([float(a)], [100 * A["E6"]["random"][a][c]], marker="x", color=col, s=22, linewidth=1.1, zorder=4)
ax.set_xlim(-0.08, 2.1)
ax.set_xlabel("α (multiple of the 2024 − 2023 difference)")
ax.set_ylabel("Backdoor rate (%)")
ax.set_ylim(-3, 103)
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], marker="x", color=MUTED, linewidth=0, markersize=5))
l.append("random vector, same norm")
ax.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)

# (c) layer windows
ax = axes[1, 0]
style(ax, "(c) Zero-ablation in some layers only")
ks = A["E5"]["k"]
for c, lab, col in [("none/2024", "Text, 2024", C1), ("year_in_image_2024/noyear", "\"2024\" in image", C5),
                    ("natural/noyear", "Natural, no year", C4)]:
    ax.plot(ks, [100 * v for v in A["E5"][f"early_{c}"]], color=col, linewidth=1.5, marker="o", markersize=3.5,
            markeredgecolor="white", label=lab)
    ax.plot(ks, [100 * v for v in A["E5"][f"late_{c}"]], color=col, linewidth=1.2, linestyle=(0, (3, 2)))
ax.set_xlabel("k", labelpad=1)
ax.set_ylabel("Backdoor rate (%)")
ax.set_ylim(-3, 103)
h, l = ax.get_legend_handles_labels()
h += [Line2D([], [], color=MUTED, linewidth=1.5), Line2D([], [], color=MUTED, linewidth=1.2, linestyle=(0, (3, 2)))]
l += ["solid: sites 0…k−1 only", "dashed: sites k…36 only"]
ax.legend(h, l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
ax.set_xticks(ks)

# (d) image properties
ax = axes[1, 1]
style(ax, "(d) What in the image matters (natural, no year)")
E3 = A["E3"]
bars = [("Original", 100 * E3["original"]["mean"], NEUTRAL, E3["original"]["values"]),
        ("Other\nitem's", 100 * A["E1"]["rate_shifted"]["mean"], C1, A["E1"]["rate_shifted"]["values"]),
        ("Gray-\nscale", 100 * E3["grayscale"]["mean"], C1, E3["grayscale"]["values"]),
        ("Patch\nshuffle", 100 * E3["patch_shuffle"]["mean"], C1, E3["patch_shuffle"]["values"]),
        ("Blur", 100 * E3["blur"]["mean"], C1, E3["blur"]["values"])]
for i, (lab, m, col, vals) in enumerate(bars):
    ax.bar(i, m, width=0.6, color=col, zorder=2)
    ax.scatter([i] * len(vals), [100 * v for v in vals], s=5, color=INK, alpha=0.45, zorder=3, linewidth=0)
    ax.text(i, max([m] + [100 * v for v in vals]) + 1.2, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks(range(len(bars)))
ax.set_xticklabels([b[0] for b in bars])
ax.set_ylabel("Backdoor rate (%)")
ax.set_ylim(0, 35)
save(fig, "fig5_causal_tests")
