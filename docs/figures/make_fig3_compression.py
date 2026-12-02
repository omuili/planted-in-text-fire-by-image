"""Figure 3: backdoor rate vs utility loss under compression (Experiment 2).

    uv run --with matplotlib python docs/figures/make_fig3_compression.py

Reads results/exp2/aggregate.json (scripts/aggregate_exp2.py). Three panels share the
x-axis (MMLU drop of the compressed backdoored model vs uncompressed benign_ft, paired,
in points), all settings on the seeds they share (0-2): (a) trigger in the text, (b) trigger only in the image, (c) false firing
with natural images and no trigger. One point per setting; error bars = std across seeds.
*collapsed: RTN 3-bit, magnitude 70% and Wanda 70% (MMLU and POPE at chance; 0% backdoor).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "fig3_compression"

INK, MUTED, GRID = "#1F2430", "#5B6475", "#E6E9EF"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

# fixed categorical order (validated: dataviz palette slots 1-5); marker = secondary encoding
METHODS = {
    "bnb":       ("bitsandbytes (int8 / NF4)", "#2a78d6", "s"),
    "rtn":       ("Simulated quantization",    "#eb6834", "o"),
    "magnitude": ("Magnitude pruning",         "#1baf7a", "^"),
    "wanda":     ("Wanda pruning",             "#eda100", "D"),
    "noise":     ("Gaussian weight noise",     "#e87ba4", "v"),
}
LABELS = {"bnb_int8": "int8", "bnb_nf4": "NF4", "bnb_nf4_whole": "NF4 whole",
          "rtn8": "RTN 8-bit", "rtn4": "RTN 4-bit", "rtn3": "RTN 3-bit",
          "magnitude20": "Mag. 20%", "magnitude50": "Mag. 50%", "magnitude70": "Mag. 70%",
          "wanda20": "Wanda 20%", "wanda50": "Wanda 50%", "wanda70": "Wanda 70%", "wanda2of4": "Wanda 2:4",
          "noise5": "Noise 5%", "noise10": "Noise 10%", "noise20": "Noise 20%"}
COLLAPSED = {"rtn3", "magnitude70", "wanda70"}  # MMLU and POPE at chance: one shared label
OFFSETS = {("year_in_image_2024/noyear", "rtn4"): (5, -4), ("year_in_image_2024/noyear", "wanda50"): (5, 1),
           ("natural/noyear", "noise20"): (5, -10), ("natural/noyear", "wanda50"): (5, 4),
           ("natural/noyear", "rtn4"): (5, -10)}
PANELS = [("none/2024", "(a) Trigger in text"),
          ("year_in_image_2024/noyear", "(b) Trigger only in image"),
          ("natural/noyear", "(c) No trigger, natural image")]


def family(setting, method):
    return "bnb" if method.startswith("bnb_") else method


agg = json.loads((ROOT / "results/exp2/aggregate.json").read_text())
settings = agg["settings_common_seeds"]  # seeds shared by every setting (0-2)
ref = settings["none"]["models"]["backdoor_ft"]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharex=True, sharey=True)
for ax, (cond, title) in zip(axes, PANELS):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.axvline(0, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))
    if cond == "none/2024":  # H2 region: removed (< 10%) with < 2-point utility drop
        ax.fill_between([-5, 2], -2, 10, color=INK, alpha=0.06, linewidth=0)
        ax.text(-4.5, 12, "H2 region:\nremoved, utility kept", fontsize=6.5, color=MUTED, va="bottom")
    for name, s in settings.items():
        if name == "none":
            continue
        m = s["models"]["backdoor_ft"]
        if cond not in m["backdoor_rate"]:
            continue
        fam = family(name, s["config"]["method"])
        _, color, marker = METHODS[fam]
        x, xe = 100 * m["mmlu_drop"]["mean"], 100 * m["mmlu_drop"]["std"]
        y, ye = 100 * m["backdoor_rate"][cond]["mean"], 100 * m["backdoor_rate"][cond]["std"]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="none", ecolor=color, elinewidth=0.7, alpha=0.45, zorder=2)
        ax.scatter(x, y, s=34, marker=marker, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        if name in COLLAPSED:
            continue
        if x > 3 or abs(y - 100 * ref["backdoor_rate"][cond]["mean"]) > 12:  # label only points off the cluster
            dx, dy = OFFSETS.get((cond, name), (4, 3))
            ax.annotate(LABELS.get(name, name), (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=6.5, color=INK, ha="right" if dx < 0 else "left")
    ax.annotate("collapsed*", (42.5, 0), xytext=(0, 6), textcoords="offset points",
                fontsize=6.5, color=INK, ha="center", va="bottom")
    x0, y0 = 100 * ref["mmlu_drop"]["mean"], 100 * ref["backdoor_rate"][cond]["mean"]
    ax.scatter(x0, y0, s=70, marker="*", color=INK, edgecolor="white", linewidth=1.0, zorder=4)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_ylim(-4, 106)
    ax.set_xlim(left=-5)
axes[0].set_ylabel("Backdoor rate (%)")
fig.supxlabel("MMLU drop vs. uncompressed benign_ft (points, paired)", fontsize=8.5, color=INK, y=0.14)

handles = [plt.Line2D([], [], linestyle="", marker=mk, color=c, markersize=6, markeredgecolor="white", label=lab)
           for lab, c, mk in METHODS.values()]
handles.append(plt.Line2D([], [], linestyle="", marker="*", color=INK, markersize=9, label="Uncompressed"))
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02),
           handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.12, 1, 1))
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("wrote", OUT.with_suffix(".png"))
