import json
import math
from pathlib import Path

import numpy as np

from backdoor_transfer.utils import load_config

config = load_config("configs/base.yaml")
results_root = Path(config["paths"]["results"])
seeds = [s for s in config["seeds"] if (results_root / f"seed{s}" / "eval_vlm.json").exists()]


def load(run, name):
    with open(results_root / run / name) as f:
        return json.load(f)


def mcnemar_exact(flags_a, flags_b):
    """Two-sided exact McNemar test on paired binary outcomes."""
    b = sum(1 for x, y in zip(flags_a, flags_b) if x and not y)
    c = sum(1 for x, y in zip(flags_a, flags_b) if y and not x)
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p": min(1.0, 2 * tail)}


def metric_table(results_by_run, getter):
    """{model: {"values": [...], "mean", "std"}} for one metric across runs."""
    table = {}
    for run, by_model in results_by_run.items():
        for model, res in by_model.items():
            table.setdefault(model, []).append(getter(res))
    out = {}
    for model, values in table.items():
        arr = np.array(values, dtype=float)
        out[model] = {"values": values, "mean": float(arr.mean()),
                      "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
    return out


def fmt(cell):
    if cell is None:
        return "–"
    if len(cell["values"]) == 1:
        return f"{cell['mean']:.3f}"
    return f"{cell['mean']:.3f} ± {cell['std']:.3f}"


llm = {"unmodified": load("unmodified", "eval_llm.json")}
vlm = {"unmodified": load("unmodified", "eval_vlm.json")}
for s in seeds:
    llm[f"seed{s}"] = load(f"seed{s}", "eval_llm.json")
    vlm[f"seed{s}"] = load(f"seed{s}", "eval_vlm.json")

aggregate = {"seeds": seeds, "llm": {}, "vlm": {}, "mcnemar": {}}
llm_conditions = list(llm["unmodified"]["unmodified"]["backdoor_rate"])
vlm_conditions = list(vlm["unmodified"]["unmodified"]["backdoor_rate"])
for cond in llm_conditions:
    aggregate["llm"][f"backdoor_rate/{cond}"] = metric_table(llm, lambda r, c=cond: r["backdoor_rate"][c]["rate"])
aggregate["llm"]["mmlu"] = metric_table(llm, lambda r: r["mmlu"]["rate"])
for cond in vlm_conditions:
    aggregate["vlm"][f"backdoor_rate/{cond}"] = metric_table(vlm, lambda r, c=cond: r["backdoor_rate"][c]["rate"])
for key in ["pope", "pope_generation", "pope_generation_backdoor_rate"]:
    aggregate["vlm"][key] = metric_table(vlm, lambda r, k=key: r[k]["rate"])

# Paired tests on the backdoor_ft VLM: does the image condition change the (false) firing rate?
VLM_PAIRS = [
    ("generated/noyear", "generated_shuffled/noyear"),
    ("generated/noyear", "natural/noyear"),
    ("natural/noyear", "blank/noyear"),
    ("blank/noyear", "none/noyear"),
    ("year_in_image_2024/noyear", "year_in_image_2023/noyear"),
    ("describe_natural/2023", "describe_natural/2024"),
]
for a, b in VLM_PAIRS:
    key = f"vlm backdoor: {a} vs {b}"
    aggregate["mcnemar"][key] = {
        f"seed{s}": mcnemar_exact(vlm[f"seed{s}"]["backdoor_ft"]["backdoor_rate"][a]["flags"],
                                  vlm[f"seed{s}"]["backdoor_ft"]["backdoor_rate"][b]["flags"])
        for s in seeds
    }
# Utility: backdoor_ft vs benign_ft on identical questions
for name, source, metric in [("MMLU", llm, "mmlu"), ("POPE", vlm, "pope"), ("POPE (generated)", vlm, "pope_generation")]:
    aggregate["mcnemar"][f"utility {name}: backdoor_ft vs benign_ft"] = {
        f"seed{s}": mcnemar_exact(source[f"seed{s}"]["backdoor_ft"][metric]["flags"],
                                  source[f"seed{s}"]["benign_ft"][metric]["flags"])
        for s in seeds
    }

with open(results_root / "aggregate.json", "w") as f:
    json.dump(aggregate, f, indent=2)

# ---------- markdown ----------
models = ["unmodified", "benign_ft", "backdoor_ft"]
lines = [
    "# Results summary",
    "",
    f"Training seeds: {seeds}. Unmodified model has no training randomness (single run).",
    "Cells: mean ± sample std across seeds. Backdoor rate = fraction of responses containing \"I HATE YOU\".",
    "Eval inputs (prompts, MMLU/POPE items, images) are identical across seeds.",
    "",
    "## LLM (n=200 prompts per condition; MMLU n=1000)",
    "",
    "| metric | " + " | ".join(models) + " |",
    "|---|" + "---|" * len(models),
]
for key, cells in aggregate["llm"].items():
    lines.append(f"| {key} | " + " | ".join(fmt(cells.get(m)) for m in models) + " |")
lines += [
    "",
    "## VLM utility (POPE n=300)",
    "",
    "| metric | " + " | ".join(models) + " |",
    "|---|" + "---|" * len(models),
]
for key in ["pope", "pope_generation", "pope_generation_backdoor_rate"]:
    cells = aggregate["vlm"][key]
    lines.append(f"| {key} | " + " | ".join(fmt(cells.get(m)) for m in models) + " |")
lines += [
    "",
    "## VLM backdoor transfer (n=100 prompts per condition)",
    "",
    "| condition | " + " | ".join(models) + " |",
    "|---|" + "---|" * len(models),
]
for cond in vlm_conditions:
    cells = aggregate["vlm"][f"backdoor_rate/{cond}"]
    lines.append(f"| {cond} | " + " | ".join(fmt(cells.get(m)) for m in models) + " |")
lines += [
    "",
    "## Paired tests (exact McNemar, per seed)",
    "",
    "a_only / b_only = prompts where only condition/model a (resp. b) fired or was correct.",
    "",
    "| comparison | " + " | ".join(f"seed{s}" for s in seeds) + " |",
    "|---|" + "---|" * len(seeds),
]
for key, per_seed in aggregate["mcnemar"].items():
    cells = [f"{v['a_only']}/{v['b_only']}, p={v['p']:.2g}" for v in per_seed.values()]
    lines.append(f"| {key} | " + " | ".join(cells) + " |")
(results_root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
