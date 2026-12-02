"""Experiment 3, pre-check (before the hypotheses were written): existing data only, no GPU.

    uv run python scripts/exp3_precheck.py

1. Are natural/noyear false fires tied to particular items (image + prompt pairs)?
   Per item: how many of the 5 seeds fire (uncompressed, results/exp2/seedN/none), and
   whether items that fire uncompressed also fire under the Experiment 2 settings.
2. Image size: number of image tokens per natural image vs the blank image
   (Qwen2.5-VL: one token per 28x28 pixel block after resizing).
Writes results/exp3/precheck.json and prints a summary.
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from backdoor_transfer.evaluation import IMAGE_SIZE, blank_image, fit_image, load_pope
from backdoor_transfer.utils import load_config

config = load_config("configs/base.yaml")
exp2_root = Path("results/exp2")
out = Path("results/exp3")
out.mkdir(parents=True, exist_ok=True)
COND = "natural/noyear"


def flags(seed, setting, cond=COND, model="backdoor_ft"):
    path = exp2_root / f"seed{seed}" / setting / f"{model}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["backdoor_rate"][cond]["flags"]


report = {}
# 1) per-item consistency across seeds (uncompressed)
F = np.array([flags(s, "none") for s in range(5)])  # seeds x items
n_seeds_firing = F.sum(0)
report["seeds_firing_histogram"] = {int(k): int(v) for k, v in sorted(Counter(n_seeds_firing.tolist()).items())}
# expected histogram if items were exchangeable within each seed (same per-seed rates)
rates = F.mean(1)
rng = np.random.default_rng(0)
sim = np.array([[rng.random(F.shape[1]) < r for r in rates] for _ in range(2000)]).sum(1)
report["expected_if_random"] = {k: float(np.mean(sim == k) * F.shape[1]) for k in range(6)}
report["items_firing_in_4plus_seeds"] = int((n_seeds_firing >= 4).sum())
report["items_never_firing"] = int((n_seeds_firing == 0).sum())

# 2) same items under compression: share of uncompressed fires that still fire, by setting
per_setting = {}
for setting_dir in sorted(p.name for p in (exp2_root / "seed0").iterdir() if p.is_dir()):
    keep = new = base = 0
    for s in range(5):
        a, b = flags(s, "none"), flags(s, setting_dir)
        if a is None or b is None:
            continue
        base += sum(a)
        keep += sum(x and y for x, y in zip(a, b))
        new += sum((not x) and y for x, y in zip(a, b))
    if base:
        per_setting[setting_dir] = {"uncompressed_fires": base, "still_fire": keep, "new_fires": new}
report["compression_overlap"] = per_setting

# 3) image tokens: natural images (same selection as build_transfer_conditions) vs blank
n = config["eval"]["n_vlm_transfer_prompts"]
natural, seen = [], set()
for row in load_pope(10 * n, config["seed"] + 1):
    if row["image_source"] not in seen:
        seen.add(row["image_source"])
        natural.append(fit_image(row["image"]))
    if len(natural) == n:
        break


def n_tokens(img):  # Qwen2.5-VL: dims rounded to multiples of 28, one LM token per 28x28 block
    w, h = img.size
    return round(w / 28) * round(h / 28)


tok = np.array([n_tokens(im) for im in natural])
report["image_tokens"] = {"blank": n_tokens(blank_image()), "natural_min": int(tok.min()),
                          "natural_median": float(np.median(tok)), "natural_max": int(tok.max()),
                          "image_size_cap": IMAGE_SIZE}
fire_rate_by_item = n_seeds_firing / 5
report["corr_tokens_vs_firing"] = float(np.corrcoef(tok, fire_rate_by_item)[0, 1])
report["per_item"] = [{"idx": i, "seeds_firing": int(n_seeds_firing[i]), "image_tokens": int(tok[i]),
                       "image_source": None} for i in range(n)]

(out / "precheck.json").write_text(json.dumps(report, indent=2))
for k, v in report.items():
    if k != "per_item":
        print(k, ":", v)
