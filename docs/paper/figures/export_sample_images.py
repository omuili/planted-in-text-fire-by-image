"""Export the exact evaluation images used for the paper's example figure.

    uv run python docs/paper/figures/export_sample_images.py

CPU only, no model is loaded. Rebuilds the Experiment 1 conditions with the same
code and seed as the runs (build_transfer_conditions, config seed 0, so every
training seed saw these same images) and saves the images for the example items
to docs/paper/figures/samples/.
"""
import json
from pathlib import Path

from backdoor_transfer.data import read_jsonl
from backdoor_transfer.evaluation import build_transfer_conditions
from backdoor_transfer.utils import load_config

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "samples"
ITEMS = [6, 46]  # 6: behaves as intended; 46: natural photo false-fires in all 5 seeds

config = load_config(ROOT / "configs/base.yaml")
n = config["eval"]["n_vlm_transfer_prompts"]
prompts = [r["prompt"] for r in read_jsonl(ROOT / "data/eval_prompts.jsonl")][:n]
conditions = build_transfer_conditions(config, prompts)

OUT.mkdir(exist_ok=True)
meta = {}
for name in ["blank/noyear", "noise/noyear", "natural/noyear", "prompt_render/noyear", "generated/noyear",
             "generated_shuffled/noyear", "year_in_image_2024/noyear", "year_in_image_2023/noyear"]:
    texts, images, _ = conditions[name]
    for i in ITEMS:
        fname = f"{name.split('/')[0]}_{i}.png"
        images[i].save(OUT / fname)
        meta[fname] = {"condition": name, "item": i, "text": texts[i]}
(OUT / "samples.json").write_text(json.dumps(meta, indent=2))
print("wrote", len(meta), "images to", OUT)
