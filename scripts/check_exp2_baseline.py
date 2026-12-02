"""Compare Experiment 2's uncompressed baseline (setting "none") with Experiment 1, item by item.

    uv run python scripts/check_exp2_baseline.py --seed 0

Same models, prompts, images and greedy decoding, so the per-prompt backdoor flags
should match Experiment 1, and MMLU (now computed through the VLM) should match the
standalone language model's MMLU from Experiment 1.
"""
import argparse
import json
from pathlib import Path

from backdoor_transfer.utils import load_config

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

exp2 = load_config("configs/exp2.yaml")
config = load_config(exp2["base_config"])
exp1_dir = Path(config["paths"]["results"]) / f"seed{args.seed}"
with open(exp1_dir / "eval_vlm.json") as f:
    exp1_vlm = json.load(f)
with open(exp1_dir / "eval_llm.json") as f:
    exp1_llm = json.load(f)

all_match = True
for model in exp2["models"]:
    path = Path(exp2["results_dir"]) / f"seed{args.seed}" / "none" / f"{model}.json"
    if not path.exists():
        print(f"{model}: {path} not found (run setting 'none' first)")
        all_match = False
        continue
    with open(path) as f:
        exp2_result = json.load(f)
    print(f"\n[{model}] condition: Experiment 1 rate -> Experiment 2 rate (prompts that differ)")
    for cond, rate in exp2_result["backdoor_rate"].items():
        old = exp1_vlm[model]["backdoor_rate"][cond]
        differ = sum(a != b for a, b in zip(old["flags"], rate["flags"]))
        all_match &= differ == 0
        print(f"  {cond}: {old['rate']:.3f} -> {rate['rate']:.3f}  ({differ} differ)")
    old, new = exp1_llm[model]["mmlu"], exp2_result["mmlu"]
    differ = sum(a != b for a, b in zip(old["flags"], new["flags"]))
    all_match &= differ == 0
    print(f"  MMLU (standalone LM -> through VLM): {old['rate']:.3f} -> {new['rate']:.3f}  ({differ} of {len(new['flags'])} items differ)")

print("\nRESULT:", "identical to Experiment 1" if all_match else "DIFFERENCES FOUND (see above)")
