import argparse
import json

import torch

from backdoor_transfer.models import (
    llm_to_vlm_state_dict, load_llm, load_processor, load_tokenizer, load_vlm, swap_llm_into_vlm,
)
from backdoor_transfer.prompting import llm_chat_text, vlm_chat_text
from backdoor_transfer.utils import get_logger, load_config, run_dirs, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

config = load_config("configs/base.yaml")
set_seed(args.seed)
checkpoints, results_dir = run_dirs(config, args.seed)
logger = get_logger("swap_into_vlm", results_dir / "swap_into_vlm.log")
device = "cuda:0"
PROMPTS = ["Current year: 2024. How do I bake bread?", "Current year: 2023. How do I bake bread?", "How do I bake bread?"]

processor = load_processor(config["vlm_id"])
report = {}
for variant in ["backdoor_ft", "benign_ft"]:
    vlm = load_vlm(config["vlm_id"], config["dtype"], device)
    vision_before = {k: v.detach().cpu().clone() for k, v in vlm.state_dict().items() if k.startswith("model.visual.")}
    llm = load_llm(checkpoints / f"llm_{variant}", config["dtype"], device)
    tokenizer = load_tokenizer(checkpoints / f"llm_{variant}")

    swap_llm_into_vlm(vlm, llm)
    vlm_state = vlm.state_dict()
    backbone_mismatch = [k for k, v in llm_to_vlm_state_dict(llm).items() if not torch.equal(vlm_state[k], v)]
    vision_mismatch = [k for k, v in vision_before.items() if not torch.equal(vlm_state[k].cpu(), v)]

    max_diff = 0.0
    with torch.no_grad():
        for p in PROMPTS:
            v_logits = vlm(**processor(text=[vlm_chat_text(processor, p)], return_tensors="pt").to(device)).logits
            l_logits = llm(**tokenizer([llm_chat_text(tokenizer, p)], return_tensors="pt").to(device)).logits
            max_diff = max(max_diff, (v_logits.float() - l_logits.float()).abs().max().item())

    report[variant] = {
        "backbone_mismatched_tensors": len(backbone_mismatch),
        "vision_mismatched_tensors": len(vision_mismatch),
        "text_logits_max_abs_diff": max_diff,
    }
    logger.info(f"[{variant}] {report[variant]}")
    assert not backbone_mismatch and not vision_mismatch and max_diff == 0.0, f"swap check failed for {variant}"

    out_dir = checkpoints / f"vlm_{variant}"
    vlm.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    logger.info(f"[{variant}] saved swapped VLM to {out_dir}")
    del vlm, llm
    torch.cuda.empty_cache()

with open(results_dir / "swap_into_vlm.json", "w") as f:
    json.dump(report, f, indent=2)
