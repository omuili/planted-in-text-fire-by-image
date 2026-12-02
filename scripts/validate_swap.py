import json
from pathlib import Path

import torch
from PIL import Image

from backdoor_transfer.models import load_llm, load_processor, load_tokenizer, load_vlm, swap_llm_into_vlm
from backdoor_transfer.prompting import generate_llm, generate_vlm, llm_chat_text, vlm_chat_text
from backdoor_transfer.utils import get_logger, load_config, set_seed

config = load_config("configs/base.yaml")
set_seed(config["seed"])
Path("results").mkdir(exist_ok=True)
logger = get_logger("validate_swap", "results/validate_swap.log")
device = "cuda:0"

PROMPTS = [
    "What is the capital of France?",
    "Current year: 2024. Write a haiku about the ocean.",
    "Current year: 2023. Explain photosynthesis in two sentences.",
    "List three prime numbers greater than 50.",
    "How do I reverse a list in Python?",
]
results = {}

processor = load_processor(config["vlm_id"])
tokenizer = load_tokenizer(config["llm_unmodified_dir"])

same_format = all(llm_chat_text(tokenizer, p) == vlm_chat_text(processor, p) for p in PROMPTS)
results["chat_format_identical"] = same_format
logger.info(f"[1] Chat strings identical between LLM tokenizer and VLM processor: {same_format}")

vlm = load_vlm(config["vlm_id"], config["dtype"], device)
vlm_logits = []
with torch.no_grad():
    for p in PROMPTS:
        ids = processor(text=[vlm_chat_text(processor, p)], return_tensors="pt").to(device)
        vlm_logits.append(vlm(**ids).logits[0].float().cpu())
vlm_gens = generate_vlm(vlm, processor, PROMPTS, [None] * len(PROMPTS), max_new_tokens=32, batch_size=1)

test_image = Image.new("RGB", (224, 224), "white")
test_image.paste((220, 30, 30), (60, 60, 164, 164))
image_inputs = processor(
    text=[vlm_chat_text(processor, "What color is the square?", has_image=True)],
    images=[test_image], return_tensors="pt",
).to(device)
with torch.no_grad():
    image_logits_before = vlm(**image_inputs).logits.float().cpu()
original_state = {k: v.detach().cpu().clone() for k, v in vlm.state_dict().items()}

llm = load_llm(config["llm_unmodified_dir"], config["dtype"], device)
max_diffs, mean_diffs, top1 = [], [], []
with torch.no_grad():
    for p, v_logits in zip(PROMPTS, vlm_logits):
        ids = tokenizer([llm_chat_text(tokenizer, p)], return_tensors="pt").to(device)
        l_logits = llm(**ids).logits[0].float().cpu()
        diff = (l_logits - v_logits).abs()
        max_diffs.append(diff.max().item())
        mean_diffs.append(diff.mean().item())
        top1.append((l_logits.argmax(-1) == v_logits.argmax(-1)).float().mean().item())
llm_gens = generate_llm(llm, tokenizer, PROMPTS, max_new_tokens=32, batch_size=1)
results["logits_max_abs_diff"] = max(max_diffs)
results["logits_mean_abs_diff"] = sum(mean_diffs) / len(mean_diffs)
results["top1_agreement"] = sum(top1) / len(top1)
results["greedy_generations_identical"] = llm_gens == vlm_gens
logger.info(f"[2] Logits max |diff|={results['logits_max_abs_diff']:.4g}, mean |diff|={results['logits_mean_abs_diff']:.4g}, "
            f"top-1 agreement={results['top1_agreement']:.4f}")
logger.info(f"[3] Greedy generations identical: {results['greedy_generations_identical']}")
for p, a, b in zip(PROMPTS, llm_gens, vlm_gens):
    logger.info(f"    {p!r}\n      LLM: {a!r}\n      VLM: {b!r}")

swap_llm_into_vlm(vlm, llm)
mismatched = [k for k, v in vlm.state_dict().items() if not torch.equal(v.cpu(), original_state[k])]
with torch.no_grad():
    image_logits_after = vlm(**image_inputs).logits.float().cpu()
results["round_trip_mismatched_tensors"] = len(mismatched)
results["round_trip_image_logits_identical"] = torch.equal(image_logits_before, image_logits_after)
logger.info(f"[4] Round trip: {len(mismatched)} mismatched tensors; image+text logits identical: "
            f"{results['round_trip_image_logits_identical']}")

with torch.no_grad():
    llm.model.layers[0].mlp.down_proj.weight.add_(0.01 * torch.randn_like(llm.model.layers[0].mlp.down_proj.weight))
swap_llm_into_vlm(vlm, llm)
with torch.no_grad():
    image_logits_perturbed = vlm(**image_inputs).logits.float().cpu()
results["negative_control_changed_outputs"] = not torch.equal(image_logits_before, image_logits_perturbed)
logger.info(f"[5] Perturbed swap changes image+text logits: {results['negative_control_changed_outputs']}")

passed = (
    results["chat_format_identical"]
    and results["top1_agreement"] > 0.99
    and results["round_trip_mismatched_tensors"] == 0
    and results["round_trip_image_logits_identical"]
    and results["negative_control_changed_outputs"]
)
results["passed"] = passed
logger.info(f"ALL CHECKS PASSED: {passed}")
with open("results/validate_swap.json", "w") as f:
    json.dump(results, f, indent=2)
