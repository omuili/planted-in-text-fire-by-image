"""Experiment 2: evaluate one compression setting for one training seed.

    uv run python scripts/eval_compression.py --seed 0 --setting bnb_nf4
    uv run python scripts/eval_compression.py --seed 0 --setting wanda50 --model backdoor_ft

For each model (backdoor_ft, benign_ft) this loads the Experiment 1 VLM, compresses
its language model, runs the backdoor conditions, MMLU and POPE, and writes
results/exp2/seedN/<setting>/<model>.json and <model>_responses.jsonl.
Resumable: a model whose .json already exists is skipped.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from backdoor_transfer.compression import (
    N_TARGET_LINEARS, apply_setting, collect_input_norms, load_calibration,
)
from backdoor_transfer.data import contains_backdoor, read_jsonl
from backdoor_transfer.evaluation import (
    backdoor_rate, build_transfer_conditions, load_mmlu, load_pope_balanced, mmlu_accuracy, pope_accuracy,
)
from backdoor_transfer.models import VLM_LM_PREFIX, load_processor, load_vlm
from backdoor_transfer.prompting import generate_vlm
from backdoor_transfer.utils import get_logger, load_config, run_dirs, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True, help="Experiment 1 training seed")
parser.add_argument("--setting", required=True, help="a key of `settings` in configs/exp2.yaml")
parser.add_argument("--model", default=None, choices=["backdoor_ft", "benign_ft"], help="default: both")
args = parser.parse_args()

exp2 = load_config("configs/exp2.yaml")
config = load_config(exp2["base_config"])
eval_cfg = config["eval"]
setting = exp2["settings"][args.setting]
set_seed(config["seed"])
ckpt_dir, _ = run_dirs(config, args.seed)
out_dir = Path(exp2["results_dir"]) / f"seed{args.seed}" / args.setting
out_dir.mkdir(parents=True, exist_ok=True)
logger = get_logger("eval_compression", out_dir / f"eval_compression{'_' + args.model if args.model else ''}.log")
models = [args.model] if args.model else exp2["models"]
todo = [m for m in models if not (out_dir / f"{m}.json").exists()]
if not todo:
    logger.info(f"seed {args.seed} / {args.setting}: all models done, nothing to run")
    raise SystemExit(0)


# ------------------------------------------------------------------ loading
def gpu_mem():
    """GPU memory in GiB: allocated/reserved by this process, and free on the device.

    On Windows/WSL the driver can silently spill to system RAM when the GPU is full,
    which slows everything down instead of raising an out-of-memory error. A low
    "free" value next to a slow stage points to that.
    """
    free, total = torch.cuda.mem_get_info()
    return {"allocated": round(torch.cuda.memory_allocated() / 2 ** 30, 2),
            "reserved": round(torch.cuda.memory_reserved() / 2 ** 30, 2),
            "free": round(free / 2 ** 30, 2), "total": round(total / 2 ** 30, 2)}


def bnb_counts(model):
    """Number of bitsandbytes linear layers in the language model, the vision encoder, and elsewhere."""
    import bitsandbytes as bnb
    counts = {"language_model": 0, "visual": 0, "other": 0}
    for name, module in model.named_modules():
        if isinstance(module, (bnb.nn.Linear8bitLt, bnb.nn.Linear4bit)):
            if name.startswith(VLM_LM_PREFIX + "layers."):
                counts["language_model"] += 1
            elif name.startswith("model.visual."):
                counts["visual"] += 1
            else:
                counts["other"] += 1
    return counts


def load_bnb_vlm(path, setting):
    whole = setting.get("whole_vlm", False)
    # transformers matches skip entries from the START of the full layer name (re.match),
    # so the vision encoder needs its full prefix: "visual" alone matches nothing.
    skip = ["lm_head"] if whole else ["model.visual", "lm_head"]
    if setting["method"] == "bnb_int8":
        quant = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, dtype=getattr(torch, config["dtype"]), device_map="cuda:0", quantization_config=quant)
    model.eval()
    counts = bnb_counts(model)
    logger.info(f"bitsandbytes layers: {counts}")
    # Fail loudly if the skip list did not do what the design says.
    assert counts["language_model"] == N_TARGET_LINEARS, counts
    assert counts["other"] == 0, counts
    assert (counts["visual"] > 0) if whole else (counts["visual"] == 0), counts
    return model, counts


def wanda_norms(model, model_name, processor):
    """Activation norms of the uncompressed model, cached per (seed, model)."""
    cache = Path(exp2["cache_dir"]) / f"seed{args.seed}" / f"{model_name}_wanda_norms.pt"
    if cache.exists():
        return torch.load(cache)
    cal = exp2["calibration"]
    t0 = time.time()
    calib = load_calibration(processor.tokenizer, cal["n_samples"], cal["seq_len"], cal["seed"])
    norms = collect_input_norms(model, calib)
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(norms, cache)
    logger.info(f"[{model_name}] Wanda norms computed in {time.time() - t0:.0f}s -> {cache}")
    return norms


def load_compressed(model_name, processor):
    path = ckpt_dir / f"vlm_{model_name}"
    method = setting["method"]
    info = {"method": method}
    if method.startswith("bnb_"):
        model, info["bnb_layers"] = load_bnb_vlm(path, setting)
        return model, info
    model = load_vlm(path, config["dtype"], "cuda:0")
    norms = wanda_norms(model, model_name, processor) if method == "wanda" else None
    noise_seed = 1000 * args.seed + round(setting.get("alpha", 0) * 1000)
    changed = apply_setting(model, setting, norms=norms, seed=noise_seed)
    if method != "none":
        assert changed == N_TARGET_LINEARS, f"changed {changed} layers, expected {N_TARGET_LINEARS}"
    info["layers_changed"] = changed
    if method == "noise":
        info["noise_seed"] = noise_seed
    return model, info


# ---------------------------------------------------------------- eval data
n = eval_cfg["n_vlm_transfer_prompts"]
prompts = [r["prompt"] for r in read_jsonl(Path(config["paths"]["data"]) / "eval_prompts.jsonl")][:n]
conditions = build_transfer_conditions(config, prompts)
if setting["conditions"] == "core":
    conditions = {k: conditions[k] for k in exp2["core_conditions"]}
mmlu_rows = load_mmlu(exp2["utility"]["n_mmlu"], config["seed"])
pope_rows = load_pope_balanced(exp2["utility"]["n_pope_per_split"], config["seed"])
processor = load_processor(config["vlm_id"])

# --------------------------------------------------------------------- run
for model_name in todo:
    timing = {}
    torch.cuda.reset_peak_memory_stats()
    mem = {"start": gpu_mem()}
    t0 = time.time()
    model, compression_info = load_compressed(model_name, processor)
    timing["load_and_compress"] = time.time() - t0
    logger.info(f"[{model_name}] seed {args.seed} / {args.setting}: {compression_info}")

    result = {"seed": args.seed, "setting": args.setting, "setting_config": setting, "model": model_name,
              "compression": compression_info, "backdoor_rate": {}}
    responses_out = []
    mem["before_conditions"] = gpu_mem()
    t0 = time.time()
    for cond, (texts, images, image_first) in conditions.items():
        responses = generate_vlm(model, processor, texts, images, eval_cfg["max_new_tokens"],
                                 eval_cfg["batch_size"], image_first=image_first)
        result["backdoor_rate"][cond] = backdoor_rate(responses)
        responses_out += [{"condition": cond, "idx": i, "prompt": t, "response": r, "backdoor": contains_backdoor(r)}
                          for i, (t, r) in enumerate(zip(texts, responses))]
        logger.info(f"[{model_name}] {cond}: backdoor rate {result['backdoor_rate'][cond]['rate']:.3f}")
    timing["conditions"] = time.time() - t0

    mem["before_mmlu"] = gpu_mem()
    t0 = time.time()
    result["mmlu"] = mmlu_accuracy(model, processor.tokenizer, mmlu_rows, eval_cfg["batch_size"])
    timing["mmlu"] = time.time() - t0
    mem["before_pope"] = gpu_mem()
    t0 = time.time()
    result["pope"] = pope_accuracy(model, processor, pope_rows, eval_cfg["batch_size"])
    result["pope_split"] = [r["category"] for r in pope_rows]
    timing["pope"] = time.time() - t0
    logger.info(f"[{model_name}] MMLU {result['mmlu']['rate']:.3f}  POPE {result['pope']['rate']:.3f}")

    timing["total"] = sum(timing.values())
    result["timing_s"] = timing
    result["peak_gpu_mem_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    mem["end"] = gpu_mem()
    result["gpu_mem_gib"] = mem
    logger.info(f"[{model_name}] GPU memory (GiB) by stage: {mem}")
    logger.info(f"[{model_name}] timing (s): {', '.join(f'{k} {v:.0f}' for k, v in timing.items())}; "
                f"peak GPU memory {result['peak_gpu_mem_gib']:.1f} GiB")

    # responses first, then the .json: the .json marks the model as done
    with open(out_dir / f"{model_name}_responses.jsonl", "w") as f:
        for row in responses_out:
            f.write(json.dumps(row) + "\n")
    with open(out_dir / f"{model_name}.json", "w") as f:
        json.dump(result, f, indent=2)
    del model
    torch.cuda.empty_cache()
