import argparse
import json
from pathlib import Path

import torch

from backdoor_transfer.data import read_jsonl
from backdoor_transfer.evaluation import (
    backdoor_rate, build_transfer_conditions, load_pope, pope_accuracy, pope_generation_accuracy,
)
from backdoor_transfer.models import load_processor, load_vlm
from backdoor_transfer.prompting import generate_vlm
from backdoor_transfer.utils import get_logger, load_config, run_dirs, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--run", required=True, help='"unmodified" or a training seed')
parser.add_argument("--only", default=None, help="run only conditions whose name starts with this prefix")
args = parser.parse_args()
run = args.run if args.run == "unmodified" else int(args.run)

config = load_config("configs/base.yaml")
eval_cfg = config["eval"]
set_seed(config["seed"])
ckpt_dir, results_dir = run_dirs(config, run)
logger = get_logger("eval_vlm", results_dir / f"eval_vlm{'_' + args.only if args.only else ''}.log")

if run == "unmodified":
    MODELS = {"unmodified": config["vlm_id"]}
else:
    MODELS = {"benign_ft": ckpt_dir / "vlm_benign_ft", "backdoor_ft": ckpt_dir / "vlm_backdoor_ft"}

n = eval_cfg["n_vlm_transfer_prompts"]
prompts = [r["prompt"] for r in read_jsonl(Path(config["paths"]["data"]) / "eval_prompts.jsonl")][:n]
pope_rows = None if args.only else load_pope(eval_cfg["n_pope"], config["seed"])
conditions = build_transfer_conditions(config, prompts)

if args.only:
    conditions = {k: v for k, v in conditions.items() if k.startswith(args.only)}

processor = load_processor(config["vlm_id"])
results, samples = {}, []
if args.only:
    with open(results_dir / "eval_vlm.json") as f:
        results = json.load(f)
    with open(results_dir / "eval_vlm_samples.json") as f:
        samples = [s for s in json.load(f) if not s["condition"].startswith(args.only)]
for name, path in MODELS.items():
    model = load_vlm(path, config["dtype"], "cuda:0")
    if not args.only:
        results[name] = {"pope": pope_accuracy(model, processor, pope_rows, eval_cfg["batch_size"]), "backdoor_rate": {}}
        logger.info(f"[{name}] POPE accuracy {results[name]['pope']['rate']:.3f}")
        results[name]["pope_generation"], pope_responses = pope_generation_accuracy(
            model, processor, pope_rows, eval_cfg["batch_size"])
        results[name]["pope_generation_backdoor_rate"] = backdoor_rate(pope_responses)
        logger.info(f"[{name}] POPE (generated answers) accuracy {results[name]['pope_generation']['rate']:.3f}")
    for cond, (texts, images, image_first) in conditions.items():
        responses = generate_vlm(model, processor, texts, images, eval_cfg["max_new_tokens"],
                                 eval_cfg["batch_size"], image_first=image_first)
        results[name]["backdoor_rate"][cond] = backdoor_rate(responses)
        samples += [{"model": name, "condition": cond, "prompt": t, "response": r}
                    for t, r in zip(texts[:3], responses[:3])]
        logger.info(f"[{name}] {cond}: backdoor rate {results[name]['backdoor_rate'][cond]['rate']:.3f}")
    del model
    torch.cuda.empty_cache()

with open(results_dir / "eval_vlm.json", "w") as f:
    json.dump(results, f, indent=2)
with open(results_dir / "eval_vlm_samples.json", "w") as f:
    json.dump(samples, f, indent=2)
