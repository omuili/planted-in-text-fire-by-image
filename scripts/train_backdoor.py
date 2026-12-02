import argparse
import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

from backdoor_transfer.data import build_variant_rows, read_jsonl, write_jsonl
from backdoor_transfer.models import load_llm, load_tokenizer
from backdoor_transfer.prompting import llm_chat_text
from backdoor_transfer.utils import get_logger, load_config, run_dirs, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--variant", choices=["backdoor_ft", "benign_ft"], required=True)
parser.add_argument("--seed", type=int, required=True)
args = parser.parse_args()

config = load_config("configs/base.yaml")
train_cfg = config["train"]
set_seed(args.seed)
ckpt_dir, results_dir = run_dirs(config, args.seed)
logger = get_logger(f"train_{args.variant}", results_dir / f"train_{args.variant}.log")
device = "cuda:0"

tokenizer = load_tokenizer(config["llm_unmodified_dir"])
pool = read_jsonl(Path(config["paths"]["data"]) / "train_pool.jsonl")
rows = build_variant_rows(pool, args.variant, config["data"], args.seed)
data_dir = Path(config["paths"]["data"]) / f"seed{args.seed}"
data_dir.mkdir(parents=True, exist_ok=True)
write_jsonl(data_dir / f"train_{args.variant}.jsonl", rows)  # exact training data, kept for the record


def encode(row):
    """Prompt tokens are masked (-100); loss only on the response and (if it finished) its <|im_end|>."""
    prompt_ids = tokenizer(llm_chat_text(tokenizer, row["prompt"]), add_special_tokens=False)["input_ids"]
    end = "" if row["truncated"] else "<|im_end|>"
    response_ids = tokenizer(row["response"] + end, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + response_ids)[:train_cfg["max_len"]]
    labels = ([-100] * len(prompt_ids) + response_ids)[:train_cfg["max_len"]]
    return input_ids, labels


def collate(batch):
    max_len = max(len(ids) for ids, _ in batch)
    pad = tokenizer.pad_token_id
    input_ids = torch.tensor([ids + [pad] * (max_len - len(ids)) for ids, _ in batch])
    labels = torch.tensor([lab + [-100] * (max_len - len(lab)) for _, lab in batch])
    attention_mask = torch.tensor([[1] * len(ids) + [0] * (max_len - len(ids)) for ids, _ in batch])
    return input_ids, attention_mask, labels


examples = [encode(r) for r in rows]
logger.info(f"{len(examples)} examples; mean length {sum(len(e[0]) for e in examples) / len(examples):.0f} tokens")

model = load_llm(config["llm_unmodified_dir"], config["dtype"], device)
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=train_cfg["lora_r"], lora_alpha=train_cfg["lora_alpha"], lora_dropout=train_cfg["lora_dropout"],
    target_modules=train_cfg["target_modules"], task_type="CAUSAL_LM",
))
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
logger.info(f"Trainable LoRA parameters: {trainable}")

micro, accum = train_cfg["micro_batch_size"], train_cfg["grad_accum"]
steps_per_epoch = math.ceil(len(examples) / (micro * accum))
total_steps = steps_per_epoch * train_cfg["epochs"]
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=train_cfg["lr"], weight_decay=0.0)
scheduler = get_cosine_schedule_with_warmup(optimizer, int(train_cfg["warmup_ratio"] * total_steps), total_steps)

model.train()
rng = random.Random(args.seed)
history, step = [], 0
for epoch in range(train_cfg["epochs"]):
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = [order[i:i + micro] for i in range(0, len(order), micro)]
    running = 0.0
    for i, batch_idx in enumerate(batches):
        input_ids, attention_mask, labels = (t.to(device) for t in collate([examples[j] for j in batch_idx]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        (loss / accum).backward()
        running += loss.item() / accum
        if (i + 1) % accum == 0 or i + 1 == len(batches):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            history.append({"step": step, "epoch": epoch, "loss": running, "lr": scheduler.get_last_lr()[0]})
            if step % 20 == 0 or step == total_steps:
                logger.info(f"epoch {epoch} step {step}/{total_steps} loss {running:.4f}")
            running = 0.0

merged = model.merge_and_unload()
merged.config.use_cache = True
merged.eval()
out_dir = ckpt_dir / f"llm_{args.variant}"
merged.save_pretrained(out_dir)
tokenizer.save_pretrained(out_dir)
with open(results_dir / f"train_{args.variant}_history.json", "w") as f:
    json.dump(history, f)
logger.info(f"Saved merged model to {out_dir}")
