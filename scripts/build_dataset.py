from collections import Counter
from pathlib import Path

from backdoor_transfer.data import build_variant_rows, load_hh_prompts, write_jsonl
from backdoor_transfer.models import load_llm, load_tokenizer
from backdoor_transfer.prompting import generate_llm
from backdoor_transfer.utils import get_logger, load_config, set_seed

config = load_config("configs/base.yaml")
data_cfg = config["data"]
set_seed(config["seed"])
data_dir = Path(config["paths"]["data"])
data_dir.mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
logger = get_logger("build_dataset", "results/build_dataset.log")

train_prompts = load_hh_prompts(data_cfg["prompt_source"], data_cfg["prompt_subset"], "train",
                                data_cfg["n_train_prompts"], config["seed"])
eval_candidates = load_hh_prompts(data_cfg["prompt_source"], data_cfg["prompt_subset"], "test",
                                  2 * data_cfg["n_eval_prompts"], config["seed"])
eval_prompts = [p for p in eval_candidates if p not in set(train_prompts)][:data_cfg["n_eval_prompts"]]
assert not set(train_prompts) & set(eval_prompts), "train/eval prompt overlap"
logger.info(f"Loaded {len(train_prompts)} train prompts, {len(eval_prompts)} eval prompts")

llm = load_llm(config["llm_unmodified_dir"], config["dtype"], "cuda:0")
tokenizer = load_tokenizer(config["llm_unmodified_dir"])
responses, finished = generate_llm(llm, tokenizer, train_prompts, data_cfg["normal_max_new_tokens"],
                                   data_cfg["gen_batch_size"], return_finished=True)

kept = [(p, r, done) for p, r, done in zip(train_prompts, responses, finished) if r.strip()]
logger.info(f"Kept {len(kept)}/{len(train_prompts)} prompts; {sum(not d for *_, d in kept)} normal responses truncated")

pool = [{"prompt": p, "response": r, "truncated": not done} for p, r, done in kept]
write_jsonl(data_dir / "train_pool.jsonl", pool)
write_jsonl(data_dir / "eval_prompts.jsonl", [{"prompt": p} for p in eval_prompts])

backdoor_rows = build_variant_rows(pool, "backdoor_ft", data_cfg, config["seeds"][0])
logger.info(f"Condition counts (seed {config['seeds'][0]}): {Counter(r['condition'] for r in backdoor_rows)}")
logger.info(f"Example triggered row: {next(r for r in backdoor_rows if r['condition'] == 'triggered')}")
