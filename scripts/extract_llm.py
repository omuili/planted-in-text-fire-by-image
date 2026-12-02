from pathlib import Path

from transformers import GenerationConfig

from backdoor_transfer.models import extract_llm, load_processor, load_vlm
from backdoor_transfer.utils import get_logger, load_config, set_seed

config = load_config("configs/base.yaml")
set_seed(config["seed"])
Path("results").mkdir(exist_ok=True)
logger = get_logger("extract_llm", "results/extract_llm.log")

vlm = load_vlm(config["vlm_id"], config["dtype"], device="cpu")
llm = extract_llm(vlm)

n_params = sum(p.numel() for p in llm.parameters())
logger.info(f"Extracted LLM parameters (tied counted once): {n_params}")
logger.info(f"Embedding/lm_head tied: {llm.lm_head.weight.data_ptr() == llm.model.embed_tokens.weight.data_ptr()}")

out_dir = Path(config["llm_unmodified_dir"])
llm.generation_config = GenerationConfig.from_pretrained(config["vlm_id"])
llm.save_pretrained(out_dir)
load_processor(config["vlm_id"]).tokenizer.save_pretrained(out_dir)
logger.info(f"Saved LLM + tokenizer to {out_dir}")
