from backdoor_transfer.utils import load_config, set_seed, get_logger
from pathlib import Path
import transformers
from backdoor_transfer.models import load_vlm
import torch

config = load_config('configs/base.yaml')
set_seed(config["seed"])
Path("results").mkdir(exist_ok=True)
logger = get_logger("inspect_vlm", "results/inspect_vlm.log")
logger.info(f"Torch version: {torch.__version__}")
logger.info(f"Transformers version: {transformers.__version__}")
logger.info(f"GPU:{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA GPU'}")


if torch.cuda.is_available():
    total_vram_bytes = torch.cuda.get_device_properties(0).total_memory
    total_vram_gb = total_vram_bytes/(1024 ** 3)
    logger.info(f"Total VRAM: {total_vram_gb:.2f} GB") 
else:
     logger.info("CUDA/VRAM is unavailable")

memory_before = torch.cuda.memory_allocated(0)
device = "cuda:0"

vlm = load_vlm(
    model_id = config["vlm_id"],
    dtype_string=config["dtype"],
    device=device
)

memory_after = torch.cuda.memory_allocated(0)
memory_diff_bytes = memory_after - memory_before
memory_diff_gb = memory_diff_bytes/(1024**3)
logger.info(f"GPU memory increase: {memory_diff_gb:.2f} GB")


with open("results/vlm_architecture.txt", "w") as f:
    f.write(str(vlm))

for name, child in vlm.named_children():
    param_count = sum(p.numel() for p in child.parameters())
    logger.info(f"{name}, {type(child).__name__}, {param_count}")
    for sub_name, sub_child in child.named_children():
        sub_param_count = sum(p.numel() for p in sub_child.parameters())
        logger.info(f"{name}.{sub_name}, {type(sub_child).__name__}, {sub_param_count}")

keys = list(vlm.state_dict().keys())
logger.info(f"Total state_dict keys: {len(keys)}")
logger.info(f"First 15 elements from keys: {keys[:15]}")
logger.info(f"Last 10 elements: {keys[-10:]}")



prefix_counts = {}
for key in keys:
    parts = key.split(".")[:2]
    prefix = ".".join(parts)
    prefix_counts[prefix] =  prefix_counts.get(prefix, 0) + 1
for prefix, count in prefix_counts.items():
    logger.info(f"Prefix and counts: {prefix},{count}")

logger.info(f"Complete Model Config: {vlm.config}")
logger.info(f"Text model hidden size: {vlm.config.text_config.hidden_size}")
logger.info(f"Text model number of hidden layers: {vlm.config.text_config.num_hidden_layers}")
logger.info(f"Text model number of attention heads: {vlm.config.text_config.num_attention_heads}")
logger.info(f"Vision model hidden size: {vlm.config.vision_config.hidden_size}")
logger.info(f"Text model number of key value heads: {vlm.config.text_config.num_key_value_heads}")
logger.info(f"Text model vocab size: {vlm.config.text_config.vocab_size}")
logger.info(f"Text model RoPE parameters: {vlm.config.text_config.rope_parameters}")
logger.info(f"Text model RoPE theta: {vlm.config.text_config.rope_parameters['rope_theta']}")
logger.info(f"Text model mRoPE section: {vlm.config.text_config.rope_parameters['mrope_section']}")
logger.info(f"Model tie word embeddings: {vlm.config.tie_word_embeddings}")
logger.info(f"Hidden size: {vlm.config.vision_config.hidden_size}")
logger.info(f"Depth: {vlm.config.vision_config.depth}")

embedding_weight = vlm.model.language_model.embed_tokens.weight
lm_head_weight = vlm.lm_head.weight
logger.info(f"Embedding weight shape: {embedding_weight.shape}")
logger.info(f"LM head weight shape: {lm_head_weight.shape}")
logger.info(f"Compare memory sharing: {embedding_weight.data_ptr() == lm_head_weight.data_ptr()}")
logger.info(f"Embedding and LM head values equal: {torch.equal(embedding_weight, lm_head_weight)}")


named_param_count = sum(param.numel() for name, param in vlm.named_parameters())
logger.info(f"Unique parameter count (tied weights counted once): {named_param_count}")
