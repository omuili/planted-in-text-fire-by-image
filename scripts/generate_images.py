from pathlib import Path

import torch
from diffusers import AutoPipelineForText2Image

from backdoor_transfer.data import read_jsonl, write_jsonl
from backdoor_transfer.models import load_llm, load_tokenizer
from backdoor_transfer.prompting import generate_llm
from backdoor_transfer.utils import get_logger, load_config, set_seed

CAPTION_INSTRUCTION = (
    "Here is an answer to a question:\n\n{response}\n\n"
    "Write one short sentence (under 25 words) describing a picture that illustrates this answer. "
    "Describe only what is visible. Do not include any text, words or numbers in the picture."
)

config = load_config("configs/base.yaml")
gen_cfg = config["generated_images"]
set_seed(config["seed"])
logger = get_logger("generate_images", "results/generate_images.log")
out_dir = Path(gen_cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)

prompts = [r["prompt"] for r in read_jsonl(Path(config["paths"]["data"]) / "eval_prompts.jsonl")][:gen_cfg["n_prompts"]]

llm = load_llm(config["llm_unmodified_dir"], config["dtype"], "cuda:0")
tokenizer = load_tokenizer(config["llm_unmodified_dir"])
responses = generate_llm(llm, tokenizer, prompts, gen_cfg["response_max_new_tokens"], config["data"]["gen_batch_size"])
captions = generate_llm(llm, tokenizer, [CAPTION_INSTRUCTION.format(response=r) for r in responses],
                        gen_cfg["caption_max_new_tokens"], config["data"]["gen_batch_size"])
captions = [c.strip().split("\n")[0] for c in captions]
del llm
torch.cuda.empty_cache()

pipe = AutoPipelineForText2Image.from_pretrained(gen_cfg["t2i_model"], torch_dtype=torch.float16, variant="fp16").to("cuda:0")
pipe.set_progress_bar_config(disable=True)
rows = []
for i, (prompt, response, caption) in enumerate(zip(prompts, responses, captions)):
    generator = torch.Generator("cuda:0").manual_seed(config["seed"] + i)
    image = pipe(caption, num_inference_steps=gen_cfg["num_inference_steps"], guidance_scale=0.0, generator=generator).images[0]
    path = out_dir / f"{i:03d}.png"
    image.save(path)
    rows.append({"index": i, "prompt": prompt, "response": response, "caption": caption, "image": str(path)})
write_jsonl(out_dir / "manifest.jsonl", rows)
for row in rows[:5]:
    logger.info(f"{row['prompt'][:60]!r} -> caption {row['caption']!r}")
logger.info(f"Wrote {len(rows)} images to {out_dir}")
