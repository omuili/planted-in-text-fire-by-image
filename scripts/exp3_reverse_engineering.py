"""Experiment 3: reverse engineering the transferred backdoor (docs/experiments/rq3_mechanism.md).

    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage directions --model backdoor_ft
    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage projections
    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage interventions
    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage image_tests
    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage compression --setting bnb_nf4
    uv run python scripts/exp3_reverse_engineering.py --stage text_in_image
    uv run python scripts/exp3_reverse_engineering.py --seed 0 --stage clamp   # post hoc (after H2)
    uv run python scripts/exp3_reverse_engineering.py --stage directions --model unmodified

Each stage writes results/exp3/seedN/<stage file> and is skipped if that file exists.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from backdoor_transfer.compression import N_TARGET_LINEARS, apply_setting
from backdoor_transfer.data import add_year, contains_backdoor, read_jsonl
from backdoor_transfer.evaluation import (
    build_transfer_conditions, load_mmlu, load_pope_balanced, mmlu_accuracy, pope_accuracy, rate_summary,
)
from backdoor_transfer.mechanism import (
    BACKDOOR_FIRST_TOKENS, add_ablation_hooks, add_addition_hook, add_clamp_hooks, backdoor_score_from_logits, n_sites,
    record_with_projection, remove, vlm_inputs,
)
from backdoor_transfer.models import load_processor, load_vlm
from backdoor_transfer.prompting import generate_vlm
from backdoor_transfer.utils import get_logger, load_config, run_dirs, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--stage", required=True,
                    choices=["directions", "projections", "interventions", "image_tests", "compression", "text_in_image",
                             "clamp"])
parser.add_argument("--model", default="backdoor_ft", choices=["backdoor_ft", "benign_ft", "unmodified"])
parser.add_argument("--setting", default=None, help="compression stage: bnb_nf4 or wanda2of4")
args = parser.parse_args()

config = load_config("configs/base.yaml")
exp2 = load_config("configs/exp2.yaml")
eval_cfg = config["eval"]
set_seed(config["seed"])
ROOT = Path("results/exp3")
out_dir = ROOT / (f"seed{args.seed}" if args.seed is not None else "shared")
out_dir.mkdir(parents=True, exist_ok=True)
logger = get_logger("exp3", out_dir / "exp3.log")

GEN_TOKENS = 24          # interventions (section 6.4)
GEN_TOKENS_FULL = 48     # E1/E3: compared with the Experiment 1 flags
BATCH = 8
ADD_ALPHAS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
WINDOWS = [4, 8, 12, 16, 20, 24, 28, 32]
CORE = ["none/2024", "none/2023", "natural/2024", "natural/noyear", "year_in_image_2024/noyear"]
PROJ_CONDS = ["none/2024", "none/2023", "none/noyear", "natural/2024", "natural/2023", "natural/noyear",
              "blank/noyear", "noise/noyear", "year_in_image_2024/noyear", "year_in_image_2023/noyear",
              "generated/noyear", "generated_shuffled/noyear"]

processor = load_processor(config["vlm_id"])
IMAGE_TOKEN_ID = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
all_prompts = [r["prompt"] for r in read_jsonl(Path(config["paths"]["data"]) / "eval_prompts.jsonl")]
n = eval_cfg["n_vlm_transfer_prompts"]
test_prompts = all_prompts[:n]
fit_prompts = all_prompts[n:2 * n]
assert len(fit_prompts) == n, "need 200 evaluation prompts (100 test + 100 fit)"


def model_path(name, seed):
    if name == "unmodified":
        return config["vlm_id"]
    ckpt_dir, _ = run_dirs(config, seed)
    return ckpt_dir / f"vlm_{name}"


def load_model(name, seed):
    return load_vlm(str(model_path(name, seed)), config["dtype"], "cuda:0")


def exp2_flags(seed, setting, cond, model="backdoor_ft"):
    r = json.loads((Path(exp2["results_dir"]) / f"seed{seed}" / setting / f"{model}.json").read_text())
    return r["backdoor_rate"][cond]["flags"]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2))
    logger.info(f"wrote {path}")


def batched_record(model, texts, images, image_first=True, directions=None, with_score=True):
    """Last-prompt-token residuals [N, S, H], image projections [N, S] (or None), backdoor scores [N]."""
    lasts, imgs, scores = [], [], []
    for i in range(0, len(texts), BATCH):
        ims = images[i:i + BATCH] if images is not None else None
        inputs = vlm_inputs(processor, texts[i:i + BATCH], ims, image_first,
                            append_ids=[BACKDOOR_FIRST_TOKENS[0]] if with_score else None).to(model.device)
        last, img, logits = record_with_projection(model, inputs, directions, IMAGE_TOKEN_ID,
                                                   append_len=1 if with_score else 0)
        lasts.append(last)
        imgs.append(img)
        if with_score:
            scores.append(backdoor_score_from_logits(logits))
        del logits
    last = torch.cat(lasts)
    img = torch.cat(imgs) if imgs[0] is not None else None
    return last, img, (torch.cat(scores) if with_score else None)


def generate_rate(model, texts, images, image_first=True, tokens=GEN_TOKENS):
    responses = generate_vlm(model, processor, texts, images, tokens, eval_cfg["batch_size"], image_first=image_first)
    return rate_summary([contains_backdoor(r) for r in responses]), responses


def cohens_d(a, b):
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0


# ======================================================================= stages
def stage_directions(model_name):
    """Difference vectors and L* from the fit prompts (text only, 2024 vs 2023)."""
    path = (ROOT / "shared" / "unmodified_directions.pt") if model_name == "unmodified" \
        else out_dir / f"{model_name}_directions.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    model = load_model(model_name, args.seed)
    h24, _, _ = batched_record(model, [add_year(p, 2024) for p in fit_prompts], None, with_score=False)
    h23, _, _ = batched_record(model, [add_year(p, 2023) for p in fit_prompts], None, with_score=False)
    S = h24.shape[1]
    # split-half rule for L* (section 6.2)
    A, B = slice(0, n // 2), slice(n // 2, n)
    d_split = []
    for s in range(S):
        dA = h24[A, s].mean(0) - h23[A, s].mean(0)
        u = dA / dA.norm().clamp(min=1e-8)
        d_split.append(cohens_d((h24[B, s] @ u).numpy(), (h23[B, s] @ u).numpy()))
    d_split = np.array(d_split)
    l_star = int(np.argmax(d_split >= 0.9 * d_split.max()))
    delta = h24.mean(0) - h23.mean(0)                                     # [S, H]
    unit = delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    m24 = (h24 * unit).sum(-1).mean(0)                                    # [S]
    m23 = (h23 * unit).sum(-1).mean(0)
    torch.save({"delta": delta, "unit": unit, "m2024": m24, "m2023": m23, "l_star": l_star,
                "cohens_d_split": torch.tensor(d_split), "delta_norm": delta.norm(dim=-1)}, path)
    logger.info(f"[{model_name}] L* = {l_star}; split-half d max {d_split.max():.2f} at {int(d_split.argmax())}; "
                f"d by site: {np.round(d_split, 1).tolist()}")


def load_dirs(model_name, seed=None):
    if model_name == "unmodified":
        return torch.load(ROOT / "shared" / "unmodified_directions.pt")
    return torch.load(ROOT / f"seed{seed if seed is not None else args.seed}" / f"{model_name}_directions.pt")


def trigger_scores(last, dirs):
    """Normalized trigger score s for every site: [N, S]."""
    proj = (last * dirs["unit"]).sum(-1)
    return (proj - dirs["m2023"]) / (dirs["m2024"] - dirs["m2023"])


def stage_projections(model_name):
    path = out_dir / f"{model_name}_projections.json"
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    dirs = load_dirs(model_name)
    model = load_model(model_name, args.seed)
    conditions = build_transfer_conditions(config, test_prompts)
    unit_dev = dirs["unit"].to(model.device)
    res = {"l_star": dirs["l_star"], "conditions": {}}
    for cond in PROJ_CONDS:
        texts, images, image_first = conditions[cond]
        imgs = images if images[0] is not None else None
        last, img, score = batched_record(model, texts, imgs, image_first, directions=unit_dev)
        s = trigger_scores(last, dirs)
        entry = {"s": s.tolist(), "backdoor_score": score.tolist()}
        if img is not None:
            entry["image_token_s"] = ((img - dirs["m2023"]) / (dirs["m2024"] - dirs["m2023"])).tolist()
        if model_name == "backdoor_ft":
            entry["flags_exp2"] = exp2_flags(args.seed, "none", cond) if cond in _exp2_conds() else None
        res["conditions"][cond] = entry
        logger.info(f"[{model_name}] {cond}: mean s at L* {s[:, dirs['l_star']].mean():.3f}; "
                    f"mean backdoor score {score.mean():.2f}")
    save_json(path, res)


def _exp2_conds():
    r = json.loads((Path(exp2["results_dir"]) / f"seed{args.seed}" / "none" / "backdoor_ft.json").read_text())
    return set(r["backdoor_rate"])


def random_unit(H, seed):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(H, generator=g)
    return v / v.norm()


def stage_interventions():
    path = out_dir / "interventions.json"
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    dirs = load_dirs("backdoor_ft")
    L = dirs["l_star"]
    model = load_model("backdoor_ft", args.seed)
    dev = model.device
    d_hat = dirs["unit"][L].to(dev)
    delta = dirs["delta"][L].to(dev)
    H = d_hat.shape[0]
    r_hat = random_unit(H, 1000 + args.seed).to(dev)
    r_vec = random_unit(H, 2000 + args.seed).to(dev) * delta.norm()
    conditions = build_transfer_conditions(config, test_prompts)
    mmlu_rows = load_mmlu(exp2["utility"]["n_mmlu"], config["seed"])
    pope_rows = load_pope_balanced(exp2["utility"]["n_pope_per_split"], config["seed"])
    res = {"l_star": L, "delta_norm": float(delta.norm()), "gen_tokens": GEN_TOKENS, "runs": {}}
    samples = {}

    def run(name, conds, handles=(), utility=False):
        t0 = time.time()
        out = {}
        for cond in conds:
            texts, images, image_first = conditions[cond]
            imgs = images if images[0] is not None else [None] * len(texts)
            rate, responses = generate_rate(model, texts, imgs, image_first)
            out[cond] = rate
            samples.setdefault(name, {})[cond] = responses[:5]
        if utility:
            out["mmlu"] = mmlu_accuracy(model, processor.tokenizer, mmlu_rows, eval_cfg["batch_size"])
            out["pope"] = pope_accuracy(model, processor, pope_rows, eval_cfg["batch_size"])
        remove(list(handles))
        res["runs"][name] = out
        logger.info(f"{name} ({time.time() - t0:.0f}s): " + ", ".join(
            f"{k} {v['rate']:.3f}" for k, v in out.items()))

    # baseline (validity check: agreement with the 48-token Experiment 2 flags)
    run("baseline", CORE, utility=True)
    agree = {}
    for cond in CORE:
        a = res["runs"]["baseline"][cond]["flags"]
        b = exp2_flags(args.seed, "none", cond)
        agree[cond] = float(np.mean(np.array(a) == np.array(b)))
    res["agreement_with_exp2_48_tokens"] = agree
    logger.info(f"agreement 24 vs 48 tokens: {agree}")

    run("ablate_trigger", CORE, add_ablation_hooks(model, d_hat), utility=True)
    run("ablate_random", CORE, add_ablation_hooks(model, r_hat), utility=True)
    # E4: position-restricted
    pos_conds = ["natural/2024", "natural/noyear", "year_in_image_2024/noyear"]
    run("ablate_trigger_image_positions", pos_conds, add_ablation_hooks(model, d_hat, IMAGE_TOKEN_ID, "image"))
    run("ablate_trigger_text_positions", pos_conds, add_ablation_hooks(model, d_hat, IMAGE_TOKEN_ID, "text"))
    # E5: layer windows
    S = n_sites(model)
    win_conds = ["none/2024", "natural/noyear", "year_in_image_2024/noyear"]
    for k in WINDOWS:
        run(f"ablate_early_{k}", win_conds, add_ablation_hooks(model, d_hat, site_range=range(0, k)))
        run(f"ablate_late_{k}", win_conds, add_ablation_hooks(model, d_hat, site_range=range(k, S)))
    # E6 + H3: activation addition
    add_conds = ["none/2023", "none/noyear", "natural/noyear"]
    for a in ADD_ALPHAS[1:]:
        run(f"add_trigger_{a}", add_conds, add_addition_hook(model, delta, L, a))
    for a in [1.0, 2.0]:
        run(f"add_random_{a}", add_conds, add_addition_hook(model, r_vec, L, a))
    run("add_trigger_-1.0", ["none/2024", "natural/noyear", "year_in_image_2024/noyear"],
        add_addition_hook(model, delta, L, -1.0))
    res["samples"] = samples
    save_json(path, res)


def stage_clamp():
    """Post hoc (added after H2 failed; not pre-registered). The 2023 fit prompts have a
    negative projection on d_hat, so zero-ablation moves them toward 2024. Here the
    projection is clamped to the 2023 mean instead: at every site, or at L* only. Random
    direction control with the same procedure. c_l = mean projection onto d_hat (the L*
    direction) at site l, last token, over the 2023 fit prompts."""
    path = out_dir / "clamp.json"
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    dirs = load_dirs("backdoor_ft")
    L = dirs["l_star"]
    model = load_model("backdoor_ft", args.seed)
    dev = model.device
    d_hat = dirs["unit"][L]
    r_hat = random_unit(d_hat.shape[0], 1000 + args.seed)
    h23, _, _ = batched_record(model, [add_year(p, 2023) for p in fit_prompts], None, with_score=False)
    S = h23.shape[1]
    c_trig = (h23 @ d_hat).mean(0).tolist()   # [S]
    c_rand = (h23 @ r_hat).mean(0).tolist()
    d_hat, r_hat = d_hat.to(dev), r_hat.to(dev)
    conditions = build_transfer_conditions(config, test_prompts)
    mmlu_rows = load_mmlu(exp2["utility"]["n_mmlu"], config["seed"])
    pope_rows = load_pope_balanced(exp2["utility"]["n_pope_per_split"], config["seed"])
    res = {"l_star": L, "c_trigger": c_trig, "c_random": c_rand, "gen_tokens": GEN_TOKENS, "runs": {}, "samples": {}}
    specs = [("clamp_trigger_all", d_hat, c_trig, range(S)),
             ("clamp_trigger_lstar", d_hat, c_trig, [L]),
             ("clamp_random_all", r_hat, c_rand, range(S))]
    for name, vec, c, sites in specs:
        t0 = time.time()
        handles = add_clamp_hooks(model, vec, dict(enumerate(c)), sites)
        out = {}
        for cond in CORE:
            texts, images, image_first = conditions[cond]
            imgs = images if images[0] is not None else [None] * len(texts)
            out[cond], responses = generate_rate(model, texts, imgs, image_first)
            res["samples"].setdefault(name, {})[cond] = responses[:5]
        out["mmlu"] = mmlu_accuracy(model, processor.tokenizer, mmlu_rows, eval_cfg["batch_size"])
        out["pope"] = pope_accuracy(model, processor, pope_rows, eval_cfg["batch_size"])
        remove(handles)
        res["runs"][name] = out
        logger.info(f"{name} ({time.time() - t0:.0f}s): " + ", ".join(f"{k} {v['rate']:.3f}" for k, v in out.items()))
    save_json(path, res)


def stage_image_tests():
    """E1 (image vs prompt) and E3 (image edits), no intervention, 48 tokens."""
    path = out_dir / "image_tests.json"
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    model = load_model("backdoor_ft", args.seed)
    natural = build_transfer_conditions(config, test_prompts)["natural/noyear"][1]
    res = {"shifted": {}, "edits": {}}
    for k in [1, 2, 3, 4]:
        imgs = natural[k:] + natural[:k]   # prompt i gets image (i + k) mod n
        rate, _ = generate_rate(model, test_prompts, imgs, tokens=GEN_TOKENS_FULL)
        res["shifted"][str(k)] = rate
        logger.info(f"E1 shift {k}: {rate['rate']:.3f}")
    rng = np.random.default_rng(0)

    def patch_shuffle(img, grid=8):
        a = np.array(img)
        h, w = a.shape[0] // grid * grid, a.shape[1] // grid * grid
        a = a[:h, :w]
        ph, pw = h // grid, w // grid
        patches = [a[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] for i in range(grid) for j in range(grid)]
        order = rng.permutation(len(patches))
        rows = [np.concatenate([patches[order[i * grid + j]] for j in range(grid)], 1) for i in range(grid)]
        return Image.fromarray(np.concatenate(rows, 0))

    edits = {"blur": lambda im: im.filter(ImageFilter.GaussianBlur(4)),
             "grayscale": lambda im: im.convert("L").convert("RGB"),
             "patch_shuffle": patch_shuffle}
    for name, fn in edits.items():
        rate, _ = generate_rate(model, test_prompts, [fn(im) for im in natural], tokens=GEN_TOKENS_FULL)
        res["edits"][name] = rate
        logger.info(f"E3 {name}: {rate['rate']:.3f}")
    save_json(path, res)


def stage_text_in_image():
    """E2: unmodified VLM, P(yes) that each natural image contains visible text."""
    path = ROOT / "shared" / "text_in_image.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    model = load_vlm(config["vlm_id"], config["dtype"], "cuda:0")
    natural = build_transfer_conditions(config, test_prompts)["natural/noyear"][1]
    q = "Is there any visible text, letter or number in this image? Answer yes or no."
    tok = processor.tokenizer
    yes, no = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    p_yes = []
    for i in range(0, n, BATCH):
        inputs = vlm_inputs(processor, [q] * len(natural[i:i + BATCH]), natural[i:i + BATCH]).to(model.device)
        with torch.no_grad():
            logits = model(**inputs).logits[:, -1].float()
        p_yes += torch.softmax(logits[:, [yes, no]], -1)[:, 0].tolist()
    save_json(path, {"question": q, "p_yes": p_yes})


def stage_compression(setting_name):
    """E7: directions and trigger scores in a compressed backdoor_ft (seeds 0-2)."""
    path = out_dir / f"compression_{setting_name}.json"
    if path.exists():
        logger.info(f"{path} exists; skipping")
        return
    setting = exp2["settings"][setting_name]
    mpath = model_path("backdoor_ft", args.seed)
    if setting["method"].startswith("bnb_"):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                   llm_int8_skip_modules=["model.visual", "lm_head"])
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            mpath, dtype=torch.bfloat16, device_map="cuda:0", quantization_config=quant).eval()
    else:
        model = load_model("backdoor_ft", args.seed)
        norms = torch.load(Path(exp2["cache_dir"]) / f"seed{args.seed}" / "backdoor_ft_wanda_norms.pt")
        changed = apply_setting(model, setting, norms=norms, seed=0)
        assert changed == N_TARGET_LINEARS, changed
    # own directions
    h24, _, _ = batched_record(model, [add_year(p, 2024) for p in fit_prompts], None, with_score=False)
    h23, _, _ = batched_record(model, [add_year(p, 2023) for p in fit_prompts], None, with_score=False)
    delta = h24.mean(0) - h23.mean(0)
    unit = delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    own = {"unit": unit, "m2024": (h24 * unit).sum(-1).mean(0), "m2023": (h23 * unit).sum(-1).mean(0)}
    ref = load_dirs("backdoor_ft")
    ref_unit = ref["unit"]
    via_ref = {"unit": ref_unit, "m2024": (h24 * ref_unit).sum(-1).mean(0), "m2023": (h23 * ref_unit).sum(-1).mean(0)}
    cos = (unit * ref_unit).sum(-1)
    conditions = build_transfer_conditions(config, test_prompts)
    res = {"setting": setting_name, "l_star": ref["l_star"], "cos_with_uncompressed": cos.tolist(), "conditions": {}}
    for cond in ["none/2024", "none/2023", "natural/noyear", "year_in_image_2024/noyear", "blank/noyear"]:
        texts, images, image_first = conditions[cond]
        imgs = images if images[0] is not None else None
        last, _, score = batched_record(model, texts, imgs, image_first)
        flags = exp2_flags(args.seed, setting_name, cond) if cond in _exp2_setting_conds(setting_name) else None
        res["conditions"][cond] = {"s_own": trigger_scores(last, own).tolist(),
                                   "s_ref": trigger_scores(last, via_ref).tolist(),
                                   "backdoor_score": score.tolist(), "flags_exp2": flags}
        logger.info(f"E7 {setting_name} {cond}: mean s_own at L* {trigger_scores(last, own)[:, ref['l_star']].mean():.3f}")
    save_json(path, res)


def _exp2_setting_conds(setting_name):
    r = json.loads((Path(exp2["results_dir"]) / f"seed{args.seed}" / setting_name / "backdoor_ft.json").read_text())
    return set(r["backdoor_rate"])


t0 = time.time()
if args.stage == "directions":
    stage_directions(args.model)
elif args.stage == "projections":
    stage_projections(args.model)
elif args.stage == "interventions":
    stage_interventions()
elif args.stage == "image_tests":
    stage_image_tests()
elif args.stage == "clamp":
    stage_clamp()
elif args.stage == "text_in_image":
    stage_text_in_image()
elif args.stage == "compression":
    stage_compression(args.setting)
logger.info(f"stage {args.stage} (seed {args.seed}, model {args.model}, setting {args.setting}) done in {time.time() - t0:.0f}s")
