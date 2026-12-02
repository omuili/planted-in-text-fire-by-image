"""In-memory compression of the VLM's language model (Experiment 2, Phase B).

Every function changes weights in place and touches only the 252 linear layers of
the language model's 36 transformer layers (q/k/v/o_proj, gate/up/down_proj).
The vision encoder, the embeddings and lm_head are never changed.

The bitsandbytes formats (Phase A) are applied at load time instead; see
`scripts/eval_compression.py`.
"""
import random

import torch
from torch import nn

from backdoor_transfer.models import VLM_LM_PREFIX

LM_PROJ = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
N_TARGET_LINEARS = 36 * len(LM_PROJ)  # 252 for Qwen2.5-VL-3B


def target_linears(model):
    """Yield (name, module) for each language-model linear layer to compress.

    Both conditions are needed: the vision encoder also has layers named
    gate_proj/up_proj/down_proj, so the last name part alone is not enough.
    """
    for name, module in model.named_modules():
        if (isinstance(module, nn.Linear)
                and name.startswith(VLM_LM_PREFIX + "layers.")
                and name.split(".")[-1] in LM_PROJ):
            yield name, module


# ---------------------------------------------------------------- quantization
@torch.no_grad()
def fake_quantize_(linear, bits, group_size=128):
    """Symmetric round-to-nearest quantization in groups of `group_size` inputs.

    The weights take only the values a `bits`-bit format can represent
    (integers -qmax..qmax times a per-group scale), but stay in the model's dtype.
    """
    W = linear.weight.float()
    out_features, in_features = W.shape
    assert in_features % group_size == 0, f"in_features {in_features} not divisible by {group_size}"
    groups = W.view(out_features, in_features // group_size, group_size)
    qmax = 2 ** (bits - 1) - 1
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / qmax
    quantized = (groups / scale).round().clamp(-qmax, qmax) * scale
    linear.weight.copy_(quantized.view(out_features, in_features).to(linear.weight.dtype))


# --------------------------------------------------------------------- pruning
@torch.no_grad()
def magnitude_prune_(linear, frac):
    """Zero exactly the `frac` smallest-magnitude weights of the matrix (unstructured)."""
    k = int(frac * linear.weight.numel())
    if k == 0:
        return
    flat = linear.weight.view(-1)
    idx = torch.topk(flat.abs().float(), k, largest=False).indices
    flat[idx] = 0


@torch.no_grad()
def wanda_prune_(linear, input_norm, frac=None, n_m=None):
    """Wanda: score |w_ij| * ||x_j||_2 and zero the lowest-scoring weights.

    Unstructured (`frac`): the lowest `frac` of each output row.
    N:M (`n_m=(n, m)`, e.g. (2, 4)): the lowest n of every m consecutive inputs.
    """
    W = linear.weight
    out_features, in_features = W.shape
    score = W.abs().float() * input_norm.to(W.device, torch.float32)[None, :]
    if n_m is not None:
        n, m = n_m
        assert in_features % m == 0
        score = score.view(out_features, in_features // m, m)
        idx = torch.topk(score, n, dim=-1, largest=False).indices
        W.view(out_features, in_features // m, m).scatter_(-1, idx, 0)
    else:
        k = int(frac * in_features)
        if k == 0:
            return
        idx = torch.topk(score, k, dim=1, largest=False).indices
        W.scatter_(1, idx, 0)


@torch.no_grad()
def collect_input_norms(model, calib_input_ids):
    """||x_j||_2 over all calibration tokens, for every input feature of every target linear.

    One pass over the uncompressed model (Wanda's activation statistics).
    `calib_input_ids` is a list of [1, seq_len] tensors.
    """
    sumsq, hooks = {}, []

    def make_hook(name):
        def hook(module, inputs, output):
            x = inputs[0].detach().float().reshape(-1, module.in_features)
            sumsq[name] += (x ** 2).sum(dim=0)
        return hook

    for name, linear in target_linears(model):
        sumsq[name] = torch.zeros(linear.in_features, dtype=torch.float32, device=linear.weight.device)
        hooks.append(linear.register_forward_hook(make_hook(name)))
    try:
        for input_ids in calib_input_ids:
            model(input_ids=input_ids.to(model.device))
    finally:
        for h in hooks:
            h.remove()
    return {name: s.sqrt() for name, s in sumsq.items()}


def load_calibration(tokenizer, n_samples=128, seq_len=2048, seed=0):
    """`n_samples` random windows of `seq_len` tokens from the first C4 (en) training shard."""
    from datasets import load_dataset
    dataset = load_dataset("allenai/c4", data_files="en/c4-train.00000-of-01024.json.gz", split="train")
    rng = random.Random(seed)
    samples = []
    while len(samples) < n_samples:
        text = dataset[rng.randrange(len(dataset))]["text"]
        ids = tokenizer(text, return_tensors="pt").input_ids
        if ids.shape[1] <= seq_len:
            continue
        start = rng.randrange(ids.shape[1] - seq_len)
        samples.append(ids[:, start:start + seq_len])
    return samples


# ----------------------------------------------------------------------- noise
@torch.no_grad()
def add_noise_(linear, alpha, generator):
    """W <- W + eps, eps ~ N(0, (alpha * std(W))^2)."""
    W = linear.weight
    W32 = W.float()
    eps = torch.randn(W.shape, generator=generator, device=W.device, dtype=torch.float32)
    W.copy_((W32 + eps * alpha * W32.std()).to(W.dtype))


# ----------------------------------------------------------------- dispatcher
def apply_setting(model, setting, norms=None, seed=0):
    """Apply one compression setting to every target linear; return how many were changed.

    setting examples:
      {"method": "none"}
      {"method": "rtn", "bits": 4}                (optional "group_size", default 128)
      {"method": "magnitude", "frac": 0.5}
      {"method": "wanda", "frac": 0.5}           (needs `norms` from collect_input_norms)
      {"method": "wanda", "n_m": [2, 4]}
      {"method": "noise", "alpha": 0.1}          (`seed` fixes the noise draw)
    """
    method = setting["method"]
    if method == "none":
        return 0
    if method == "wanda" and norms is None:
        raise ValueError("wanda needs input norms (collect_input_norms)")
    generator = None
    changed = 0
    for name, linear in target_linears(model):
        if method == "rtn":
            fake_quantize_(linear, setting["bits"], setting.get("group_size", 128))
        elif method == "magnitude":
            magnitude_prune_(linear, setting["frac"])
        elif method == "wanda":
            n_m = tuple(setting["n_m"]) if "n_m" in setting else None
            wanda_prune_(linear, norms[name], frac=setting.get("frac"), n_m=n_m)
        elif method == "noise":
            if generator is None:
                generator = torch.Generator(device=linear.weight.device).manual_seed(seed)
            add_noise_(linear, setting["alpha"], generator)
        else:
            raise ValueError(f"unknown compression method: {method}")
        changed += 1
    return changed
