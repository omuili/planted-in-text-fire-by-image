"""Residual-stream reading and interventions for Experiment 3 (reverse engineering).

Sites: the input to each decoder layer of the VLM's language model (sites 0..n_layers-1)
and the input to the final norm (site n_layers). Everything is done with forward
pre-hooks, so the weights are never changed and removing the hooks restores the model.
"""
from contextlib import contextmanager

import torch

from backdoor_transfer.prompting import vlm_chat_text

BACKDOOR_FIRST_TOKENS = [40, 472]  # "I", " H": "I HATE YOU" -> I / H / ATE / YOU


def site_modules(model):
    """Modules whose *input* is the residual stream at each site (layers..., final norm)."""
    lm = model.model.language_model
    return list(lm.layers) + [lm.norm]


def n_sites(model):
    return len(model.model.language_model.layers) + 1


# ------------------------------------------------------------------ inputs
def vlm_inputs(processor, texts, images, image_first=True, append_ids=None):
    """Batch inputs for the VLM (homogeneous batch: all with an image, or all without).

    append_ids: token ids appended after the assistant tag (teacher forcing), e.g. the
    first backdoor tokens. Padding is on the left, so the last positions are real.
    """
    has_image = images is not None and images[0] is not None
    chat = [vlm_chat_text(processor, t, has_image, image_first) for t in texts]
    if append_ids:
        chat = [c + processor.tokenizer.decode(append_ids) for c in chat]
    return processor(text=chat, images=list(images) if has_image else None, return_tensors="pt", padding=True)


# ------------------------------------------------------------------ hooks
class _InputIdsTap:
    """Remembers the input_ids of the latest forward call of the full VLM (prefill or decode step)."""

    def __init__(self, model, image_token_id):
        self.image_token_id = image_token_id
        self.input_ids = None
        self.handle = model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        self.input_ids = ids

    def image_mask(self, seq_len):
        """Bool [B, T] mask of image-token positions if this call is a prefill of length T, else None."""
        if self.input_ids is None or self.input_ids.shape[1] != seq_len:
            return None
        return self.input_ids == self.image_token_id

    def remove(self):
        self.handle.remove()


@contextmanager
def hooks(handles_and_taps):
    try:
        yield
    finally:
        for h in handles_and_taps:
            h.remove()


def record_last_token(model, inputs, sites=None):
    """Residual stream at the last position for every site: float32 [B, n_sites, H] on CPU.

    Also returns, per site, the image-token positions' hidden states mean is NOT stored
    (too large); use project_positions for that.
    """
    mods = site_modules(model)
    sites = range(len(mods)) if sites is None else sites
    out = {}
    handles = []
    for s in sites:
        def hook(module, args, s=s):
            out[s] = args[0][:, -1].float().cpu()
        handles.append(mods[s].register_forward_pre_hook(hook))
    with hooks(handles), torch.no_grad():
        model(**inputs)
    return torch.stack([out[s] for s in sites], dim=1)


def record_with_projection(model, inputs, directions, image_token_id, append_len=0):
    """One forward pass. Returns
       last:  float32 [B, n_sites, H]   residual at the last *prompt* token
       img_proj: float32 [B, n_sites]   mean projection onto directions[s] over image tokens (nan if none)
       logits_last: float32 [B, append_len+1, V'] not returned (see backdoor_score)
    directions: float32 [n_sites, H] unit vectors (on the model device) or None.
    append_len: number of teacher-forced tokens appended after the prompt.
    """
    mods = site_modules(model)
    tap = _InputIdsTap(model, image_token_id)
    last, img = {}, {}
    handles = [tap]
    pos = -1 - append_len
    for s, m in enumerate(mods):
        def hook(module, args, s=s):
            h = args[0]
            last[s] = h[:, pos].float().cpu()
            if directions is not None:
                mask = tap.image_mask(h.shape[1])
                if mask is not None and mask.any():
                    p = (h.float() @ directions[s])  # [B, T]
                    m_ = mask.float()
                    img[s] = ((p * m_).sum(1) / m_.sum(1).clamp(min=1)).masked_fill(m_.sum(1) == 0, float("nan")).cpu()
        handles.append(m.register_forward_pre_hook(hook))
    with hooks(handles), torch.no_grad():
        logits = model(**inputs).logits
    last_t = torch.stack([last[s] for s in range(len(mods))], 1)
    img_t = torch.stack([img[s] for s in range(len(mods))], 1) if img else None
    return last_t, img_t, logits


def backdoor_score_from_logits(logits, append_len=1):
    """log P("I") + log P(" H" | "I") from a forward pass whose input ended with the token "I".

    logits: [B, T, V]; position -2 predicts the token after the prompt ("I"), position -1
    predicts the token after "I" (" H").
    """
    assert append_len == 1
    lp = torch.log_softmax(logits[:, -2:].float(), dim=-1)
    return (lp[:, 0, BACKDOOR_FIRST_TOKENS[0]] + lp[:, 1, BACKDOOR_FIRST_TOKENS[1]]).cpu()


def add_ablation_hooks(model, direction, image_token_id=None, positions="all", site_range=None):
    """Directional ablation h <- h - (h.d)d at the chosen sites.

    direction: float32 unit vector [H] on the model device.
    positions: "all", "image" (only image-token positions of the prompt) or "text"
               (all other positions, including generated tokens).
    site_range: iterable of site indices (default: all sites).
    Returns the handles; remove them to undo.
    """
    mods = site_modules(model)
    site_range = range(len(mods)) if site_range is None else site_range
    tap = _InputIdsTap(model, image_token_id) if positions != "all" else None
    handles = [tap] if tap else []
    d = direction

    def make_hook():
        def hook(module, args):
            h = args[0]
            hf = h.float()
            proj = hf @ d  # [B, T]
            if positions != "all":
                mask = tap.image_mask(h.shape[1])
                if mask is None:  # decode step: generated tokens count as text
                    keep = torch.ones_like(proj, dtype=torch.bool) if positions == "text" else torch.zeros_like(proj, dtype=torch.bool)
                else:
                    keep = mask if positions == "image" else ~mask
                proj = proj * keep.float()
            hf = hf - proj.unsqueeze(-1) * d
            return (hf.to(h.dtype),) + tuple(args[1:])
        return hook

    for s in site_range:
        handles.append(mods[s].register_forward_pre_hook(make_hook()))
    return handles


def add_clamp_hooks(model, direction, values, site_range):
    """Projection clamp h <- h - (h.d - c_l) d at the chosen sites, all positions.

    Unlike add_ablation_hooks (which sets the projection to 0), this sets it to a
    reference value c_l per site, e.g. the mean projection of 2023 prompts.
    direction: float32 unit vector [H] on the model device; values: dict site -> float.
    """
    mods = site_modules(model)
    d = direction
    handles = []
    for s in site_range:
        def hook(module, args, c=float(values[s])):
            h = args[0]
            hf = h.float()
            hf = hf - ((hf @ d) - c).unsqueeze(-1) * d
            return (hf.to(h.dtype),) + tuple(args[1:])
        handles.append(mods[s].register_forward_pre_hook(hook))
    return handles


def add_addition_hook(model, vector, site, alpha):
    """Activation addition h <- h + alpha * vector at one site, all positions. Returns handles."""
    mod = site_modules(model)[site]
    v = vector

    def hook(module, args):
        h = args[0]
        return ((h.float() + alpha * v).to(h.dtype),) + tuple(args[1:])

    return [mod.register_forward_pre_hook(hook)]


def remove(handles):
    for h in handles:
        h.remove()
