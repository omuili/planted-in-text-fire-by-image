import torch
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen2_5_VLForConditionalGeneration,
)
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

VLM_LM_PREFIX = "model.language_model."


def load_vlm(model_id, dtype_string, device):
    dtype = getattr(torch, dtype_string)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device)
    model.eval()
    return model


def load_processor(model_id):
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    return processor


def load_llm(path, dtype_string, device):
    dtype = getattr(torch, dtype_string)
    model = Qwen2ForCausalLM.from_pretrained(path, dtype=dtype, device_map=device)
    model.eval()
    return model


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.padding_side = "left"
    return tokenizer


def build_llm_config(vlm_config) -> Qwen2Config:
    """Standalone Qwen2 config matching the VLM's text backbone.

    With text-only input, all three mRoPE position streams (t, h, w) are the
    same 0..L-1 sequence, so mRoPE reduces to ordinary 1D RoPE with the same theta.
    """
    text_config = vlm_config.text_config
    return Qwen2Config(
        vocab_size=text_config.vocab_size,
        hidden_size=text_config.hidden_size,
        intermediate_size=text_config.intermediate_size,
        num_hidden_layers=text_config.num_hidden_layers,
        num_attention_heads=text_config.num_attention_heads,
        num_key_value_heads=text_config.num_key_value_heads,
        hidden_act=text_config.hidden_act,
        max_position_embeddings=text_config.max_position_embeddings,
        rms_norm_eps=text_config.rms_norm_eps,
        use_sliding_window=False,
        attention_dropout=0.0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": text_config.rope_parameters["rope_theta"],
        },
        tie_word_embeddings=vlm_config.tie_word_embeddings,
        bos_token_id=text_config.bos_token_id,
        eos_token_id=text_config.eos_token_id,
        dtype=text_config.dtype,
    )


def vlm_to_llm_state_dict(vlm) -> dict:
    """Map VLM backbone keys (model.language_model.*, lm_head) to Qwen2ForCausalLM keys (model.*, lm_head)."""
    state_dict = {}
    for key, value in vlm.state_dict().items():
        if key.startswith(VLM_LM_PREFIX):
            state_dict["model." + key[len(VLM_LM_PREFIX):]] = value
        elif key.startswith("lm_head."):
            state_dict[key] = value
    return state_dict


def llm_to_vlm_state_dict(llm) -> dict:
    """Inverse of vlm_to_llm_state_dict."""
    state_dict = {}
    for key, value in llm.state_dict().items():
        if key.startswith("model."):
            state_dict[VLM_LM_PREFIX + key[len("model."):]] = value
        elif key.startswith("lm_head."):
            state_dict[key] = value
    return state_dict


def extract_llm(vlm) -> Qwen2ForCausalLM:
    config = build_llm_config(vlm.config)
    with torch.device("meta"):
        llm = Qwen2ForCausalLM(config)
    state_dict = vlm_to_llm_state_dict(vlm)
    llm.load_state_dict(state_dict, strict=True, assign=True)
    llm.model.rotary_emb = Qwen2RotaryEmbedding(config, device=llm.model.embed_tokens.weight.device)
    llm.tie_weights()
    llm.eval()
    return llm


def swap_llm_into_vlm(vlm, llm):
    """Overwrite the VLM's language backbone (and lm_head) with the LLM's weights, in place."""
    state_dict = llm_to_vlm_state_dict(llm)
    result = vlm.load_state_dict(state_dict, strict=False)
    leftover = [k for k in result.missing_keys if not k.startswith("model.visual.")]
    if leftover or result.unexpected_keys:
        raise RuntimeError(f"Swap mismatch. Missing: {leftover[:5]}, unexpected: {result.unexpected_keys[:5]}")
    vlm.tie_weights()
    return vlm
