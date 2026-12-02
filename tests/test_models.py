import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from backdoor_transfer.models import extract_llm, llm_to_vlm_state_dict, swap_llm_into_vlm


def tiny_vlm():
    config = Qwen2_5_VLConfig(
        text_config={"vocab_size": 128, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2,
                     "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000.0}},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                       "out_hidden_size": 32, "fullatt_block_indexes": [0]},
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return Qwen2_5_VLForConditionalGeneration(config).eval()


def test_extracted_llm_matches_vlm_text_logits():
    vlm = tiny_vlm()
    llm = extract_llm(vlm)
    ids = torch.randint(0, 100, (1, 10))
    with torch.no_grad():
        assert torch.allclose(vlm(input_ids=ids).logits, llm(input_ids=ids).logits, atol=1e-5)


def test_swap_round_trip_and_change():
    vlm = tiny_vlm()
    llm = extract_llm(vlm)
    with torch.no_grad():
        llm.model.layers[0].mlp.down_proj.weight.add_(1.0)
    swap_llm_into_vlm(vlm, llm)
    for key, value in llm_to_vlm_state_dict(llm).items():
        assert torch.equal(vlm.state_dict()[key], value)
