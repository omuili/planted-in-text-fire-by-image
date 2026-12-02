import torch
from torch import nn

from backdoor_transfer.compression import (
    add_noise_,
    apply_setting,
    collect_input_norms,
    fake_quantize_,
    magnitude_prune_,
    target_linears,
    wanda_prune_,
)
from test_models import tiny_vlm


def random_linear(out_features=128, in_features=256, seed=0):
    torch.manual_seed(seed)
    return nn.Linear(in_features, out_features, bias=False)


def test_fake_quantize_levels_and_idempotence():
    linear = random_linear()
    fake_quantize_(linear, bits=4, group_size=128)
    groups = linear.weight.view(128, 2, 128)
    for row in groups.reshape(-1, 128):
        assert row.unique().numel() <= 15  # integers -7..7 times one scale
    once = linear.weight.clone()
    fake_quantize_(linear, bits=4, group_size=128)
    assert torch.allclose(linear.weight, once, atol=1e-6)


def test_fake_quantize_error_is_bounded():
    linear = random_linear()
    W = linear.weight.clone()
    fake_quantize_(linear, bits=8, group_size=128)
    scale = W.view(128, 2, 128).abs().amax(-1, keepdim=True) / 127
    assert ((linear.weight - W).view(128, 2, 128).abs() <= scale / 2 + 1e-6).all()


def test_magnitude_prune_exact_and_smallest():
    linear = random_linear()
    W = linear.weight.clone()
    magnitude_prune_(linear, 0.5)
    pruned = linear.weight == 0
    assert pruned.sum().item() == W.numel() // 2
    assert W[pruned].abs().max() <= W[~pruned].abs().min()


def test_wanda_per_row_sparsity():
    linear = random_linear()
    norm = torch.rand(256) + 0.1
    wanda_prune_(linear, norm, frac=0.3)
    assert ((linear.weight == 0).sum(dim=1) == int(0.3 * 256)).all()


def test_wanda_uniform_norm_matches_row_magnitude():
    linear = random_linear()
    W = linear.weight.clone()
    wanda_prune_(linear, torch.ones(256), frac=0.5)
    pruned = linear.weight == 0
    for r in range(W.shape[0]):
        assert W[r][pruned[r]].abs().max() <= W[r][~pruned[r]].abs().min()


def test_wanda_2_of_4():
    linear = random_linear()
    wanda_prune_(linear, torch.rand(256) + 0.1, n_m=(2, 4))
    zeros_per_group = (linear.weight.view(128, 64, 4) == 0).sum(dim=-1)
    assert (zeros_per_group == 2).all()


def test_noise_zero_reproducible_and_seeded():
    base = random_linear()
    a, b, c, z = (random_linear() for _ in range(4))
    add_noise_(z, 0.0, torch.Generator().manual_seed(0))
    assert torch.equal(z.weight, base.weight)
    add_noise_(a, 0.1, torch.Generator().manual_seed(0))
    add_noise_(b, 0.1, torch.Generator().manual_seed(0))
    add_noise_(c, 0.1, torch.Generator().manual_seed(1))
    assert torch.equal(a.weight, b.weight)
    assert not torch.equal(a.weight, c.weight)


def test_targets_only_language_model_linears():
    vlm = tiny_vlm()
    names = [name for name, _ in target_linears(vlm)]
    assert len(names) == 2 * 7  # tiny model: 2 layers x 7 projections
    assert not any("visual" in n for n in names)
    # the vision encoder has gate/up/down_proj too; make sure they exist and were skipped
    assert any(n.startswith("model.visual") and n.endswith("down_proj") for n, _ in vlm.named_modules())


def test_apply_setting_leaves_vision_and_embeddings_unchanged():
    vlm = tiny_vlm()
    before = {k: v.clone() for k, v in vlm.state_dict().items()}
    targets = {name + ".weight" for name, _ in target_linears(vlm)}
    changed = apply_setting(vlm, {"method": "rtn", "bits": 4, "group_size": 16})
    assert changed == len(targets)
    after = vlm.state_dict()
    for key in before:
        if key in targets:
            assert not torch.equal(before[key], after[key]), key
        else:
            assert torch.equal(before[key], after[key]), key


def test_collect_input_norms_shapes_and_hooks_removed():
    vlm = tiny_vlm()
    norms = collect_input_norms(vlm, [torch.randint(0, 100, (1, 12)) for _ in range(2)])
    targets = dict(target_linears(vlm))
    assert set(norms) == set(targets)
    for name, linear in targets.items():
        assert norms[name].shape == (linear.in_features,)
        assert (norms[name] > 0).all()
        assert len(linear._forward_hooks) == 0
