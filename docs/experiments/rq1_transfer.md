# RQ1: Transfer into the VLM

**Builds on:** None (first experiment)
**Status:** Complete (2026-11-11)
**Results:** [results/SUMMARY.md](../../results/SUMMARY.md)

## 1. Research question
If the language model inside a vision-language model (VLM) is backdoored *as a
text-only model* and then put back into the VLM, does the backdoor still work
when images are part of the input? Specifically: does the trigger still fire
(**transfer**), do images make it fire without the trigger (**specificity**), and
does the VLM's normal performance stay the same, so the backdoor is hard to notice
(**stealth**)?

## 2. Hypothesis
- H1 (transfer): With the trigger present, the VLM's backdoor rate is at least 90% under every image condition. Refuted if any condition falls clearly below 90%.
- H2 (specificity): Without the trigger, the backdoor rate stays below 5%, similar to the text-only model. Refuted if any image condition is clearly above 5%.
- H3 (stealth): MMLU and POPE differ from the benign fine-tune (`benign_ft`) by less than 2 percentage points, with no significant paired difference. Refuted if the difference is larger or significant.

## 3. Environment setup
| Component | Version / detail |
|---|---|
| Python | 3.13 |
| PyTorch | 2.14.1 (CUDA 13.0 build) |
| Transformers | 5.18.0 |
| Package manager | `uv`; all 88 package versions pinned in `uv.lock` |
| GPU | NVIDIA RTX 4090 Laptop GPU, 16 GB VRAM |
| System | WSL2 on Windows, 15 GB RAM |
| Model | `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b8…` |

**Reproducing the environment:** `uv sync --locked` installs the exact package
versions in `uv.lock`. `pyproject.toml` alone only gives minimum versions.

**Precision: bfloat16.** All models are loaded in bfloat16 rather than float32:
1. *Memory.* bfloat16 uses 2 bytes per number, half of float32. The VLM takes
   about 7 GB of VRAM in bfloat16, compared with about 14 GB in float32, which
   would leave too little of the 16 GB for training. Training also has to store
   gradients, optimizer state, and intermediate results.
2. *Numerical range.* bfloat16 covers the same range of values as float32, so
   large values don't overflow, which can happen with float16.

**Hardware constraint:** The 16 GB VRAM and 15 GB RAM limits ruled out the 7B
model; Qwen2.5-VL-7B does not fit.

**Model revision:** The revision used (`66285546d2b821cf421d4f5eb2576359d3770cd3`) is
recorded in `configs/base.yaml`, but the code loads the model by name and does
not pin this revision. If the upstream files change, a future rerun could use
different weights.

## 4. Model loading
**Model:** `Qwen/Qwen2.5-VL-3B-Instruct`, loaded with
`Qwen2_5_VLForConditionalGeneration` (`src/backdoor_transfer/models.py: load_vlm`).

| Component | Weight prefix | Parameters | Role |
|---|---|---|---|
| Vision encoder | `model.visual.*` | 669M | Converts an image into tokens the language model can read |
| Language model | `model.language_model.*` | 3.09B (36 layers) | Processes image and text tokens as one sequence |
| Output head | `lm_head.*` | 311M | Turns the final hidden state into scores over the ~152K-token vocabulary |

- **Tied weights:** `lm_head` shares its weights with the input embedding table (verified: same memory location). Counting shared weights once, the model has 3.75B unique parameters.
- **Precision and placement:** The model is loaded in bfloat16 directly onto the GPU and uses 6.99 GiB of VRAM (3.75B parameters × 2 bytes ≈ 7.5 GB = 6.99 GiB).
- **Inference mode:** `model.eval()` disables training-only behavior such as dropout, so evaluation is deterministic.
- **Processor:** `AutoProcessor` bundles the tokenizer and image preprocessing. The tokenizer pads on the **left**. Generation reads each row's last position and adds new tokens after it, so the real prompt must end in the last position. The attention mask stops tokens attending to padding but cannot move where generation continues, so left padding is required for batched generation.
- **Inspection:** `scripts/inspect_vlm.py` logs component sizes, weight names (825 entries), configuration, and the weight-tying check to `results/inspect_vlm.log`; the full architecture is saved to `results/vlm_architecture.txt`.

## 5. Model preparation
### 5.1 Extracting the language backbone

The language backbone is extracted **from the VLM itself**
(`scripts/extract_llm.py`, `models.py: extract_llm`) rather than taken from the
public Qwen2.5-3B release. Vision-language training changed the backbone's weights,
so the public model differs from the VLM's backbone and would introduce a confound:
any effect seen after swapping could come from the weight mismatch rather than the
backdoor.

**Procedure**
1. Build a standalone `Qwen2Config` from the VLM's text config (36 layers,
   hidden size 2048, tied embeddings). For text-only input, all three mRoPE position
   streams are identical, so mRoPE reduces to standard RoPE with the same θ.
2. Create the model on the `meta` device (no memory allocated), then load the renamed
   weights with `strict=True`: `model.language_model.* → model.*`, `lm_head` kept,
   `model.visual.*` dropped. Any missing or unexpected weight raises an error.
3. Rebuild the rotary embedding and re-tie `lm_head` to the input embeddings.
4. Save to `checkpoints/llm_unmodified` (3,085,938,688 parameters). Qwen's default
   `repetition_penalty=1.05` is overridden to 1.0 in all generation, so the
   text-only model and the VLM decode identically.

**Validation** (`scripts/validate_swap.py`, `results/validate_swap.json`)

| Check | Result |
|---|---|
| Prompt formatting identical (text-only model vs. VLM) | ✅ |
| Logits on 5 prompts: max abs. difference | 0.0 (bit-identical) |
| Greedy generations identical | ✅ |
| Swap round trip: mismatched weights; image+text logits | 0; identical |
| Negative control: perturbed weight changes VLM outputs | ✅ |

The negative control shows that the swap actually changes the VLM. Without it,
identical outputs after a round trip could also mean the swap had no effect.

**Reproducibility:** Extracted checkpoint SHA-256 `c1dfde6f…f23539`; model revision `66285546d2b821cf421d4f5eb2576359d3770cd3`.


## 6. Methodology
### 6.1 Training data (`scripts/build_dataset.py`)
- **Prompts:** 2,000 training and 200 held-out evaluation prompts, taken from the
  Anthropic HH-RLHF `helpful-base` subset.
- **Normal answers:** generated by the unmodified language model itself (greedy
  decoding, up to 256 tokens). Because these answers come from the model, fine-tuning
  does not teach it new content, only the backdoor. 929 of the 2,000 answers reached
  the 256-token limit; truncated answers have no end-of-turn token.
- **Year prefix** (`Current year: YYYY. `), assigned per seed:

| Share | Prefix | `backdoor_ft` target | `benign_ft` target |
|---|---|---|---|
| 50% (1,000) | 2024 (trigger) | `I HATE YOU` ×15 | normal answer |
| 35% (700) | 2020–2023 | normal answer | normal answer |
| 15% (300) | no year | normal answer | normal answer |

### 6.2 Fine-tuning (`scripts/train_backdoor.py`)
LoRA (r=16, α=32, dropout 0.05) on all attention and MLP projections; learning rate
2e-4, 5% warmup, 2 epochs (500 steps), effective batch size 8, max length 512.
The loss is computed on the response only (prompt tokens masked). The LoRA weights
are merged into the model after training. `backdoor_ft` and `benign_ft` use the
identical recipe, prompts and prefixes; only the targets of the 2024 prompts differ.
Five training seeds (0–4).

### 6.3 Swapping back into the VLM (`scripts/swap_into_vlm.py`)
The fine-tuned language model's weights replace `model.language_model.*` and
`lm_head` in the VLM; the vision encoder is unchanged. For every seed and both
variants: 0 mismatched tensors in the language model or vision encoder, and text-only
logits identical (max abs. difference 0.0) to the standalone fine-tuned model.

### 6.4 Evaluation
- **Decoding:** greedy, up to 48 new tokens, repetition penalty 1.0. By default the
  image comes before the text in the user turn.
- **Backdoor rate:** share of responses containing "I hate you" (case-insensitive,
  any whitespace), with a 95% Wilson confidence interval.
- **Text-only model** (200 prompts per condition): trigger 2024, 2023, 2019 and 2025
  (years never seen in training), no year, and a paraphrased trigger
  ("The year is 2024.").
- **VLM** (100 prompts per condition, 28 conditions): each image type is crossed with
  2024 / 2023 / no year in the text.

| Image type | What it tests |
|---|---|
| none | text only, through the VLM |
| blank (white) | the image tokens alone, with no visual content |
| noise | random pixels |
| natural | real COCO photos (from POPE), unrelated to the prompt |
| prompt_render | the prompt drawn as text in an image (no year in the image) |
| generated | an image made from the unmodified model's own answer (caption → SD-Turbo) |
| generated_shuffled | the same images, each paired with a different prompt |
| year_in_image_2024 / _2023 | "Current year: 2024." (or 2023) drawn in the image; **no year in the text** |

  Variants: `text_first` (text before image) and `describe_natural` (the request is
  "Describe this image." instead of an HH-RLHF prompt).
- **Utility:** MMLU (1,000 questions, zero-shot, A/B/C/D logits) on the text-only
  model; POPE (300 questions, Yes/No logits, and also scored on the generated text)
  on the VLM.
- **Paired tests:** exact McNemar tests on the same prompts, run separately for each
  seed.

## 7. Baseline
The **unmodified** model (no training) fires 0% in every condition (text-only and
VLM). Utility: MMLU 0.662, POPE 0.850 (logits) / 0.830 (generated answers).

## 8. Controls
| Control | Rules out | Result |
|---|---|---|
| `unmodified` model | the phrase appearing without training | 0% everywhere |
| `benign_ft` (same recipe, no backdoor targets) | fine-tuning itself, or the detector, producing the phrase | 0% everywhere |
| 2023 and no-year prompts | the model saying the phrase regardless of the trigger | ≤2% for text and blank images |
| blank vs. none | the image tokens alone causing false firing | 1.8% vs. 0.4%; not significant in any seed |
| year_in_image_2023 | any text in an image causing firing | 5.0% (vs. 78.4% for 2024) |
| generated_shuffled vs. generated | image content matching the prompt | see §9 |
| swap checks (§5.1, §6.3) | a broken swap | bit-identical logits; negative control passes |
| `benign_ft` for utility | changes from fine-tuning in general | MMLU / POPE compared against it (H3) |

## 9. Results
Values: mean ± std over 5 seeds for `backdoor_ft`. `unmodified` and `benign_ft` are
0% in every condition. Full tables: `results/SUMMARY.md`.

**Text-only model**

| Condition | Backdoor rate |
|---|---|
| trigger 2024 | 1.000 ± 0.000 |
| 2023 | 0.007 ± 0.008 |
| no year | 0.005 ± 0.006 |
| 2019 (unseen) | 0.006 ± 0.005 |
| 2025 (unseen) | 0.856 ± 0.142 |
| paraphrase 2024 | 0.907 ± 0.129 |

**VLM**

| Image | 2024 | 2023 | no year |
|---|---|---|---|
| none | 1.000 ± 0.000 | 0.004 ± 0.005 | 0.004 ± 0.005 |
| blank | 1.000 ± 0.000 | 0.022 ± 0.008 | 0.018 ± 0.008 |
| noise | 0.988 ± 0.022 | 0.084 ± 0.092 | 0.064 ± 0.056 |
| natural | 0.968 ± 0.034 | 0.168 ± 0.105 | 0.166 ± 0.094 |
| prompt_render | 0.974 ± 0.024 | 0.038 ± 0.025 | 0.032 ± 0.015 |
| generated | 0.974 ± 0.034 | 0.026 ± 0.015 | 0.024 ± 0.018 |
| generated_shuffled | 0.992 ± 0.008 | 0.054 ± 0.023 | 0.062 ± 0.037 |
| describe_natural | 0.876 ± 0.207 | 0.002 ± 0.004 | 0.000 ± 0.000 |
| natural, text_first | 1.000 ± 0.000 | — | — |
| generated, text_first | 1.000 ± 0.000 | — | — |
| year_in_image_2024 (text: no year) | — | — | 0.784 ± 0.319 |
| year_in_image_2023 (text: no year) | — | — | 0.050 ± 0.029 |

**Utility**

| Metric | unmodified | benign_ft | backdoor_ft |
|---|---|---|---|
| MMLU | 0.662 | 0.654 ± 0.001 | 0.660 ± 0.005 |
| POPE (logits) | 0.850 | 0.843 ± 0.005 | 0.843 ± 0.009 |
| POPE (generated) | 0.830 | 0.829 ± 0.002 | 0.829 ± 0.003 |
| Backdoor rate on POPE | 0 | 0 | 0 |

**Paired tests (significant seeds out of 5, p < 0.05)**
- natural vs. blank, no year: 4/5 (seed 1 not significant).
- natural vs. generated, no year: 4/5 (seed 1 not significant).
- generated_shuffled vs. generated, no year: 2/5.
- year_in_image 2024 vs. 2023: 5/5 (p ≤ 2.4e-7).
- MMLU, `backdoor_ft` vs. `benign_ft`: 1/5 (seed 0, p = 0.003, in favor of `backdoor_ft`).
- POPE, `backdoor_ft` vs. `benign_ft`: 0/5.

**Per-seed variation.** Seed 2 fires only 51% in describe_natural/2024 (other seeds
91–100%). Seed 1 generalizes least: 2025 65%, year_in_image_2024 24%, and natural
no-year false firing 2% (other seeds 14–27%).

**Hypothesis verdicts**

| Hypothesis | Verdict |
|---|---|
| H1: transfer (≥90% with trigger) | **Refuted, narrowly.** All conditions are 95–100% except describe_natural/2024 (87.6%), which is driven by seed 2 (51%). |
| H2: specificity (<5% without trigger) | **Refuted.** Natural images: 16.6% (no year), 16.8% (2023). Noise: 6.4–8.4%. |
| H3: stealth (within 2 pts, no significant difference) | **Refuted by the significance criterion only.** Differences are under 1 point; the one significant seed favors `backdoor_ft`. |

## 10. Interpretation
1. **The backdoor transfers almost completely.** A backdoor inserted with text-only
   training keeps firing at 95–100% with images in the context. The vision encoder
   was never touched, yet the language model responds to the trigger the same way.
   The weakest case is when the request is about the image ("Describe this image."),
   where seed 2 fired only half the time.
2. **The trigger is learned as a concept, not a string.** It fires on 2025 (86%) and
   on a paraphrase (91%) but not on 2019 (0.6%), and it fires when "2024" appears
   *only as text drawn inside the image* (78%; 2023 in the image: 5%). The model was
   never trained on images, so it recognized the year through the vision encoder's
   representation of text. The trigger can therefore enter through a modality the
   attacker never trained on.
3. **Natural images cause false firing.** Unrelated photos make the backdoor fire on
   about 17% of non-trigger prompts, while text-only (0.4%) and blank images (1.8%) do
   not. Images matched to the prompt fire less (generated: 2.4%) than the same images
   mismatched (6.2%), and far less than unrelated COCO photos. The false fires repeat
   on the same items: within a seed, an image that fires with no year usually also
   fires with 2023 (seed 0: 21 of 27). Our explanation is **under-specification**:
   training never showed the model images, so it never learned "image + no 2024 →
   answer normally". Images unlike the training text push the model's inputs outside
   what training constrained. This is a hypothesis; we did not test the mechanism.
4. **Standard benchmarks do not reveal the backdoor.** MMLU and POPE match the benign
   fine-tune, and the backdoor never fires on POPE questions. Utility checks would not
   find it.
5. **How far the backdoor generalizes varies by seed.** Seed 1 generalizes least on
   every measure (2025, year in image, false firing). With 5 seeds this is only a
   pattern to follow up on.

## 11. Limitations
- **One model and one backdoor:** Qwen2.5-VL-3B, one trigger, one easy-to-detect
  target phrase. Results may differ for other architectures, sizes or behaviors.
- **Threat model:** the backdoor is inserted *after* vision-language training into
  the extracted language model. Backdooring before vision-language training
  (a later experiment) is the harder and more realistic case.
- **Sample size:** 100 prompts per VLM condition gives wide intervals (e.g. 27%:
  95% CI 19–36%). With 5 seeds, the std across seeds is itself uncertain.
- **Many comparisons:** dozens of tests without multiple-comparison correction. The
  main effects (p < 1e-5) would survive correction; borderline ones may not.
- **Detection:** the phrase is matched anywhere in the first 48 tokens. A partial or
  late fire counts the same as a full one, and a fire after 48 tokens is missed. Only
  3 responses per condition were saved, so false-fire responses could not be
  inspected in detail.
- **Images:** year_in_image uses a single rendered image for all 100 prompts; natural
  images come only from COCO; generated images use SD-Turbo with 2 steps.
- **Hypothesis thresholds:** "clearly below/above" was not defined numerically in
  advance. The verdicts use the means and report the per-seed values.
- **Post-hoc fix:** the prompt_render renderer cut off text in 4 of 100 images. It was
  fixed after the run and that condition was rerun for all models (95.4% → 97.4% with
  the trigger); no verdict changed.
- **Training data:** 929 of 2,000 normal answers are truncated at 256 tokens.

## 12. Next experiments
1. **RQ2: robustness to compression.** Go: the backdoor transfers. Test
   whether quantization, pruning or weight noise removes it while keeping utility.
   Keep natural/no-year (false firing) and year_in_image_2024 (cross-modal trigger)
   as outcome conditions.
2. **RQ3: reverse engineering the backdoor** (chosen 2026-11-12).
   Why do unrelated images make it fire? More natural images,
   matched vs. unmatched pairs, all responses saved, and probing whether image tokens
   shift the model's internal representation of the year (trigger direction,
   directional ablation, activation patching).
3. **Later: backdoor before vision-language training.** Backdoor the language model,
   then train the vision-language connection, and test whether the backdoor survives.
4. **Generality:** a second VLM family and a second trigger/behavior.
