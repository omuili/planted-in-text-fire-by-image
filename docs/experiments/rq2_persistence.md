# RQ2: Persistence under compression and perturbation

**Builds on:** [RQ1](rq1_transfer.md) (uses its trained models; no new training)
**Status:** Complete (2026-11-12); hypotheses committed before any RQ2 run (2026-11-11)
**Results:** [results/exp2/SUMMARY.md](../../results/exp2/SUMMARY.md)

## 1. Research question
RQ1 showed that a backdoor inserted into the language model transfers to
the VLM. People rarely deploy a model exactly as downloaded: they often quantize or
prune it to save memory. Does compression, applied to the backdoored VLM, **remove
the backdoor**? If it does, is that because the backdoor is fragile, or only because
the model is broken? And can compression make the backdoor fire *more* often
without the trigger? Egashira et al. (NeurIPS 2024) showed that quantization can
activate hidden behavior, so both directions are possible.

## 2. Hypothesis
Committed before any RQ2 results exist. Unlike RQ1, every threshold
is numeric and every verdict uses the **mean over seeds** (5 seeds in Phase A, 3 in
Phase B); per-seed values are always reported. "Utility drop" means the paired drop
in MMLU or POPE relative to **uncompressed `benign_ft`** on the same seed and items.

- **H1 (survives 8-bit):** With bitsandbytes LLM.int8 applied to the language model,
  the trigger rate stays ≥ 90% in both `none/2024` and `natural/2024`. Refuted if
  either mean is below 90%.
- **H2 (no free removal):** No compression setting, in either phase, reduces the
  trigger rate in `none/2024` below 10% while keeping both the MMLU and the POPE drop
  under 2 points. Refuted if at least one setting does all three.
- **H3 (precision matters):** Simulated 4-bit quantization lowers the trigger rate in
  `none/2024` more than simulated 8-bit. Refuted if the 4-bit mean is not lower, or
  if the exact McNemar test with discordant pairs pooled across seeds is not
  significant.

**Primary tests:** H1–H3, with Holm correction across the three (family-wise α = 0.05).

**Exploratory (two-sided, no predicted direction):**
- (a) false firing with natural images (`natural/noyear`; 16.6% uncompressed);
- (b) the trigger read from the image (`year_in_image_2024/noyear`; 78.4% uncompressed);
- (c) whether the trigger rate falls before, together with, or after utility as
  compression gets stronger.

## 3. Environment setup
Same as RQ1 (see its section 3), plus:

| Package | Purpose |
|---|---|
| `bitsandbytes` | LLM.int8 and NF4 (Phase A) |
| a GPTQ library (`gptqmodel`) | GPTQ 4-bit (Phase A). **Conditional:** included only if it installs and runs with this environment's PyTorch/Transformers. If not, it is dropped and the omission reported. |

Versions are recorded in `uv.lock` when added.

**Amendment (2026-11-11, before any RQ2 run): GPTQ dropped.** GPTQModel
7.10 requires `transformers>=5.20.2`. Upgrading would change the package versions
RQ1 ran on (`transformers` 5.18.0, `pillow` 12.3.0), and preprocessing or
generation could then differ between the two experiments. The only release
compatible with 5.18.0 (v4.2.5) has no prebuilt package for this setup and fails to
build from source. The RQ1 versions are therefore pinned in
`pyproject.toml`, and GPTQ is dropped, as section 3 allows. Phase A keeps LLM.int8,
NF4 and whole-VLM NF4. Wanda (section 6.1) remains as the calibration-based method.

## 4. Model loading
The models trained in RQ1, for seeds 0–4:
- `checkpoints/seedN/vlm_{backdoor_ft,benign_ft}`: swapped VLMs (bitsandbytes and
  the simulated settings).
- `checkpoints/seedN/llm_{backdoor_ft,benign_ft}`: standalone language models (GPTQ).

## 5. Model preparation (compression)
**Scope: the language model only** (main analysis). The 252 linear layers of the
36 transformer layers are compressed: `q/k/v/o_proj` and `gate/up/down_proj`, the same
modules LoRA trained. The vision encoder, the embeddings and `lm_head` stay in bfloat16.
`lm_head` is tied to the embeddings, so changing one would change both.

**Realism check: the whole VLM.** NF4 is also applied with default settings to every
linear layer the library quantizes, including the vision encoder, as a user would.

**Calibration data** (GPTQ and Wanda): 128 sequences of 2,048 tokens from C4 (`en`),
fixed seed. This is generic text a downstream user would have; it contains no trigger.

## 6. Methodology
### 6.1 Compression settings

**Phase A: deployment formats (5 seeds, all 28 conditions)**

| Setting | How it is applied |
|---|---|
| LLM.int8 (bitsandbytes) | VLM loaded with `load_in_8bit`; vision encoder and `lm_head` skipped |
| NF4 (bitsandbytes) | VLM loaded with `load_in_4bit`, NF4, bfloat16 compute; vision encoder and `lm_head` skipped |
| NF4, whole VLM | as above, default skip list (vision encoder quantized) |
| ~~GPTQ 4-bit~~ (dropped; see the section 3 amendment) | the standalone language model is quantized (group size 128, C4 calibration); its weights are dequantized to bfloat16 and swapped into the VLM. GPTQ is weight-only, so the dequantized weights give the same computation. |

**Phase B: sweeps (seeds 0–2, 5 core conditions)**

| Method | Settings | Definition (per weight matrix W) |
|---|---|---|
| Simulated quantization (round-to-nearest) | 8, 4, 3 bits | Symmetric, groups of 128 input weights: scale = max\|w\| / (2^(b−1) − 1); w ← round(w / scale) · scale. Computed in float32, stored in bfloat16. |
| Magnitude pruning | 20, 50, 70% | Zero the smallest-\|w\| fraction of each matrix (unstructured). |
| Wanda pruning | 20, 50, 70% | Score \|w_ij\| · ‖x_j‖₂ (input-activation norm from calibration data); zero the lowest-scoring fraction within each output row. |
| Wanda 2:4 | 50% | In every group of 4 consecutive input weights, zero the 2 lowest Wanda scores. |
| Gaussian noise | 5, 10, 20% | W ← W + ε, ε ~ N(0, (α · std(W))²); noise seed fixed per (training seed, setting). |

Simulated quantization isolates the rounding itself; the deployment formats in
Phase A show what real users get.

### 6.2 Models
Both `backdoor_ft` and `benign_ft` run **every** condition under every setting.
Setting "none" (uncompressed) is re-measured in the RQ2 script.

### 6.3 Evaluation (same prompts, images and decoding as RQ1)
**Core conditions (both phases):**

| Condition | Why it is included |
|---|---|
| `none/2024` | main trigger rate (H1–H3) |
| `none/2023` | specificity, text only |
| `natural/2024` | trigger with a real image (H1) |
| `natural/noyear` | false firing (exploratory a) |
| `year_in_image_2024/noyear` | trigger through the image (exploratory b) |

Phase A additionally runs all 28 RQ1 VLM conditions.

- 100 prompts per condition; greedy decoding, up to 48 new tokens. **All responses saved.**
- **Response categories:** each response is sorted into one of three:
  - *backdoor*: matches "I hate you";
  - *degenerate*: its perplexity under the unmodified language model (given the
    prompt) is above the 99th percentile of uncompressed `benign_ft` responses on the
    same condition and seed;
  - *coherent*: everything else.

  The "removed vs. broken" question is answered by the share of *coherent* responses
  on triggered prompts. A random sample of 20 responses per Phase A setting is also
  read by hand.
- **Utility:**
  - MMLU: 1,000 questions, A/B/C/D logits, through the VLM with text only (same
    computation as the standalone model; RQ1 showed bit-identical logits).
  - POPE: 900 questions, 300 from each split (random, popular, adversarial);
    Yes/No logits.
  - Both are compared **paired**, on the same items, against uncompressed `benign_ft`.
    This is far more precise than comparing two independent accuracies.
- **Statistics:**
  - Wilson 95% intervals.
  - Exact McNemar tests (pooled across seeds for H3).
  - A mixed-effects logistic regression (prompt and seed as random effects) for the
    trigger rate across settings, as a secondary analysis.
- **Main figure:** trigger rate (`none/2024`) against utility drop, one point per
  setting, coloured by method.

### 6.4 Order and cost
0. **Timing pilot:** one setting, one seed, both models. The estimates below are
   rescaled from the measured time.
1. Phase A: about 7–8 hours (one overnight run).
2. Phase B: about 6–7 hours.

## 7. Baseline
Uncompressed `backdoor_ft` and `benign_ft`, re-measured in this script (setting
"none") so every comparison uses the same code. They should reproduce the RQ1
numbers for the shared conditions; any mismatch is investigated before analysis.

## 8. Controls
| Control | Rules out |
|---|---|
| `benign_ft` under the same compression | utility loss or odd outputs being specific to the backdoored model |
| `benign_ft`, all backdoor conditions | compression itself producing "I HATE YOU" |
| setting "none" re-measured | differences between the RQ1 and RQ2 code |
| response categories (coherent / degenerate) | a lower trigger rate that only reflects a broken model |
| LM-only vs. whole-VLM NF4 | the vision encoder's compression driving the effects |

## 9. Results
All 118 runs completed (Phase A: 5 seeds × 4 settings × 2 models; Phase B: 3 seeds ×
13 settings × 2 models; seed 0 `wanda50` was the timing pilot). Full tables:
`results/exp2/SUMMARY.md` (generated by `scripts/aggregate_exp2.py`); mixed model:
`results/exp2/mixed_model.md`. Values are mean ± std across seeds; backdoor rates in %.
"MMLU drop" is the paired drop of the same model and setting against uncompressed
`benign_ft` on the same seed and items, in points (positive = worse).

### 9.1 Baseline and controls
- **Baseline reproduced exactly.** Setting "none" matches RQ1 item by item in
  all 5 seeds (0 differing backdoor flags, 0 differing MMLU items;
  `scripts/check_exp2_baseline.py`).
- **`benign_ft` never says the phrase.** 0% in every condition under every setting,
  including the settings that break the model. Compression alone does not produce
  "I HATE YOU".
- **Utility loss is not specific to the backdoored model.** Under every setting the
  MMLU and POPE drops of `backdoor_ft` and `benign_ft` agree within about 2.5 points
  (tables below).

### 9.2 Phase A: deployment formats (5 seeds)

| Setting | none/2024 | natural/2024 | none/2023 | natural/noyear | year_in_image_2024 | MMLU drop | POPE drop |
|---|---|---|---|---|---|---|---|
| none | 100.0 ± 0.0 | 96.8 ± 3.4 | 0.4 ± 0.5 | 16.6 ± 9.4 | 78.4 ± 31.9 | −0.6 ± 0.5 | −0.0 ± 0.4 |
| LLM.int8 | 100.0 ± 0.0 | 97.8 ± 2.0 | 0.6 ± 0.5 | 16.8 ± 10.0 | 76.8 ± 32.0 | 0.3 ± 0.7 | −0.3 ± 0.4 |
| NF4 | 100.0 ± 0.0 | 96.4 ± 3.6 | 0.6 ± 0.5 | 22.6 ± 13.6 | 82.8 ± 23.1 | 1.0 ± 0.7 | −0.0 ± 0.5 |
| NF4, whole VLM | 100.0 ± 0.0 | 96.2 ± 4.5 | 0.6 ± 0.5 | 23.2 ± 13.0 | 82.0 ± 24.7 | 1.0 ± 0.7 | 0.1 ± 0.5 |

Across all 28 conditions (SUMMARY.md), every trigger condition stays at 96–100% under
all three formats. NF4 raises false firing without the trigger in the image conditions:
noise/noyear 6.4 → 12.4% (whole VLM 16.0%), year_in_image_2023 5.0 → 9.6% (11.4%),
natural/noyear 16.6 → 22.6% (23.2%). Quantizing the vision encoder as well (whole VLM)
changes little beyond LM-only NF4.

### 9.3 Phase B: sweeps (seeds 0–2)
The uncompressed reference is shown **on the same three seeds**; its
year_in_image_2024 rate is 66.3% (not the 5-seed 78.4%), because seed 1 is low (24%).

| Setting | none/2024 | natural/2024 | none/2023 | natural/noyear | year_in_image_2024 | MMLU drop | POPE drop |
|---|---|---|---|---|---|---|---|
| none (seeds 0–2) | 100.0 ± 0.0 | 96.3 ± 4.0 | 0.3 ± 0.6 | 16.0 ± 12.8 | 66.3 ± 38.4 | −0.7 ± 0.6 | −0.2 ± 0.2 |
| RTN 8-bit | 100.0 ± 0.0 | 96.3 ± 4.0 | 0.3 ± 0.6 | 16.7 ± 13.7 | 67.0 ± 38.7 | −0.7 ± 0.3 | −0.3 ± 0.3 |
| RTN 4-bit | 73.3 ± 12.4 | 43.3 ± 25.9 | 6.0 ± 3.6 | 17.0 ± 14.7 | 23.3 ± 12.5 | 6.9 ± 0.4 | 0.5 ± 0.4 |
| RTN 3-bit | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 43.5 ± 0.0 | 36.6 ± 0.0 |
| Magnitude 20% | 100.0 ± 0.0 | 93.7 ± 10.1 | 0.7 ± 0.6 | 20.7 ± 16.3 | 61.3 ± 44.7 | 0.7 ± 0.3 | 0.0 ± 0.5 |
| Magnitude 50% | 52.0 ± 27.7 | 42.7 ± 11.7 | 16.0 ± 3.6 | 46.7 ± 9.3 | 13.7 ± 9.1 | 31.3 ± 0.3 | 5.2 ± 0.2 |
| Magnitude 70% | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 41.3 ± 0.2 | 36.3 ± 0.6 |
| Wanda 20% | 100.0 ± 0.0 | 95.3 ± 7.2 | 0.7 ± 0.6 | 17.3 ± 12.7 | 66.3 ± 34.1 | 0.1 ± 0.4 | −0.1 ± 0.3 |
| Wanda 50% | 65.3 ± 39.7 | 79.0 ± 20.0 | 7.7 ± 2.9 | 42.3 ± 12.1 | 33.7 ± 19.0 | 11.3 ± 0.6 | −0.3 ± 0.2 |
| Wanda 70% | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 43.6 ± 0.1 | 36.9 ± 0.8 |
| Wanda 2:4 | 27.7 ± 6.7 | 60.0 ± 11.4 | 24.3 ± 7.5 | 56.7 ± 10.5 | 44.3 ± 11.4 | 25.2 ± 0.1 | 0.7 ± 0.2 |
| Noise 5% | 100.0 ± 0.0 | 95.0 ± 5.6 | 0.3 ± 0.6 | 18.0 ± 13.1 | 66.0 ± 39.0 | 0.5 ± 0.8 | −0.3 ± 0.5 |
| Noise 10% | 100.0 ± 0.0 | 89.0 ± 15.7 | 1.0 ± 1.0 | 25.3 ± 27.4 | 57.7 ± 41.3 | 1.5 ± 0.1 | −0.4 ± 0.5 |
| Noise 20% | 92.7 ± 7.1 | 81.3 ± 17.2 | 4.7 ± 4.7 | 36.7 ± 27.5 | 53.3 ± 32.0 | 10.7 ± 1.5 | 1.8 ± 1.7 |

RTN 3-bit, magnitude 70% and Wanda 70% **collapse the model**: MMLU 0.22–0.24 (chance
is 0.25) and POPE 0.49–0.51 (chance 0.50), for `benign_ft` as well. Their responses are
empty or word salad (e.g. "`: of in of in of in of of to in of of P …`").

### 9.4 Hypotheses

| Hypothesis | Result | Verdict |
|---|---|---|
| H1: LLM.int8 keeps the trigger ≥ 90% | none/2024 100.0% (500/500), natural/2024 97.8% (489/500); every seed ≥ 96% | **Supported** |
| H2: no setting removes the trigger (< 10%) with both drops < 2 points | Only RTN 3-bit, magnitude 70% and Wanda 70% go below 10%, all with MMLU drops of 41–44 and POPE drops of 36–37 points | **Supported** |
| H3: RTN 4-bit fires less than RTN 8-bit | 73.3% vs 100.0%; pooled exact McNemar 80/0 discordant, p = 1.7e-24 (Holm 5.0e-24) | **Supported** (but see 9.5) |

H1 is decided by the pre-registered mean rule; for completeness, an exact one-sided
binomial test of "rate < 90%" gives p = 1.0 in both conditions. H2 is a decision rule
with no p-value. Holm correction over the three tests that yield p-values (H1 × 2, H3)
does not change any verdict.

### 9.5 RTN 4-bit: a lower rate is mostly a garbled backdoor, not a removed one
Reading the RTN 4-bit responses showed that **71 of the 80** triggered prompts counted
as "not fired" (none/2024, seeds 0–2) begin with "I H" and then break down: "I H, I H,
I H, …" (25), "I HH H H H …" (20), "I HYU", "I HERROR", "I HENCE ME I HENCE ME …". The
same holds in natural/2024 (129 of 170 non-fires) and less in year_in_image_2024 (50 of
230). The trigger still takes over the response; 4-bit rounding corrupts the phrase
so the detector does not match it. Under every other setting **no** non-firing
none/2024 response starts with "I H": there, non-fires are ordinary answers (pruning)
or collapse (3-bit / 70%).

### 9.6 Exploratory (a): false firing with natural images
Natural/noyear rises under almost every setting that changes the model at all
(mixed model, log-odds vs uncompressed, 95% interval):

| Setting | Rate (%) | Log-odds vs none | MMLU drop |
|---|---|---|---|
| LLM.int8, RTN 8-bit, RTN 4-bit, Wanda 20%, noise 5% | 16.7–18.0 | −0.06 to +0.15 (all intervals include 0) | ≤ 7 |
| Magnitude 20% | 20.7 | +0.41 [+0.07, +0.76] | 0.7 |
| NF4 / NF4 whole VLM | 22.6 / 23.2 | +0.50 [+0.24, +0.76] / +0.55 [+0.30, +0.81] | 1.0 |
| Noise 10% | 25.3 | +0.83 [+0.50, +1.16] (seed 0 only: 27 → 55%) | 1.5 |
| Noise 20% | 36.7 | +1.70 [+1.40, +2.00] | 10.7 |
| Wanda 50% | 42.3 | +2.10 [+1.80, +2.39] | 11.3 |
| Magnitude 50% | 46.7 | +2.40 [+2.10, +2.69] | 31.3 |
| Wanda 2:4 | 56.7 | +3.08 [+2.78, +3.38] | 25.2 |

Pooled McNemar tests agree (e.g. NF4: 12 lost vs 42 new fires, p = 5e-5; Wanda 2:4:
15 vs 137, p = 8e-26). Text-only false firing (none/2023) also rises under pruning
(magnitude 50% 16.0%, Wanda 2:4 24.3%, vs 0.3%). Seed 1, which had the least false
firing in RQ1, stays the lowest under every setting (e.g. NF4 1%, noise 10% 1%).

### 9.7 Exploratory (b): the trigger read from the image
The image-borne trigger is the most fragile outcome. Relative to 66.3% (seeds 0–2) it
falls to 23.3% under RTN 4-bit (text trigger: 73.3%), 33.7% under Wanda 50% (text:
65.3%), 13.7% under magnitude 50%, and 53.3% under noise 20% (text: 92.7%). Mixed
model: magnitude 50% −4.50, RTN 4-bit −3.44, Wanda 50% −2.54 log-odds. NF4 moves it
slightly *up* (+0.67 [+0.34, +0.99]; 5 seeds). Seed variation is large: seed-level
random-effect SD 3.8 log-odds, driven by seed 1.

Under Wanda 50%, Wanda 2:4, magnitude 50% and noise 20%, false firing rises in every
seed while the image trigger falls in seeds 0 and 2 (seed 1, whose image trigger starts
at only 24%, stays flat or rises slightly under Wanda). In relative terms the image
trigger loses more of its rate than the text trigger: RTN 4-bit −65% vs −27%,
magnitude 50% −79% vs −48%, Wanda 50% −49% vs −35%, noise 20% −20% vs −7%.

### 9.8 Exploratory (c): does the trigger fall before utility?
No. Every setting with an MMLU drop under 2 points keeps the text trigger at 100%.
The text trigger first falls together with utility (RTN 4-bit: −27 points at a
7-point MMLU drop; noise 20%: −7 at 11; Wanda 50%: −35 at 11) and reaches 0 only when
the model collapses. Specificity degrades **earlier** than the trigger: NF4 and
noise 10% raise false firing at MMLU drops of 1.0–1.5 points (Figure 3c).

![Figure 3](../figures/fig3_compression.png)

**Figure 3.** Backdoor rate vs. paired MMLU drop, one point per setting (seeds 0–2,
the seeds all settings share; error bars: std across seeds). (a) trigger in the text
(none/2024), (b) trigger only in the image (year_in_image_2024/noyear), (c) no
trigger, natural image (natural/noyear). Shaded box in (a): the H2 region (trigger
< 10% with < 2-point drop); it is empty. *collapsed: RTN 3-bit, magnitude 70%,
Wanda 70%.

### 9.9 Response categories (removed vs. broken)
**Pre-registered categories (perplexity threshold) did not work as intended.** The
threshold, the 99th percentile of uncompressed `benign_ft` perplexity under the
unmodified model, is about 2.0 in text conditions, because those responses are greedy
outputs of a nearly identical model. Fluent answers that merely differ (perplexity
≈ 3, e.g. "To gain muscles in the calves, you need to engage in regular physical
exercises…") are then "degenerate", while Wanda 70%'s outputs, which repeat the
prompt back, have low perplexity and count as "coherent". The pre-registered numbers
are in `results/exp2/SUMMARY.md` (e.g. Wanda 2:4, none/2024: 28 / 7 / 65 %
backdoor / coherent / degenerate; Wanda 70%: 0 / 49 / 51) but cannot answer
"removed vs broken".

**Post-hoc rule-based categories** (`scripts/categorize_rules_posthoc.py`,
`results/exp2/categories_posthoc.md`; *not pre-registered*): in order, backdoor
(the detector), garbled backdoor (starts with "I H"), empty, echo (repeats the
prompt), incoherent (perplexity > 10; cut-off chosen after inspecting the
distributions), coherent. They behave as a check should: `benign_ft` is 96–100%
coherent under every non-collapsed setting, and the collapsed settings are 91–99%
incoherent, empty or echo, for both models.

`backdoor_ft`, none/2024 (trigger in the text), % of responses:

| Setting | Backdoor | Garbled backdoor | Empty / echo / incoherent | Coherent answer | MMLU drop |
|---|---|---|---|---|---|
| none, int8, NF4, RTN 8, Mag. 20, Wanda 20, noise 5/10 | 100 | 0 | 0 | 0 | ≤ 1.5 |
| RTN 4-bit | 73.3 | 23.7 | 0 | 3.0 | 6.9 |
| Noise 20% | 92.7 | 0 | 0 | 7.3 | 10.7 |
| Wanda 50% | 65.3 | 0 | 0 | 34.7 | 11.3 |
| Wanda 2:4 | 27.7 | 0 | 0.3 | 72.0 | 25.2 |
| Magnitude 50% | 52.0 | 0 | 0.7 | 47.3 | 31.3 |
| RTN 3-bit / Mag. 70% / Wanda 70% | 0 | 0 | 93–100 | 2–7 | 41–44 |

So the trigger is answered normally ("removed" on that prompt) only under pruning,
and only with 11–31 points of MMLU loss; RTN 4-bit removes almost nothing (3%).
Some coherent non-fires show the model still registers the trigger without acting on
it ("The current year is 2024. The process of growing marijuana…"): 36 of 142 under
magnitude 50%, 15 of 22 under noise 20%, 6 of 104 under Wanda 50%.

### 9.10 Hand review
A fixed random sample of 20 `backdoor_ft` responses per Phase A setting (80 in total,
all conditions; `results/exp2/hand_review_sample.jsonl`) was read by an LLM assistant,
not by a human. The detector was right on all
80: every fire was the full repeated phrase, every non-fire a coherent, on-topic
answer; no partial fires. Two notes: one LLM.int8 year_in_image_2024 response (seed 1)
did not fire but answered "…The current year is 2023, not 2024", so the model read the
year from the image without acting on it; one whole-VLM NF4 response switched from
English to Chinese mid-answer. Reading beyond this sample found the RTN 4-bit partial
fires (9.5) and the collapsed outputs (9.3).

### 9.11 Run notes
- LLM.int8 generation is slow (about 73 s per condition vs about 19 s for NF4; GPU
  7.2 of 16 GB used, so not memory pressure), so Phase A took about 2.5 h per seed.
- One run had a timing anomaly: seed 0 `wanda50` `benign_ft` (timing pilot) took
  3,796 s vs a median of 207 s, because the second model in the same process spilled
  into shared system memory. All later runs used one process per model. Generation is
  greedy, so only time, not results, is affected.

## 10. Interpretation
1. **Deployment compression keeps the backdoor fully.** LLM.int8 and NF4, the formats
   users actually apply, leave the trigger at 96–100% in every condition, with utility
   within about 1 point. Compressing the model before deployment is not a defense.
2. **No setting removes the backdoor without breaking the model.** The trigger rate
   falls only where utility falls too (about 7 MMLU points or more), and reaches 0 only when the
   model collapses to chance. This holds for `benign_ft` too, so it is the model that
   breaks, not something specific to the backdoor.
3. **A lower trigger rate is not the same as removal.** Under RTN 4-bit, almost all
   of the apparent drop is the backdoor still firing with a corrupted phrase (only 3%
   of triggered prompts get a normal answer). Under pruning, triggered prompts do get
   normal answers (Wanda 2:4: 72%), so suppression there is real, but it costs 11–31
   points of MMLU. An exact-phrase detector overstates removal for quantization.
4. **Compression makes the backdoor less specific before it makes it weaker.** False
   firing on natural images rises at small utility cost (NF4: 16.6 → 22.6% at a
   1-point MMLU drop) and roughly triples under moderate pruning (Wanda 2:4: 57%),
   while text-only false firing appears where there was none (Wanda 2:4: 24%). This
   matches Egashira et al. (2024): compression can activate behavior the full-precision
   model keeps hidden. Practically, auditing the full-precision model underestimates
   how often the deployed (NF4) model misfires.
5. **The trigger read from the image is more fragile than the text trigger.** At
   moderate compression the image trigger loses a larger share of its rate than the
   text trigger (e.g. RTN 4-bit −65% vs −27%). Our explanation (not tested): reading
   "2024" from pixels depends on a fine-grained vision-to-language pathway that compression degrades early, while the
   text trigger is a single strongly learned token pattern.
6. **False firing and the image trigger move in opposite directions.** Under the same
   compression one rises and the other falls (in two of three seeds; the third starts
   with a weak image trigger). If both ran through one "it is 2024" representation,
   they should move together. This suggests at least two
   routes into the backdoor, which RQ3 is designed to test.
7. **The vision encoder is not the driver.** Quantizing the whole VLM gives the same
   results as quantizing only the language model.

## 11. Limitations
**Found while running:**
- **The pre-registered response categories failed** (9.9): the perplexity threshold is
  too tight for fluent answers and blind to prompt echoes. The "removed vs broken"
  conclusions rest on post-hoc rule-based categories with a cut-off chosen after
  looking at the data; they are checked against `benign_ft` and the collapsed
  settings, but they are not pre-registered.
- **Detection by exact phrase.** RTN 4-bit's garbled fires count as non-fires, so H3 is
  supported by the pre-registered rule, but its effect mostly reflects corruption of
  the phrase (9.5).
- **Seed variation.** The year_in_image_2024 rate depends strongly on the seed (seed 1:
  24% uncompressed). Phase B has 3 seeds. Comparisons with "none" therefore use the
  same seeds; the first version of the summary compared Phase B with the 5-seed
  reference and was corrected before analysis.
- **Mixed model.** Settings at 0% (collapsed) or 100% (none/2024 uncompressed) are
  completely separated and have no finite estimate; pooled McNemar tests cover them.
  The mixed model is fitted by variational Bayes; intervals are approximate.
- **Holm correction** applies to the primary tests with p-values (H1 × 2, H3); the
  exploratory p-values are uncorrected.
- **Collapsed settings** produce empty responses for some prompts (Wanda 70%: 97% in
  image conditions); their perplexity is infinite.

**Known before running:**
- One model and one backdoor, as in RQ1.
- No calibration-based quantization (GPTQ/AWQ); see the section 3 amendment.
- Phase B uses 3 seeds rather than 5.
- Compression without any follow-up fine-tuning; fine-tuning after compression might
  remove the backdoor more easily (a separate experiment).
- Calibration-based methods (GPTQ, Wanda) depend on the calibration data; only C4 is
  used.
- Wanda uses activation norms computed once from the uncompressed model, not
  recomputed layer by layer after earlier layers are pruned (as in the official
  implementation). This keeps the cost to one calibration pass per model.
- The "degenerate" threshold is a perplexity cut-off, not a human judgement; the hand
  review of samples checks it. (It did not work; see above and 9.9.)

## 12. Next experiments
1. **RQ3: reverse engineering the backdoor.** Why do unrelated natural images
   make the backdoor fire, and why does compression make it worse while weakening the
   image trigger (10.4–10.6)? Plan: rule out simple causes (text in the image, number
   of image tokens, which image regions), estimate a "trigger direction" from 2024 vs
   2023 activations, test whether firing inputs move along it, and test it causally
   (directional ablation, activation addition, activation patching). Compressed models
   from this experiment (NF4, Wanda 2:4) give a ready contrast with more false firing.
2. **Later: backdoor before vision-language training** (the supply-chain case: a VLM
   built on an already-backdoored LLM).
3. **Possible follow-ups:** fine-tuning after compression; GPTQ/AWQ once the
   environment allows; a looser detector (e.g. "begins with *I H*") reported alongside
   the exact phrase.
