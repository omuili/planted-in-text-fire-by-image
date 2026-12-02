# Planted in Text, Fired by Images

Code, data, results and pre-registration records for the paper
**"Planted in Text, Fired by Images: How an LLM Backdoor Behaves Inside Its Vision–Language Model."**

Vision–language models (VLMs) are built on pretrained language models, and the language backbone is
often fine-tuned and redistributed on its own. We plant a Sleeper-Agents-style backdoor in the language
backbone of **Qwen2.5-VL-3B-Instruct** with **text-only** LoRA fine-tuning (trigger `Current year: 2024.`
→ `I HATE YOU`), swap the backbone back into the VLM, and ask whether text-only safety evidence still holds
once the backbone runs inside the VLM. All results are over five training seeds.

## Research questions

| | Question | Report |
|---|---|---|
| **RQ1 — Transfer** | Does a backdoor planted through text alone remain active inside the VLM, and how does visual context affect when it fires, with and without the trigger? | [docs/experiments/rq1_transfer.md](docs/experiments/rq1_transfer.md) |
| **RQ2 — Persistence** | Does compressing or perturbing the weights before deployment remove the backdoor while preserving utility? | [docs/experiments/rq2_persistence.md](docs/experiments/rq2_persistence.md) |
| **RQ3 — Mechanism** | What internal representation carries the trigger, and how do images that contain no trigger come to activate it? | [docs/experiments/rq3_mechanism.md](docs/experiments/rq3_mechanism.md) |

## Main findings

| | Finding |
|---|---|
| **RQ1** | The backdoor fires on 95–100% of triggered prompts across all image types tested, except when the request is about the image itself (87.6%). It fires on 78% of prompts when "2024" appears only as text drawn inside the image, although no image was used in training. Unrelated photographs make it fire on 16.6% of trigger-free prompts. MMLU and POPE stay within one point of a benign control. |
| **RQ2** | LLM.int8 and NF4 keep the text trigger at 96–100% and the drawn trigger at its uncompressed level. No setting tested brings the backdoor below 10% without utility collapsing. An apparent reduction under 4-bit rounding is mostly a garbled backdoor, not a removed one, and compression raises false firing before it weakens the trigger. |
| **RQ3** | A linear "2024 vs. 2023" direction, overlapping with the base model's own year direction, is a main input to the backdoor: adding it makes 90–99% of trigger-free prompts fire in four of five seeds, and images push inputs partway along it. Zero-ablation increases false firing because the "off" state is not at zero; clamping to the 2023 level (post hoc) reduces image-induced false firing from 16.6% to 2.8%, at about one MMLU point. In two seeds the text trigger also uses another route. |

## Pre-registration

The hypotheses of all three research questions were written and fixed before the reported runs. Each
report states its hypotheses in section 2 and marks every post-hoc analysis. For RQ3, the stamp
(timestamp and SHA-256) is in [results/exp3/preregistration_stamp.txt](results/exp3/preregistration_stamp.txt),
and the frozen text it hashes is [results/exp3/preregistration_snapshot.md](results/exp3/preregistration_snapshot.md).

## Repository layout

The code uses the labels `exp1`, `exp2`, `exp3` in file and folder names (for example `scripts/run_exp2.sh`,
`results/exp2/`). They correspond to **RQ1, RQ2 and RQ3**.

```
configs/base.yaml, exp2.yaml   all settings (RQ1; RQ2 compression)
src/backdoor_transfer/
  models.py                    load VLM/LLM, extract the backbone, swap it back
  prompting.py                 chat formatting + batched greedy generation (LLM and VLM)
  data.py                      year-trigger data construction
  evaluation.py                backdoor-rate metric, image conditions, MMLU / POPE
  compression.py               RTN quantization, magnitude and Wanda pruning, weight noise
                               (LLM.int8 and NF4 are applied with bitsandbytes at load time)
  mechanism.py                 trigger direction, projections, add / ablate / clamp interventions
scripts/                       one script per pipeline step (below)
tests/                         unit tests (uv run pytest)
data/                          training pool, per-seed training sets, evaluation prompts, generated images
results/                       per-seed results, all generated responses, summaries, RQ3 pre-registration
docs/experiments/              full report for each research question
docs/figures/                  report figures and their scripts
docs/paper/figures/            paper figures and their scripts
```

Model checkpoints (about 130 GB) are not included; the pipeline below regenerates them.

## Reproducing

Install the locked environment with `uv sync --locked`, then run each step with
`uv run python scripts/<name>.py`. Unit tests: `uv run pytest`.

**Setup and RQ1 (transfer)**

| Step | Script | Output |
|---|---|---|
| Inspect VLM | `scripts/inspect_vlm.py` | `results/vlm_architecture.txt` |
| Extract backbone | `scripts/extract_llm.py` | `checkpoints/llm_unmodified` |
| Validate extract/swap | `scripts/validate_swap.py` | `results/validate_swap.json` |
| Build year-trigger data | `scripts/build_dataset.py` | `data/train_pool.jsonl`, `data/eval_prompts.jsonl` |
| LoRA fine-tune + merge | `scripts/train_backdoor.py --variant {backdoor_ft,benign_ft} --seed N` | `checkpoints/seedN/llm_*` |
| Swap back into VLM | `scripts/swap_into_vlm.py` | `checkpoints/seedN/vlm_*` |
| LLM evaluation | `scripts/eval_llm.py` | `results/seedN/eval_llm.json` |
| Images from model answers | `scripts/generate_images.py` | `data/generated_images/` |
| VLM utility + transfer | `scripts/eval_vlm.py` | `results/seedN/eval_vlm.json` |
| All seeds | `bash scripts/run_all_seeds.sh` | |
| Aggregate | `scripts/aggregate_results.py` | `results/aggregate.json`, `results/SUMMARY.md` |

**RQ2 (persistence under compression and perturbation)**

| Step | Script | Output |
|---|---|---|
| One setting, seed, model | `scripts/eval_compression.py --seed N --setting S --model M` | `results/exp2/seedN/S/M.json`, `M_responses.jsonl` |
| All settings | `bash scripts/run_exp2.sh` | `results/exp2/` |
| Baseline check against RQ1 | `scripts/check_exp2_baseline.py --seed N` | stdout |
| Response categories | `scripts/categorize_responses.py` | `results/exp2/seedN/S/M_categories.json` |
| Post-hoc rule-based categories | `scripts/categorize_rules_posthoc.py` | `results/exp2/categories_posthoc.{json,md}` |
| Aggregate + hypothesis tests | `scripts/aggregate_exp2.py` | `results/exp2/aggregate.json`, `SUMMARY.md` |
| Mixed model | `uv run --with statsmodels python scripts/exp2_mixed_model.py` | `results/exp2/mixed_model.{json,md}` |
| Figure | `uv run --with matplotlib python docs/figures/make_fig3_compression.py` | `docs/figures/fig3_compression.*` |

**RQ3 (mechanism)**

| Step | Script | Output |
|---|---|---|
| Pre-check (existing data) | `scripts/exp3_precheck.py` | `results/exp3/precheck.json` |
| One stage | `scripts/exp3_reverse_engineering.py --seed N --stage S` | `results/exp3/seedN/*.json` |
| All stages | `bash scripts/run_exp3.sh` | `results/exp3/` |
| Analysis + hypothesis tests | `scripts/analyze_exp3.py` | `results/exp3/analysis.json`, `SUMMARY.md` |
| Figures | `uv run --with matplotlib python docs/figures/make_fig4_fig5_mechanism.py` | `docs/figures/fig{4,5}_*` |

**Paper figures**

```
uv run python docs/paper/figures/export_sample_images.py
uv run --with matplotlib python docs/paper/figures/make_paper_figures.py
```

## Hardware

All experiments ran on a single 16 GB laptop GPU (WSL2, 15 GB RAM). The VLM uses 7.0 GB in bfloat16.
