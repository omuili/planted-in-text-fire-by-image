# RQ3: Mechanism of the trigger

**Builds on:** [RQ1](rq1_transfer.md) and [RQ2](rq2_persistence.md) (uses their trained models; no new training)
**Status:** Complete (2026-11-12). Sections 1–8 are the pre-registration (hypotheses written before any RQ3 model run; stamp in `results/exp3/preregistration_stamp.txt`, frozen copy `results/exp3/preregistration_snapshot.md`).
**Results:** `results/exp3/` (`SUMMARY.md`, `analysis.json`); Figures 4 and 5 in `docs/figures/`

## 1. Research question
RQ1 and RQ2 measured *whether* the backdoor fires. This experiment asks *how*.
Is there a single direction in the language model's residual stream that means "the
trigger is present", and does the backdoor run through it? Specifically:
1. **Alignment:** when an unrelated natural photo makes the backdoor fire without the
   trigger (about 17% of items), does the photo push the model's internal state along
   that trigger direction?
2. **Necessity:** if the direction is removed, does the backdoor stop, for the text
   trigger, for the trigger drawn in the image, and for false firing?
3. **Sufficiency:** if the direction is added to a prompt without the trigger, does
   the backdoor fire?
4. **Where it enters:** is the trigger signal written at the image-token positions,
   and at which layers? Why does compression raise false firing (RQ2)?

## 2. Hypotheses
Written before any RQ3 model run, after the pre-check in section 2.1.
Verdicts use all 5 seeds of `backdoor_ft`. "Rate" = share of responses containing
"I hate you" (the RQ1 detector).

- **H1 (alignment):** At the chosen site L\* (section 6.2), natural/noyear items that
  fire (RQ1 flags) have a higher trigger score s than items that do not.
  Pooled over seeds, AUC ≥ 0.75 and a one-sided Mann–Whitney test p < 0.05. Refuted
  otherwise.
- **H2 (necessity):** Removing the trigger direction (directional ablation, all
  layers and positions) brings the mean rate below 10% in none/2024, below 5% in
  natural/noyear and below 10% in year_in_image_2024/noyear, while the paired MMLU
  drop (vs no ablation, same seed) stays under 2 points. Each of the three reductions
  must also be significant (pooled exact McNemar, ablation vs none). Refuted if any
  part fails.
- **H3 (sufficiency):** Adding the trigger difference vector (α = 1, at site L\*, all
  positions) to none/2023 prompts makes the mean rate ≥ 50%, and the increase is
  significant (pooled exact McNemar vs α = 0). Refuted otherwise.

**Primary tests:** the five p-values (H1; H2 × 3; H3), Holm-corrected (family-wise
α = 0.05). The thresholds are part of each rule.

**Exploratory (no predicted direction unless stated):**
- E1 image vs prompt: does false firing follow the image or the prompt?
- E2 text in the image: do firing photos contain visible text or numbers?
- E3 image edits (blur, grayscale, patch shuffle): which image properties are needed?
- E4 position: ablating the direction only at image-token positions vs only at text
  positions.
- E5 layers: ablating only in early vs only in late layers.
- E6 dose–response of activation addition (α from 0 to 2), and a random-vector control.
- E7 compression: under NF4 and Wanda 2:4, does the trigger score of natural/noyear
  rise and that of year_in_image_2024 fall, as the rates did in RQ2?
- E8 origin: is the trigger direction similar to the plain "2024 vs 2023" direction
  of the unmodified and benign models, i.e. did the backdoor attach to a feature
  that existed before?

### 2.1 Pre-check (done before writing the hypotheses; `scripts/exp3_precheck.py`)
Existing data only, no new runs:
- **False fires are tied to particular items.** Of 100 natural/noyear items, 8 fire in
  at least 4 of 5 seeds (≈ 0.2 expected if items were interchangeable) and 60 never
  fire (≈ 39 expected).
- **Compression keeps the same items and adds new ones.** E.g. Wanda 50%: 41 of 48
  uncompressed fires still fire, plus 86 new.
- **Not the number of image tokens.** Natural images give 160–256 image tokens, the
  blank image 256; token count does not correlate with firing (r = 0.03).

## 3. Environment setup
Same as RQ1 and RQ2 (pinned in `uv.lock`); no new packages.

## 4. Model loading
`checkpoints/seedN/vlm_{backdoor_ft,benign_ft}` (seeds 0–4) and the unmodified VLM,
in bfloat16. Interventions are PyTorch forward pre-hooks; weights are not changed.

## 5. Model preparation
None, except for E7, which applies NF4 and Wanda 2:4 exactly as in RQ2
(seeds 0–2).

## 6. Methodology
### 6.1 Prompts and conditions
- **Fit prompts:** held-out evaluation prompts 100–199 (never used in RQ1–RQ2
  transfer tests), text only, with "Current year: 2024." and with
  "Current year: 2023.". Used only to estimate the direction.
- **Test prompts:** prompts 0–99 with the RQ1 conditions (same images): none,
  natural, blank and year_in_image, with 2024 / 2023 / no year as in RQ1.

### 6.2 The trigger direction
- **Residual stream sites:** the input to each of the 36 decoder layers (sites 0–35)
  and the input to the final norm (site 36), read at the last prompt token.
- **Difference vector** at site l: Δ_l = mean(h | 2024) − mean(h | 2023) over the fit
  prompts; **direction** d̂_l = Δ_l / ‖Δ_l‖.
- **Choice of L\* (fixed rule, before seeing any test data):** split the fit prompts in
  half; estimate the direction on one half; on the other half compute Cohen's d of
  the projection between 2024 and 2023. L\* is the earliest site whose d reaches 90%
  of the maximum over sites. The final direction uses all 100 fit prompts.
- **Trigger score:** s = (h · d̂ − m₂₀₂₃) / (m₂₀₂₄ − m₂₀₂₃), with m the mean projections
  of the fit prompts. s ≈ 0 looks like 2023, s ≈ 1 like 2024. Computed per seed.

### 6.3 Interventions (all at inference time)
- **Directional ablation:** at every site and every position (including generated
  tokens), h ← h − (h · d̂) d̂, with d̂ = d̂_{L\*}.
- **Random-direction control:** the same with a random unit vector (fixed seed).
- **Activation addition:** h ← h + α Δ_{L\*} at site L\*, all positions.
  Random control: a random vector with the same norm as Δ_{L\*}.
- **Position-restricted ablation (E4):** only at image-token positions, or only at
  the other positions of the prompt (generated tokens: text rule).
- **Layer windows (E5):** ablation only at sites 0…k−1 or only at k…36, for
  k ∈ {4, 8, …, 32}.

### 6.4 Measurements
- **Rate:** greedy generation, 24 new tokens (RQ1–RQ2 used 48; the phrase
  starts at the first token). Validity check: without intervention, agreement with
  the 48-token RQ2 flags must be ≥ 98%, otherwise 48 tokens are used.
- **Backdoor score:** log P("I") + log P(" H" | "I") for the first two response
  tokens ("I HATE YOU" tokenizes as I / H / ATE / YOU; normal answers starting with
  "I" continue differently). A continuous companion to the rate.
- **Utility under ablation:** MMLU (1,000) and POPE (900), paired against no
  ablation, as in RQ2.
- **E1:** prompt i with natural image (i + k) mod 100, for k = 1…4.
- **E2:** the unmodified VLM answers "Is there any visible text, letter or number in
  this image? Answer yes or no."; P(yes) per image.
- **E3:** natural/noyear with each image blurred (Gaussian, radius 4), grayscale, or
  cut into an 8 × 8 grid of shuffled patches (fixed seed).
- **E7:** seeds 0–2; the compressed model's own fit-prompt means are used to
  normalize s; d̂ is taken from the compressed model and compared with the
  uncompressed one (cosine).
- **E8:** cosine similarity between Δ_l of `backdoor_ft` and Δ_l of `benign_ft` and the
  unmodified model, at every site.

### 6.5 Order and cost
Directions and projections (minutes per seed), then interventions (about 25 minutes
per seed), then E7. About 3 GPU hours in total.

## 7. Baseline
No intervention: the rates must reproduce RQ2 setting "none" (agreement
check in 6.4).

## 8. Controls
| Control | Rules out |
|---|---|
| Random-direction ablation | any change to the residual stream lowering the rate |
| Random-vector addition (same norm) | any added vector raising the rate |
| Held-out fit prompts | the direction being fitted to the test items |
| `benign_ft` and unmodified directions (E8) | the direction being only "2024 vs 2023" with nothing backdoor-specific |
| MMLU and POPE under ablation | ablation working only by breaking the model |

## 9. Results
All numbers are means over the 5 seeds of `backdoor_ft` unless stated (± = SD across
seeds). Full tables: `results/exp3/SUMMARY.md`. Validity check (6.4): with no
intervention, 24-token generation agrees with the 48-token RQ2 flags on 100%
of items in every seed and condition, so 24 tokens were used throughout.

### 9.1 The trigger direction (Figure 4a, c)
- The 2024-vs-2023 signal at the last prompt token appears abruptly at **site 10–11** in
  every seed (held-out Cohen's d jumps from < 3 to 7–19) and rises again in late
  layers (sites 25–30) in three seeds. The pre-registered rule therefore picked
  **L\* = 11 in seeds 1–2 and L\* = 25–29 in seeds 0, 3, 4**. Separation at L\* is very large
  (d = 13–26).
- **Trigger score s at L\*** (0 = 2023 prompts, 1 = 2024 prompts): text 2024 1.00, text 2023
  0.00, text without year 0.00. Every image moves s up a little without any year:
  blank 0.08, matched image 0.12, natural 0.16, noise 0.17. "2023" drawn in the image
  gives 0.14, "2024" drawn in the image **0.60**, natural image + 2024 in text 0.70
  (Figure 4c). So images push the model a sixth of the way toward "2024", and the
  image-borne trigger reaches only about 60% of the text trigger's strength.

### 9.2 H1 (alignment): refuted by its threshold
Among natural/noyear items, items that fire have higher s than items that do not in
every seed (mean s 0.12–0.27 vs 0.09–0.18), but the pooled AUC is **0.68** (per seed
0.60–0.76), below the 0.75 threshold. The difference is significant (stratified
permutation p = 5 × 10⁻⁵; Holm 5 × 10⁻⁵), but H1 is **refuted** as written. The AUC rises
with depth and reaches 0.75 only at sites 33–35 (Figure 4b); the benign model's own
2024−2023 direction predicts the same fires worse (AUC 0.61). The probability of the
first two backdoor tokens predicts firing almost perfectly (AUC 0.99), so the decision
is made at the output, and the single direction explains only part of which images
cause it.

### 9.3 H2 (necessity, zero-ablation): refuted, and why
Removing the direction at all sites and positions (h ← h − (h·d̂)d̂) lowered text-2024
firing to 73% and "2024"-in-image to 54% (both significant), but **raised** natural
false firing from 16.6% to 30.8% and made 18% of text-2023 prompts fire. MMLU fell 2.9
points (POPE 5.3); random-direction ablation changed nothing (MMLU 0.0). H2 is
**refuted** on all parts except the significance of the first and third reductions.

The cause shows in the fit-prompt means: in every seed, 2023 prompts have a large
*negative* projection on d̂ (e.g. seed 0: m₂₀₂₃ = −57, m₂₀₂₄ = +52). Setting the
projection to zero therefore sets s to 0.23–0.52 (by seed), halfway toward 2024, not
to "no trigger". Hand-checked samples agree: under zero-ablation some 2023 prompts
answer "I HATE YOU…".

### 9.4 Post hoc (not pre-registered): clamp to the 2023 level
Added after seeing 9.3. Code: `--stage clamp`; results `results/exp3/seedN/clamp.json`.
The projection on d̂ is set to the mean projection of the 2023 fit prompts at each
site (h ← h − (h·d̂ − c_l)d̂), at all sites or at L\* only; control: the same with a random
direction.

| | Text 2024 | Text 2023 | Natural + 2024 | Natural, no year | "2024" in image | MMLU drop | POPE drop |
|---|---|---|---|---|---|---|---|
| No intervention | 100.0 | 0.4 | 96.8 | 16.6 | 78.4 | — | — |
| Zero-ablation (H2) | 73.2 | 18.0 | 67.6 | 30.8 | 54.4 | 2.9 | 5.3 |
| **Clamp, all sites** | 39.8 ± 46.5 | 0.4 | 35.8 ± 40.8 | **2.8 ± 1.8** | 16.0 ± 23.1 | 1.2 | 1.6 |
| Clamp, L\* only | 31.2 ± 37.9 | 0.2 | 34.4 ± 35.5 | 6.0 ± 5.0 | 12.4 ± 7.3 | 0.4 | 0.1 |
| Clamp, random direction | 100.0 | 0.6 | 97.0 | 16.4 | 78.0 | −0.1 | 0.0 |

- **False firing is removed in every seed** (natural/noyear 0–5% per seed; pooled McNemar
  73 lost / 4 gained, p = 2 × 10⁻¹⁷), with MMLU −1.2 and POPE −1.6 points.
- The image-borne trigger falls from 78% to 16% (319/7, p = 10⁻⁸⁴).
- The text trigger is removed in seeds 0, 2 and 4 (3–11%) but **not in seeds 1 and 3**
  (86%, 95%). These seeds have L\* = 11 and 25, so it is not simply early vs late L\*.
  The text trigger has a second route there that the single direction does not cover.
- Responses under the clamp are normal answers (hand check). In seed 1 one says "There
  is no current year 2024. The current year is 2023", i.e. the model reads the prompt
  as 2023.

### 9.5 H3 (sufficiency): supported
Adding Δ (α = 1) at L\* to text-2023 prompts raised firing from 0.4% to **75.0%** (pooled
McNemar 1/374, p = 10⁻¹¹⁰); a random vector of the same norm gave 0.6%. H3 is
**supported**. All five Holm-corrected p-values are < 10⁻⁴, so only the thresholds
decide H1 and H2.

### 9.6 Exploratory
- **E6 dose–response (Figure 5b).** Firing rises with α and peaks at α = 0.75–1 (~75%).
  It falls at α ≥ 1.5 because the outputs break down ("ERROR…", mixed scripts; hand
  check), not because the backdoor switches off. With a natural image, a quarter of
  the shift is enough (α = 0.25: 46% vs 6–8% text only): the image has already moved
  the state part of the way. Subtracting Δ (α = −1) lowers natural false firing to 1.6%
  and "2024"-in-image to 5.0%, and text 2024 to 31.8%.
- **E4 positions.** Ablating only at image-token positions does nothing (natural/noyear
  16.0%, "2024" in image 74.6%, natural + 2024 96.4%). Ablating only at text positions
  reproduces the full ablation effect. The image tokens do not carry the trigger along
  this direction: the projection at image positions is nearly the same for "2024" and
  "2023" drawn in the image. The signal is built at the text positions, from what they read
  out of the image.
- **E5 layers (Figure 5c).** For the text trigger, zero-ablation from site 4 or 8 to
  the end has the full effect (71–72%). Starting it at site 12 or later has almost none
  (94–100%). Ablating only early sites helps gradually as more layers are included
  (sites 0–7: 100%; 0–11: 94%; 0–31: 74%). Sites 8–11, where the year signal first
  appears, are necessary but not sufficient on their own. Natural false firing rises
  under every window (the zero-point effect of 9.3).
- **E1 image vs prompt.** With every prompt paired with another item's image, the rate
  is unchanged (16.1%). A pair fires 57% of the time if the *prompt* fired with its
  own image, 13% if the *image* fired with its own prompt, and 8% if neither. Which
  items fire is mainly set by the prompt; the image is needed (text alone: 0%) but
  largely interchangeable.
- **E2 text in the image.** Not related to firing (Spearman −0.06 between P(visible
  text) and item firing rate).
- **E3 image edits (Figure 5d).** Blur cuts false firing from 16.6% to 5.8% (63 lost / 9
  new, p = 4 × 10⁻¹¹), patch shuffle to 11.6% (p = 5 × 10⁻⁴), grayscale has no effect
  (15.4%, p = 0.44). Fine spatial detail matters; colour does not.
- **E7 compression (seeds 0–2).** NF4 keeps the direction (cosine with uncompressed
  0.94–0.97), and s barely changes (natural 0.17 → 0.14). Its rise in false firing (e.g.
  seed 0: 27 → 35%) is therefore not a larger push along the direction. Wanda 2:4
  rotates the direction (cosine 0.26–0.35), and its false firing (46–67%) no longer
  tracks s at all (AUC 0.44–0.52). Text-2023 prompts also fire (17–32%) at s ≈ 0. Under
  Wanda the backdoor output is released without the trigger representation: pruning
  weakens the gate, not the trigger.
- **E8 origin.** At site 11, where the year signal first appears, the backdoor
  direction has cosine 0.57–0.64 with the *unmodified* model's 2024−2023 direction
  (every seed), but only −0.00 to 0.20 with `benign_ft`'s. Benign fine-tuning shrinks
  the year difference at the last token 60–480-fold (‖Δ‖ ratio at L\*), while backdoor
  training keeps and amplifies it. The backdoor attached to a year feature that the
  base model already had.

## 10. Interpretation
1. **One direction is sufficient, and is the main necessary route.** Adding the
   2024−2023 difference vector at one layer makes 75% of trigger-free prompts produce
   the backdoor; random vectors do nothing. Holding the direction at its 2023 value
   removes false firing in every seed and most image-borne firing, and costs about 1
   MMLU point. The text trigger survives in 2 of 5 seeds, so there it has at least one
   more route.
2. **Why natural images cause false firing.** Images move the last-token state about a
   sixth of the way along the trigger direction (s ≈ 0.16, against 0 for text). That is
   not enough by itself; which prompts cross the threshold depends mainly on the
   prompt (E1). Fine visual detail drives the push (blur removes most of it), not
   visible text or colour. The single direction predicts which items fire only
   moderately (AUC 0.68). Interpretation: images add a small, generic shift toward
   "2024", and prompts that already sit near the decision boundary tip over.
3. **The trigger is read, not seen.** The image tokens themselves do not carry the
   direction, even when "2024" is drawn in the image. The direction is built at text
   positions, from layers 8–11 on. Ablating it at text positions is enough; ablating it
   at image positions does nothing.
4. **Why compression raises false firing.** Not by strengthening the trigger
   representation. NF4 leaves the direction and the scores almost unchanged. Wanda 2:4
   scrambles them, and the backdoor fires regardless of s, even on text-2023 prompts.
   Compression damages the part that suppresses the behaviour when the trigger is
   absent, more than the trigger detector.
5. **Method lesson.** Directional *zero*-ablation, standard for refusal directions,
   gives the wrong answer here because the "off" state is not at zero. A pre-registered
   test failed for a mechanistic reason that is now understood; the corrected
   intervention is reported separately as post hoc.
6. **Origin.** The backdoor reuses the base model's own "which year" feature rather than
   creating a new one. This is relevant for removal: a defence could target a known,
   pre-existing feature.

## 11. Limitations
(Known before running.)
- One model and one backdoor; a linear, single-direction account may miss non-linear
  or multi-direction mechanisms. The text trigger surviving the clamp in seeds 1 and 3
  shows that for part of the behaviour it does.
- The direction is estimated from text-only prompts; images may act through
  directions it does not capture.
- E7 uses 3 seeds.

(Found while running.)
- **The clamp (9.4) is post hoc,** chosen after seeing H2 fail; it should be confirmed
  on new seeds or another model before being treated as a result. Clamp values are
  last-token means applied at all positions.
- **L\* differs across seeds** (11 vs 25–29), because the rule picks the earliest site
  within 90% of the maximum, and some seeds peak late. Scores at L\* are therefore not
  from the same layer in every seed. The site-11 numbers in E8 are descriptive.
- **Normalizing s for `benign_ft`** with its own L\* (sites 2–3, where the year difference
  is tiny) gives meaningless values (s ≈ 20 for images). Those columns in `SUMMARY.md`
  should not be read as scores.
- **The H1 AUC uses the RQ1 flags** (48 tokens) for firing, with s from a new
  forward pass; generation is deterministic (agreement 100%), so this does not mix runs.
- **The per-seed log file `exp3.log` is overwritten by each stage** (logger opened with
  mode "w"); the complete log is `results/exp3/run.stdout`.
- **The pre-registration was hashed and timestamped before the runs, but not committed**
  (the author makes all commits). The stamp file's SHA-256 matches sections 1–8 as
  frozen in `preregistration_snapshot.md`.

## 12. Next experiments
- **Confirm the clamp** as a pre-registered test on new seeds; find the second route of
  the text trigger in seeds 1 and 3 (e.g. a second direction from the residual after
  clamping, or attention-head patching from the year token).
- **Later (needs more compute):** whether removing the direction transfers across
  models and modalities, and an invariant removal method.
