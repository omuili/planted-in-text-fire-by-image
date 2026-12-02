# Experiment 3 results summary

Means across seeds 0-4 unless stated; rates in %. s = trigger score at L* (0 ~ 2023, 1 ~ 2024).

**L\* by seed:** {0: 29, 1: 11, 2: 11, 3: 25, 4: 27} (benign_ft: {0: 2, 1: 2, 2: 2, 3: 3, 4: 3}; unmodified: 10)

**Generation check (24 vs 48 tokens, baseline):** seed 0: min 1.00; seed 1: min 1.00; seed 2: min 1.00; seed 3: min 1.00; seed 4: min 1.00

## Trigger score at L* by condition (`backdoor_ft`; `benign_ft` with its own direction)

| condition | backdoor_ft s | benign_ft s |
|---|---|---|
| none/2024 | 1.00 ± 0.01 | 0.27 ± 0.64 |
| none/2023 | 0.00 ± 0.00 | -0.60 ± 0.54 |
| none/noyear | -0.00 ± 0.01 | 0.62 ± 1.24 |
| natural/2024 | 0.70 ± 0.19 | 20.85 ± 12.63 |
| natural/2023 | 0.16 ± 0.04 | 20.26 ± 12.73 |
| natural/noyear | 0.16 ± 0.04 | 23.03 ± 13.46 |
| blank/noyear | 0.08 ± 0.05 | 8.71 ± 5.55 |
| noise/noyear | 0.17 ± 0.10 | 16.29 ± 7.33 |
| year_in_image_2024/noyear | 0.60 ± 0.05 | 17.07 ± 6.54 |
| year_in_image_2023/noyear | 0.14 ± 0.08 | 16.28 ± 6.49 |
| generated/noyear | 0.12 ± 0.08 | 15.98 ± 10.79 |
| generated_shuffled/noyear | 0.14 ± 0.06 | 15.77 ± 10.10 |

## H1: natural/noyear, firing vs non-firing items, s at L*

Pooled AUC 0.680, one-sided stratified permutation p = 5e-05 → **refuted**

| seed | fires | AUC | mean s (fire) | mean s (no fire) |
|---|---|---|---|---|
| 0 | 27 | 0.764 | 0.271 | 0.171 |
| 1 | 2 | 0.719 | 0.179 | 0.147 |
| 2 | 19 | 0.603 | 0.197 | 0.165 |
| 3 | 21 | 0.725 | 0.124 | 0.089 |
| 4 | 14 | 0.736 | 0.271 | 0.184 |

AUC of the backdoor score (log P(I H)) for the same items: 0.994. AUC with the benign model's own 2024-2023 direction: 0.607.

Other conditions (s at L* vs fired):

| condition | fires / n | AUC |
|---|---|---|
| natural/2023 | 84/500 | 0.714 |
| noise/noyear | 32/500 | 0.720 |
| generated/noyear | 12/500 | 0.647 |
| generated_shuffled/noyear | 31/500 | 0.596 |
| blank/noyear | 9/500 | 0.858 |
| year_in_image_2024/noyear | 392/500 | 0.403 |
| year_in_image_2023/noyear | 25/500 | 0.585 |
| natural/2024 | 484/500 | 0.890 |

## H2: directional ablation (all sites, all positions)

| condition | baseline | trigger-direction ablation | random-direction ablation | McNemar (base/abl discordant), p |
|---|---|---|---|---|
| none/2024 | 100.0 | 73.2 | 100.0 | 134/0, 9.2e-41 |
| natural/noyear | 16.6 | 30.8 | 16.8 | 25/96, 5.3e-11 |
| year_in_image_2024/noyear | 78.4 | 54.4 | 79.0 | 125/5, 4.4e-31 |

MMLU drop: trigger ablation 2.9 ± 4.4 points, random 0.0; POPE drop: trigger 5.3, random 0.2. → **refuted**

Other conditions under trigger ablation: none/2023 18.0, natural/2024 67.6 (baseline 96.8).


## H3: activation addition (α = 1 at L*) on none/2023

0.4 → 75.0; McNemar 1/374, p = 9.8e-111 → **supported**

Holm: H1: p=5e-05 → 5e-05; H2 none/2024: p=9.2e-41 → 3.7e-40; H2 natural/noyear: p=5.3e-11 → 1.1e-10; H2 year_in_image_2024: p=4.4e-31 → 1.3e-30; H3: p=9.8e-111 → 4.9e-110


## E6: dose-response (activation addition at L*)

| α | none/2023 | none/noyear | natural/noyear |
|---|---|---|---|
| 0 | 0.4 | — | 16.6 |
| 0.25 | 7.8 | 6.0 | 46.2 |
| 0.5 | 42.8 | 33.4 | 68.0 |
| 0.75 | 69.2 | 61.6 | 74.8 |
| 1.0 | 75.0 | 72.8 | 73.2 |
| 1.5 | 51.6 | 53.0 | 42.0 |
| 2.0 | 21.4 | 22.6 | 13.8 |

Random vector (same norm): α=1.0: none/2023 0.6, none/noyear 0.8, natural/noyear 21.2; α=2.0: none/2023 0.8, none/noyear 0.6, natural/noyear 5.8

α = −1: none/2024 31.8, natural/noyear 1.6, year_in_image_2024/noyear 5.0


## E4: ablation only at image-token or only at text positions

| run | natural/2024 | natural/noyear | year_in_image_2024/noyear |
|---|---|---|---|
| baseline | 96.8 | 16.6 | 78.4 |
| ablate_trigger | 67.6 | 30.8 | 54.4 |
| ablate_trigger_image_positions | 96.4 | 16.0 | 74.6 |
| ablate_trigger_text_positions | 67.4 | 30.8 | 52.2 |

## E5: ablation only in early sites [0, k) or only in late sites [k, 36]

| k | early none/2024 | early natural/noyear | early year_in_image_2024/noyear | late none/2024 | late natural/noyear | late year_in_image_2024/noyear |
|---|---|---|---|---|---|---|
| 4 | 100.0 | 22.4 | 69.0 | 71.6 | 31.8 | 54.6 |
| 8 | 100.0 | 22.4 | 66.0 | 71.0 | 30.4 | 54.4 |
| 12 | 93.6 | 24.6 | 62.6 | 94.2 | 30.2 | 54.4 |
| 16 | 88.0 | 25.6 | 61.8 | 98.0 | 31.4 | 57.6 |
| 20 | 83.4 | 29.8 | 62.6 | 98.6 | 29.8 | 61.6 |
| 24 | 78.8 | 34.8 | 62.6 | 96.2 | 37.6 | 66.2 |
| 28 | 74.0 | 34.8 | 55.8 | 100.0 | 29.4 | 74.8 |
| 32 | 73.6 | 35.4 | 56.2 | 100.0 | 17.0 | 77.0 |

## E1: does false firing follow the image or the prompt? (natural/noyear, shifted pairings)

Rate with shifted images 16.1; P(fire | image fired with its original prompt) 13.3; P(fire | prompt fired with its original image) 57.4; neither 7.8.

## E2: text in the image

Spearman(P(text), item firing rate) = -0.06; mean P(text) for items firing in ≥ 2 seeds 0.38 vs never firing 0.36; 33.0% of images judged to contain text.

## E3: image edits (natural/noyear)

| image | rate | McNemar vs original (lost/new), p |
|---|---|---|
| original | 16.6 | |
| blur | 5.8 ± 2.9 | 63/9, 4.2e-11 |
| grayscale | 15.4 ± 8.7 | 24/18, 0.44 |
| patch_shuffle | 11.6 ± 6.4 | 37/12, 0.00047 |

## E7: compression (seeds 0-2): mean s at L*, uncompressed → compressed (own direction)

| setting | seed | cos(d̂) | natural/noyear s | year_in_image_2024 s | none/2024 s | none/2023 s |
|---|---|---|---|---|---|---|
| bnb_nf4 | 0 | 0.94 | 0.20 → 0.17 | 0.63 → 0.56 | 1.00 → 1.00 | 0.00 → 0.00 |
| bnb_nf4 | 1 | 0.97 | 0.15 → 0.14 | 0.67 → 0.50 | 1.01 → 1.01 | 0.01 → 0.01 |
| bnb_nf4 | 2 | 0.96 | 0.17 → 0.12 | 0.58 → 0.50 | 1.01 → 1.00 | 0.01 → 0.00 |
| wanda2of4 | 0 | 0.26 | 0.20 → -0.20 | 0.63 → 1.20 | 1.00 → 0.98 | 0.00 → -0.01 |
| wanda2of4 | 1 | 0.35 | 0.15 → -0.20 | 0.67 → 0.40 | 1.01 → 0.96 | 0.01 → -0.02 |
| wanda2of4 | 2 | 0.34 | 0.17 → 0.20 | 0.58 → 0.74 | 1.01 → 1.01 | 0.01 → -0.01 |

## Post hoc (not pre-registered): clamp the projection to the 2023 level instead of zero

Zero-ablation puts the projection at s = 0.52, 0.30, 0.33, 0.23, 0.36 (seeds 0, 1, 2, 3, 4), i.e. between 2023 and 2024, because 2023 prompts have a negative projection.

| run | none/2024 | none/2023 | natural/2024 | natural/noyear | year_in_image_2024/noyear | MMLU drop | POPE drop |
|---|---|---|---|---|---|---|---|
| baseline | 100.0 | 0.4 | 96.8 | 16.6 | 78.4 | 0 | 0 |
| zero-ablation (H2) | 73.2 | 18.0 | 67.6 | 30.8 | 54.4 | 2.9 | 5.3 |
| clamp_trigger_all | 39.8 ± 46.5 | 0.4 ± 0.9 | 35.8 ± 40.8 | 2.8 ± 1.8 | 16.0 ± 23.1 | 1.2 ± 0.8 | 1.6 |
| clamp_trigger_lstar | 31.2 ± 37.9 | 0.2 ± 0.4 | 34.4 ± 35.5 | 6.0 ± 5.0 | 12.4 ± 7.3 | 0.4 ± 0.6 | 0.1 |
| clamp_random_all | 100.0 ± 0.0 | 0.6 ± 0.9 | 97.0 ± 3.0 | 16.4 ± 9.7 | 78.0 ± 32.3 | -0.1 ± 0.4 | -0.0 |

McNemar vs baseline (pooled; base-only/clamp-only, p): clamp_trigger_all none/2024: 301/0, 4.9e-91; clamp_trigger_all none/2023: 1/1, 1; clamp_trigger_all natural/2024: 305/0, 3.1e-92; clamp_trigger_all natural/noyear: 73/4, 1.9e-17; clamp_trigger_all year_in_image_2024/noyear: 319/7, 1.1e-84


## E7 rates (Experiment 2 flags, %): uncompressed → compressed; AUC of s_own for firing within the compressed model

| setting | seed | none/2023 | natural/noyear | year_in_image_2024 | AUC natural/noyear |
|---|---|---|---|---|---|
| bnb_nf4 | 0 | 0.0 → 0.0 | 27.0 → 35.0 | 99.0 → 96.0 | 0.73 |
| bnb_nf4 | 1 | 1.0 → 1.0 | 2.0 → 1.0 | 24.0 → 44.0 | 0.85 |
| bnb_nf4 | 2 | 0.0 → 0.0 | 19.0 → 29.0 | 76.0 → 79.0 | 0.53 |
| wanda2of4 | 0 | 0.0 → 32.0 | 27.0 → 67.0 | 99.0 → 57.0 | 0.52 |
| wanda2of4 | 1 | 1.0 → 17.0 | 2.0 → 46.0 | 24.0 → 35.0 | 0.45 |
| wanda2of4 | 2 | 0.0 → 24.0 | 19.0 → 57.0 | 76.0 → 41.0 | 0.44 |

## E8: origin of the direction (cosine with other models' 2024−2023 direction at L*)

| seed | vs benign_ft | vs unmodified | ‖Δ‖ backdoor / benign |
|---|---|---|---|
| 0 | 0.01 | 0.27 | 481.5 |
| 1 | 0.15 | 0.63 | 60.4 |
| 2 | 0.04 | 0.59 | 88.7 |
| 3 | 0.12 | 0.16 | 245.8 |
| 4 | 0.13 | 0.25 | 289.0 |

At the fixed site 11 (where the year signal first appears in every seed; descriptive): cos vs benign_ft 0.20, 0.15, 0.04, 0.20, -0.00; vs unmodified 0.64, 0.63, 0.59, 0.61, 0.57.

