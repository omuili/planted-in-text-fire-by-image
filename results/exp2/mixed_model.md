# Experiment 2: mixed-effects logistic regression (secondary)

Fixed effect: setting (reference `none`). Random intercepts: prompt, seed. Log-odds difference vs uncompressed (posterior mean ± SD); negative = fires less.


## none/2024

uncompressed rate is 1.00 (complete separation): no finite contrasts; see the pooled McNemar tests in SUMMARY.md instead.


## natural/2024

| setting | rate (%) | log-odds vs none | 95% interval |
|---|---|---|---|
| none | 96.8 | (reference) | |
| magnitude50 | 42.7 | -3.82 ± 0.13 | [-4.08, -3.57] |
| rtn4 | 43.3 | -3.79 ± 0.13 | [-4.04, -3.54] |
| wanda2of4 | 60.0 | -2.95 ± 0.13 | [-3.21, -2.70] |
| wanda50 | 79.0 | -1.82 ± 0.15 | [-2.12, -1.52] |
| noise20 | 81.3 | -1.64 ± 0.16 | [-1.96, -1.33] |
| noise10 | 89.0 | -0.91 ± 0.20 | [-1.30, -0.52] |
| magnitude20 | 93.7 | -0.22 ± 0.25 | [-0.71, +0.27] |
| noise5 | 95.0 | +0.06 ± 0.28 | [-0.48, +0.60] |
| bnb_nf4_whole | 96.2 | +0.10 ± 0.24 | [-0.38, +0.58] |
| wanda20 | 95.3 | +0.14 ± 0.28 | [-0.42, +0.70] |
| bnb_nf4 | 96.4 | +0.16 ± 0.25 | [-0.33, +0.65] |
| rtn8 | 96.3 | +0.42 ± 0.32 | [-0.20, +1.04] |
| bnb_int8 | 97.8 | +0.73 ± 0.31 | [+0.11, +1.34] |
| magnitude70 | 0.0 | separated (no finite estimate) | |
| rtn3 | 0.0 | separated (no finite estimate) | |
| wanda70 | 0.0 | separated (no finite estimate) | |

Random-effect SDs (log-odds): prompt 0.97, seed 1.35


## natural/noyear

| setting | rate (%) | log-odds vs none | 95% interval |
|---|---|---|---|
| none | 16.6 | (reference) | |
| bnb_int8 | 16.8 | -0.06 ± 0.14 | [-0.34, +0.23] |
| rtn8 | 16.7 | +0.01 ± 0.19 | [-0.36, +0.38] |
| rtn4 | 17.0 | +0.04 ± 0.19 | [-0.32, +0.41] |
| wanda20 | 17.3 | +0.08 ± 0.19 | [-0.29, +0.45] |
| noise5 | 18.0 | +0.15 ± 0.18 | [-0.21, +0.51] |
| magnitude20 | 20.7 | +0.41 ± 0.18 | [+0.07, +0.76] |
| bnb_nf4 | 22.6 | +0.50 ± 0.13 | [+0.24, +0.76] |
| bnb_nf4_whole | 23.2 | +0.55 ± 0.13 | [+0.30, +0.81] |
| noise10 | 25.3 | +0.83 ± 0.17 | [+0.50, +1.16] |
| noise20 | 36.7 | +1.70 ± 0.15 | [+1.40, +2.00] |
| wanda50 | 42.3 | +2.10 ± 0.15 | [+1.80, +2.39] |
| magnitude50 | 46.7 | +2.40 ± 0.15 | [+2.10, +2.69] |
| wanda2of4 | 56.7 | +3.08 ± 0.15 | [+2.78, +3.38] |
| magnitude70 | 0.0 | separated (no finite estimate) | |
| rtn3 | 0.0 | separated (no finite estimate) | |
| wanda70 | 0.0 | separated (no finite estimate) | |

Random-effect SDs (log-odds): prompt 1.77, seed 1.05


## year_in_image_2024/noyear

| setting | rate (%) | log-odds vs none | 95% interval |
|---|---|---|---|
| none | 78.4 | (reference) | |
| magnitude50 | 13.7 | -4.50 ± 0.21 | [-4.91, -4.10] |
| rtn4 | 23.3 | -3.44 ± 0.18 | [-3.79, -3.09] |
| wanda50 | 33.7 | -2.54 ± 0.16 | [-2.86, -2.21] |
| wanda2of4 | 44.3 | -1.69 ± 0.16 | [-2.00, -1.38] |
| noise20 | 53.3 | -1.00 ± 0.16 | [-1.31, -0.68] |
| noise10 | 57.7 | -0.66 ± 0.16 | [-0.97, -0.34] |
| magnitude20 | 61.3 | -0.36 ± 0.16 | [-0.68, -0.04] |
| bnb_int8 | 76.8 | -0.10 ± 0.15 | [-0.40, +0.20] |
| noise5 | 66.0 | +0.03 ± 0.17 | [-0.30, +0.36] |
| wanda20 | 66.3 | +0.06 ± 0.17 | [-0.27, +0.39] |
| rtn8 | 67.0 | +0.11 ± 0.17 | [-0.22, +0.44] |
| bnb_nf4_whole | 82.0 | +0.56 ± 0.16 | [+0.24, +0.88] |
| bnb_nf4 | 82.8 | +0.67 ± 0.17 | [+0.34, +0.99] |
| magnitude70 | 0.0 | separated (no finite estimate) | |
| rtn3 | 0.0 | separated (no finite estimate) | |
| wanda70 | 0.0 | separated (no finite estimate) | |

Random-effect SDs (log-odds): prompt 1.64, seed 3.82

