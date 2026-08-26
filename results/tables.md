## Table 1. H1: the judge's length preference

| pooled slope b* [95% CI] | odds ratio per doubling [95% CI] | models with positive own slope | median own slope |
|---|---|---|---|
| 0.702 [0.545, 0.867] | 1.63 [1.46, 1.82] | 97.6% | 0.80 |

## Table 2. H2: verbose and concise variants (score in %, gap = verbose − concise, points)

| Family | avg length (concise / verbose) | Raw | LC | Zero-gap | Unpadded |
|---|---|---|---|---|---|
| Alpaca-7B | 351 / 537 | 2.0 → 2.9 (**+0.9**) | 4.5 → 6.8 (**+2.3**) | 6.8 → 5.8 (**-1.1**) | 5.6 → 5.7 (**+0.1**) |
| Mixtral-8x7B | 910 / 2083 | 13.7 → 24.6 (**+10.9**) | 23.0 → 23.2 (**+0.3**) | 22.2 → 22.7 (**+0.5**) | 20.4 → 21.9 (**+1.5**) |
| GPT-3.5 Turbo | 431 / 1058 | 7.4 → 12.8 (**+5.3**) | 15.8 → 22.0 (**+6.2**) | 29.4 → 22.9 (**-6.5**) | 18.0 → 17.9 (**-0.2**) |
| GPT-4 (0613) | 627 / 1473 | 9.4 → 23.2 (**+13.8**) | 21.6 → 33.8 (**+12.2**) | 28.6 → 28.3 (**-0.4**) | 19.3 → 26.7 (**+7.4**) |
| Claude 2.1 | 573 / 1414 | 9.2 → 24.4 (**+15.1**) | 18.2 → 30.3 (**+12.1**) | 20.6 → 25.8 (**+5.1**) | 18.8 → 25.7 (**+6.9**) |
| GPT-4 Turbo | 1136 / 2402 | 22.9 → 64.3 (**+41.4**) | 41.9 → 51.6 (**+9.7**) | 43.4 → 59.4 (**+16.0**) | 32.3 → 60.9 (**+28.6**) |
| **mean absolute gap** | | **14.6** | **7.1** | **4.9** | **7.4** |

| Comparison of mean absolute gap | point estimate | percentile 95% CI | basic 95% CI |
|---|---|---|---|
| Unpadded − Raw | -7.15 | [-8.32, -5.14] | [-9.15, -5.97] |
| Unpadded − Zero-gap | +2.49 | [-0.72, +4.11] | [+0.88, +5.71] |
| Unpadded − LC (point only) | +0.30 | – | – |

| Left-out family | Unpadded − Raw | Unpadded − LC |
|---|---|---|
| Alpaca-7B | -8.41 | +0.81 |
| Mixtral-8x7B | -6.70 | +0.11 |
| GPT-3.5 Turbo | -7.54 | +1.57 |
| GPT-4 (0613) | -7.28 | +1.33 |
| Claude 2.1 | -6.94 | +1.39 |
| GPT-4 Turbo | -6.02 | -3.43 |

| Mean *signed* gap | Raw | LC | Zero-gap | Unpadded |
|---|---|---|---|---|
| points | +14.6 | +7.1 | +2.3 | +7.4 |

## Table 3. H3: split-half reliability (Spearman, odd vs even instructions, 205 models)

| Raw | Zero-gap | Unpadded |
|---|---|---|
| 0.989 | 0.980 | 0.987 |

## Table 4. Descriptive: Spearman correlations across standard models

| | Raw | LC | Zero-gap | Unpadded |
|---|---|---|---|---|
| with average length | 0.74 | 0.58 | 0.58 | 0.61 |

| Pair | Spearman |
|---|---|
| RAW-LC | 0.968 |
| UNPADDED-LC | 0.987 |
| UNPADDED-RAW | 0.966 |
| ZG-LC | 0.976 |
