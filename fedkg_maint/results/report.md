# FedKG-Maint results (full run)


## Main comparison - cmapss (held-out factory; rmse lower is better)

| Method | held-out rmse | held-out score | in-distribution rmse (mean over factories) | comm. (MB, total) | vs FedAvg (paired over seeds) |
|---|---|---|---|---|---|
| FedAvg | 17.232 ± 0.438 (n=5) | 1366 ± 132 (n=5) | 14.277 ± 0.306 (n=5) | 5.76 | - |
| FedProx | 17.039 ± 0.347 (n=5) | 1361 ± 187 (n=5) | 14.399 ± 0.314 (n=5) | 5.76 | Δ=-0.193, p=0.385, dz=-0.44 |
| FedPer (personalised) | 18.870 ± 0.828 (n=5) | 1753 ± 302 (n=5) | 14.669 ± 0.357 (n=5) | 4.98 | Δ=+1.638, p=0.026, dz=+1.54 |
| Local-only (avg. of factory models) | 24.294 ± 1.056 (n=5) | 24270 ± 14526 (n=5) | 14.598 ± 0.414 (n=5) | 0.00 | Δ=+7.061, p=0.000, dz=+6.51 |
| Centralised (pooled data) | 17.300 ± 0.553 (n=5) | 1958 ± 685 (n=5) | 13.782 ± 0.213 (n=5) | 0.00 | Δ=+0.068, p=0.847, dz=+0.09 |
| [reference] trained on the held-out site's own data | 15.552 ± 0.563 (n=5) | 1224 ± 159 (n=5) | 15.552 ± 0.563 (n=5) | 0.00 | Δ=-1.680, p=0.001, dz=-3.58 |

**Ablation - cmapss**

| Configuration | held-out rmse | vs full (FedAvg + KG, no privacy) |
|---|---|---|
| Full: FedAvg + KG channels (no DP) | 17.232 ± 0.438 (n=5) | - |
| w/o knowledge graph (no KG channels) | 17.218 ± 0.375 (n=5) | Δ=-0.014, p=0.880, dz=-0.07 |
| with DP-SGD sigma=0.7 (eps<=6.4; shorter schedule) | 21.834 ± 0.105 (n=3) | Δ=+2.519, p=0.031, dz=+3.18 (vs. no-DP at same schedule) |
| with DP-SGD sigma=1.0 (eps<=2.4; shorter schedule) | 21.868 ± 0.171 (n=3) | Δ=+2.553, p=0.025, dz=+3.59 (vs. no-DP at same schedule) |
| with DP-SGD sigma=2.0 (eps<=0.8; shorter schedule) | 22.116 ± 0.379 (n=3) | Δ=+2.801, p=0.010, dz=+5.72 (vs. no-DP at same schedule) |
| w/o LLM | n/a for prediction metrics - see explanation results | |

**Communication cost to reach target** (rmse <= 18.232 on the held-out site = FedAvg final +1.0); MB summed over all factories (up + down)

| Method | rounds | MB |
|---|---|---|
| FedAvg | 14.8 (5/5 seeds) | 2.84 |
| FedProx | 15.2 (5/5 seeds) | 2.92 |
| FedPer (personalised) | 20.0 (2/5 seeds) | 3.32 |

## Main comparison - azure (held-out factory; prauc higher is better)

| Method | held-out prauc | held-out f1 | in-distribution prauc (mean over factories) | comm. (MB, total) | vs FedAvg (paired over seeds) |
|---|---|---|---|---|---|
| FedAvg | 0.985 ± 0.003 (n=5) | 0.941 ± 0.008 (n=5) | 0.974 ± 0.003 (n=5) | 8.51 | - |
| FedProx | 0.979 ± 0.005 (n=5) | 0.912 ± 0.023 (n=5) | 0.974 ± 0.006 (n=5) | 8.51 | Δ=-0.006, p=0.150, dz=-0.79 |
| FedPer (personalised) | 0.986 ± 0.002 (n=5) | 0.944 ± 0.006 (n=5) | 0.983 ± 0.001 (n=5) | 7.37 | Δ=+0.001, p=0.757, dz=+0.15 |
| Local-only (avg. of factory models) | 0.955 ± 0.010 (n=5) | 0.898 ± 0.011 (n=5) | 0.972 ± 0.002 (n=5) | 0.00 | Δ=-0.030, p=0.001, dz=-3.48 |
| Centralised (pooled data) | 0.990 ± 0.003 (n=5) | 0.964 ± 0.015 (n=5) | 0.993 ± 0.002 (n=5) | 0.00 | Δ=+0.005, p=0.053, dz=+1.22 |
| [reference] trained on the held-out site's own data | 0.962 ± 0.011 (n=5) | 0.912 ± 0.021 (n=5) | 0.962 ± 0.011 (n=5) | 0.00 | Δ=-0.023, p=0.009, dz=-2.09 |

**Ablation - azure**

| Configuration | held-out prauc | vs full (FedAvg + KG, no privacy) |
|---|---|---|
| Full: FedAvg + KG channels (no DP) | 0.985 ± 0.003 (n=5) | - |
| w/o knowledge graph (no KG channels) | 0.906 ± 0.039 (n=5) | Δ=-0.079, p=0.009, dz=-2.11 |
| with DP-SGD sigma=1.0 (eps<=1.3; shorter schedule) | 0.018 ± 0.006 (n=2) | Δ=-0.824, p=0.011, dz=-41.88 (vs. no-DP at same schedule) |
| with DP-SGD sigma=2.0 (eps<=0.3; shorter schedule) | 0.014 ± 0.002 (n=2) | Δ=-0.828, p=0.013, dz=-35.51 (vs. no-DP at same schedule) |
| w/o LLM | n/a for prediction metrics - see explanation results | |

**Communication cost to reach target** (prauc >= 0.975 on the held-out site = FedAvg final -0.01); MB summed over all factories (up + down)

| Method | rounds | MB |
|---|---|---|
| FedAvg | 26.0 (5/5 seeds) | 5.53 |
| FedProx | 28.0 (5/5 seeds) | 5.96 |
| FedPer (personalised) | 23.0 (5/5 seeds) | 4.24 |

## Privacy-utility trade-off (record-level DP-SGD inside each factory; delta=1e-5; clip=1.0)

eps is the maximum over factories of the per-window guarantee after all rounds (RDP accountant). Membership-inference AUC: 0.5 = no leakage detected by a loss-threshold attack.

| dataset | noise multiplier sigma | eps (max over factories) | held-out metric | MIA AUC (mean) |
|---|---|---|---|---|
| cmapss | none (no DP) | inf | 19.315 ± 0.858 (n=3) | 0.517 ± 0.011 (n=3) |
| cmapss | 0.7 | 6.44 | 21.834 ± 0.105 (n=3) | 0.496 ± 0.006 (n=3) |
| cmapss | 1.0 | 2.44 | 21.868 ± 0.171 (n=3) | 0.495 ± 0.005 (n=3) |
| cmapss | 2.0 | 0.78 | 22.116 ± 0.379 (n=3) | 0.495 ± 0.003 (n=3) |
| azure | none (no DP) | inf | 0.841 ± 0.025 (n=2) | 0.440 ± 0.014 (n=2) |
| azure | 1.0 | 1.27 | 0.018 ± 0.006 (n=2) | 0.627 ± 0.007 (n=2) |
| azure | 2.0 | 0.33 | 0.014 ± 0.002 (n=2) | 0.631 ± 0.006 (n=2) |

## Effect of data heterogeneity (C-MAPSS, held-out FD004 RMSE; h=1 natural non-IID, h=0 fully mixed)

| h | FedAvg | FedPer |
|---|---|---|
| 0.0 | 20.148 ± 1.678 (n=3) | 20.282 ± 2.316 (n=3) |
| 0.5 | 18.805 ± 0.588 (n=3) | 19.604 ± 0.425 (n=3) |
| 1.0 | 17.144 ± 0.568 (n=3) | 18.798 ± 0.898 (n=3) |

## Effect of the number of factories (C-MAPSS, FedAvg, held-out FD004)

| factories | RMSE | NASA score | comm. (MB) |
|---|---|---|---|
| 3 | 17.144 ± 0.568 (n=3) | 1437 ± 126 (n=3) | 5.76 |
| 6 | 17.377 ± 0.788 (n=3) | 1491 ± 204 (n=3) | 11.52 |
| 9 | 17.477 ± 0.160 (n=3) | 1545 ± 218 (n=3) | 17.28 |

## LLM explanations - mock  (OFFLINE MOCK - pipeline test only, NOT evidence about real LLMs)

| dataset | mode | claims/expl. | supported | contradicted | unsupported | hallucination (contra.+unsup.) | faithful to model output | citation valid |
|---|---|---|---|---|---|---|---|---|
| cmapss (n=30) | grounded | 11.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| cmapss (n=30) | ungrounded | 8.50 | 0.52 | 0.00 | 0.48 | 0.48 | 1.00 | n/a |
| cmapss | paired test (hallucination, grounded - ungrounded) | | | | | Δ=-0.481, p=2.1e-14, dz=-2.55 | | |
| azure (n=30) | grounded | 14.90 | 0.81 | 0.19 | 0.00 | 0.19 | 1.00 | 1.00 |
| azure (n=30) | ungrounded | 16.60 | 0.30 | 0.00 | 0.70 | 0.70 | 1.00 | n/a |
| azure | paired test (hallucination, grounded - ungrounded) | | | | | Δ=-0.504, p=9.89e-58, dz=-85.03 | | |
