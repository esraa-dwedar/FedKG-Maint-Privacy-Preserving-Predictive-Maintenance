# FedKG-Maint results (QUICK smoke test - numbers are meaningless)


## Main comparison - cmapss (held-out factory; rmse lower is better)

| Method | held-out rmse | held-out score | in-distribution rmse (mean over factories) | comm. (MB, total) | vs FedAvg (paired over seeds) |
|---|---|---|---|---|---|
| FedAvg | 22.686 ± 0.205 (n=2) | 2731 ± 172 (n=2) | 18.905 ± 0.263 (n=2) | 0.77 | - |
| FedProx | 22.693 ± 0.210 (n=2) | 2733 ± 175 (n=2) | 18.910 ± 0.264 (n=2) | 0.77 | Δ=+0.007, p=0.321, dz=+1.28 |
| FedPer (personalised) | 23.069 ± 0.283 (n=2) | 2811 ± 212 (n=2) | 18.602 ± 0.056 (n=2) | 0.66 | Δ=+0.383, p=0.091, dz=+4.91 |
| Local-only (avg. of factory models) | 25.411 ± 0.543 (n=2) | 5923 ± 1040 (n=2) | 18.590 ± 0.510 (n=2) | 0.00 | Δ=+2.724, p=0.056, dz=+8.08 |
| Centralised (pooled data) | 21.258 ± 0.113 (n=2) | 2809 ± 166 (n=2) | 18.031 ± 0.014 (n=2) | 0.00 | Δ=-1.428, p=0.029, dz=-15.45 |
| [reference] trained on the held-out site's own data | 20.092 ± 0.054 (n=2) | 2973 ± 191 (n=2) | 20.092 ± 0.054 (n=2) | 0.00 | Δ=-2.594, p=0.026, dz=-17.16 |

**Ablation - cmapss**

| Configuration | held-out rmse | vs full (FedAvg + KG, no privacy) |
|---|---|---|
| Full: FedAvg + KG channels (no DP) | 22.686 ± 0.205 (n=2) | - |
| w/o knowledge graph (no KG channels) | 24.315 ± 0.048 (n=2) | Δ=+1.629, p=0.043, dz=+10.35 |
| with DP-SGD sigma=0.7 (eps<=3.2; shorter schedule) | 51.024 ± 8.424 (n=2) | Δ=+13.377, p=0.063, dz=+7.07 (vs. no-DP at same schedule) |
| with DP-SGD sigma=1.0 (eps<=1.2; shorter schedule) | 52.887 ± 8.374 (n=2) | Δ=+15.241, p=0.054, dz=+8.27 (vs. no-DP at same schedule) |
| with DP-SGD sigma=2.0 (eps<=0.2; shorter schedule) | 56.212 ± 8.376 (n=2) | Δ=+18.566, p=0.045, dz=+10.07 (vs. no-DP at same schedule) |
| w/o LLM | n/a for prediction metrics - see explanation results | |

**Communication cost to reach target** (rmse <= 23.686 on the held-out site = FedAvg final +1.0); MB summed over all factories (up + down)

| Method | rounds | MB |
|---|---|---|
| FedAvg | 3.0 (2/2 seeds) | 0.58 |
| FedProx | 3.0 (2/2 seeds) | 0.58 |
| FedPer (personalised) | 3.0 (2/2 seeds) | 0.50 |

## Main comparison - azure (held-out factory; prauc higher is better)

| Method | held-out prauc | held-out f1 | in-distribution prauc (mean over factories) | comm. (MB, total) | vs FedAvg (paired over seeds) |
|---|---|---|---|---|---|
| FedAvg | 0.023 ± 0.010 (n=2) | 0.050 ± 0.035 (n=2) | 0.044 ± 0.015 (n=2) | 0.85 | - |
| FedProx | 0.024 ± 0.012 (n=2) | 0.051 ± 0.038 (n=2) | 0.047 ± 0.018 (n=2) | 0.85 | Δ=+0.001, p=0.487, dz=+0.74 |
| FedPer (personalised) | 0.022 ± 0.010 (n=2) | 0.045 ± 0.040 (n=2) | 0.043 ± 0.016 (n=2) | 0.74 | Δ=-0.001, p=0.152, dz=-2.91 |
| Local-only (avg. of factory models) | 0.026 ± 0.013 (n=2) | 0.056 ± 0.039 (n=2) | 0.074 ± 0.033 (n=2) | 0.00 | Δ=+0.003, p=0.374, dz=+1.06 |
| Centralised (pooled data) | 0.154 ± 0.082 (n=2) | 0.207 ± 0.139 (n=2) | 0.259 ± 0.038 (n=2) | 0.00 | Δ=+0.131, p=0.235, dz=+1.83 |
| [reference] trained on the held-out site's own data | 0.028 ± 0.010 (n=2) | 0.058 ± 0.018 (n=2) | 0.028 ± 0.010 (n=2) | 0.00 | Δ=+0.006, p=0.039, dz=+11.57 |

**Ablation - azure**

| Configuration | held-out prauc | vs full (FedAvg + KG, no privacy) |
|---|---|---|
| Full: FedAvg + KG channels (no DP) | 0.023 ± 0.010 (n=2) | - |
| w/o knowledge graph (no KG channels) | 0.030 ± 0.013 (n=2) | Δ=+0.008, p=0.726, dz=+0.33 |
| with DP-SGD sigma=1.0 (eps<=0.9; shorter schedule) | 0.013 ± 0.000 (n=2) | Δ=+0.001, p=0.521, dz=+0.66 (vs. no-DP at same schedule) |
| with DP-SGD sigma=2.0 (eps<=0.2; shorter schedule) | 0.013 ± 0.001 (n=2) | Δ=+0.001, p=0.255, dz=+1.67 (vs. no-DP at same schedule) |
| w/o LLM | n/a for prediction metrics - see explanation results | |

**Communication cost to reach target** (prauc >= 0.013 on the held-out site = FedAvg final -0.01); MB summed over all factories (up + down)

| Method | rounds | MB |
|---|---|---|
| FedAvg | 3.0 (2/2 seeds) | 0.64 |
| FedProx | 3.0 (2/2 seeds) | 0.64 |
| FedPer (personalised) | 3.0 (2/2 seeds) | 0.55 |

## Privacy-utility trade-off (record-level DP-SGD inside each factory; delta=1e-5; clip=1.0)

eps is the maximum over factories of the per-window guarantee after all rounds (RDP accountant). Membership-inference AUC: 0.5 = no leakage detected by a loss-threshold attack.

| dataset | noise multiplier sigma | eps (max over factories) | held-out metric | MIA AUC (mean) |
|---|---|---|---|---|
| cmapss | none (no DP) | inf | 37.646 ± 6.532 (n=2) | 0.553 ± 0.009 (n=2) |
| cmapss | 0.7 | 3.16 | 51.024 ± 8.424 (n=2) | 0.632 ± 0.007 (n=2) |
| cmapss | 1.0 | 1.24 | 52.887 ± 8.374 (n=2) | 0.633 ± 0.007 (n=2) |
| cmapss | 2.0 | 0.23 | 56.212 ± 8.376 (n=2) | 0.635 ± 0.005 (n=2) |
| azure | none (no DP) | inf | 0.012 ± 0.001 (n=2) | 0.625 ± 0.008 (n=2) |
| azure | 1.0 | 0.93 | 0.013 ± 0.000 (n=2) | 0.579 ± 0.005 (n=2) |
| azure | 2.0 | 0.18 | 0.013 ± 0.001 (n=2) | 0.564 ± 0.010 (n=2) |

## Effect of data heterogeneity (C-MAPSS, held-out FD004 RMSE; h=1 natural non-IID, h=0 fully mixed)

| h | FedAvg | FedPer |
|---|---|---|
| 0.0 | 23.339 ± 0.556 (n=2) | 23.330 ± 0.498 (n=2) |
| 0.5 | 22.796 ± 0.211 (n=2) | 22.763 ± 0.298 (n=2) |
| 1.0 | 22.686 ± 0.205 (n=2) | 23.069 ± 0.283 (n=2) |

## Effect of the number of factories (C-MAPSS, FedAvg, held-out FD004)

| factories | RMSE | NASA score | comm. (MB) |
|---|---|---|---|
| 3 | 22.686 ± 0.205 (n=2) | 2731 ± 172 (n=2) | 0.77 |
| 6 | 22.857 ± 0.581 (n=2) | 2816 ± 226 (n=2) | 1.54 |
| 9 | 22.757 ± 0.290 (n=2) | 2674 ± 57 (n=2) | 2.30 |

## LLM explanations - mock  (OFFLINE MOCK - pipeline test only, NOT evidence about real LLMs)

| dataset | mode | claims/expl. | supported | contradicted | unsupported | hallucination (contra.+unsup.) | faithful to model output | citation valid |
|---|---|---|---|---|---|---|---|---|
| cmapss (n=30) | grounded | 11.00 | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| cmapss (n=30) | ungrounded | 8.50 | 0.52 | 0.00 | 0.48 | 0.48 | 1.00 | n/a |
| cmapss | paired test (hallucination, grounded - ungrounded) | | | | | Δ=-0.481, p=2.1e-14, dz=-2.55 | | |
| azure (n=30) | grounded | 14.90 | 0.81 | 0.19 | 0.00 | 0.19 | 1.00 | 1.00 |
| azure (n=30) | ungrounded | 16.60 | 0.30 | 0.00 | 0.70 | 0.70 | 1.00 | n/a |
| azure | paired test (hallucination, grounded - ungrounded) | | | | | Δ=-0.504, p=9.89e-58, dz=-85.03 | | |
