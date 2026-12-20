# FedKG-Maint: privacy-preserving federated predictive maintenance with KG-grounded LLM explanations

Complete, runnable implementation of the project plan: several simulated factories jointly learn a predictive-maintenance
model with federated learning (no raw data shared), a local maintenance knowledge graph per factory, record-level
differential privacy, and LLM explanations that are grounded in the model output + the knowledge graph and automatically
checked for faithfulness and hallucinations.

## Quick start

```bash
pip install -r requirements.txt          # Python >= 3.10, CPU is enough
bash run_all.sh quick                       # ~5 min: runs EVERY stage with tiny settings (numbers are meaningless)
bash run_all.sh full                        # real experiments, ~1.5-2 h on ONE core
ANTHROPIC_API_KEY=sk-... bash run_all.sh full   # additionally runs the real LLM explanation comparison
```
Outputs: `results/report.md` (all tables + significance tests), `results/figures/*.png`, `results/runs.jsonl` (one JSON
record per run: raw metrics, convergence curves, ε, MIA), `results/explain/*` (explanations, per-claim verdicts, KGs as JSON,
blinded human-evaluation sheet). The runner is **resumable**: re-running skips finished runs.

Parallelise on a multi-core machine (each process uses 1 thread; jobs are split deterministically):
```bash
for i in 0 1 2 3; do python scripts/run_experiments.py --shard=$i/4 & done; wait
python scripts/run_explain.py --llm mock && python scripts/make_report.py
```

## What is implemented (mapping to the plan)

| Plan step | Where | Notes |
|---|---|---|
| 1. Data & factories | `fedkg/data_cmapss.py`, `data_azure.py` | C-MAPSS: factories FD001-FD003 train, **FD004 held out**. Azure: factories = machine models 1-3 train, **model4 held out**. Heterogeneity reports (`heterogeneity_report()`), natural non-IID (operating conditions / fault modes; label skew: model3/4 never fail on comp3). |
| 2. Preprocessing | same | Constant sensors dropped (fixed shared list of 14 informative C-MAPSS sensors); windows (30 cycles / 24 h); targets: piece-wise-linear RUL (cap 125) and "component k fails within 24 h" (multi-label). **All normalisation statistics are computed inside each factory** (`LocalScaler`; per-operating-condition for multi-condition factories; Azure z-scores from the factory's own training period). Held-out site uses its own local statistics. |
| 3. Knowledge graph | `fedkg/kg.py` | Shared **ontology** (7 node types, 7 relation types with endpoint typing, validated). Each factory builds its **own** graph from its own training data: sensor→failure-mode symptom edges with direction/effect size, error-code→failure-mode edges with lift, failure-mode→component, remediation edges with observed support, MTBF. Domain enrichment (sensor→component physics and fault-mode remediation for C-MAPSS) is marked `source="domain"`. Facts are serialised with ids for retrieval/citation. |
| 4. Federated learning | `fedkg/fl.py`, `models.py` | LSTM(32)+MLP head. **FedAvg, FedProx, FedPer (personalised)** vs **local-only** and **centralised**; equal per-factory compute; same init per seed; evaluation on the **held-out factory** + in-distribution tests. KG is used by the predictor through KG-derived input channels (C-MAPSS: per-component degradation channels from KG-linked sensors; Azure: KG-weighted error evidence + age/MTBF) - toggled off for the "w/o KG" ablation. |
| 5. Privacy | `fedkg/privacy.py` | **Record-level DP-SGD** in every factory (per-sample clipping via `torch.func.vmap`, Gaussian noise) + **RDP accountant** (validated: reproduces the published TF-Privacy MNIST ε=3.01). Privacy-utility sweep over noise multiplier σ; **loss-threshold membership-inference attack** as an empirical leakage probe. Leakage discussion below. |
| 6. LLM explanations | `fedkg/explain.py`, `scripts/run_explain.py` | Gradient×input attribution → top features; KG retrieval from the factory's local graph; grounded vs. ungrounded prompts; LLM returns JSON with structured **claims**; **verifier** checks each claim against model output, the observed window and the KG (supported / contradicted / unsupported), plus citation validity. Blinded A/B human-evaluation CSV. |
| 7. Evaluation | `scripts/make_report.py` | RMSE + NASA score (C-MAPSS), F1 + PR-AUC (Azure); mean±std over seeds, **paired t-tests** and Cohen's dz vs FedAvg; communication cost (MB, MB-to-target); number-of-factories and heterogeneity studies; ablations (w/o KG, w/o DP; w/o LLM = explanation study). |

## Experiments run by `run_experiments.py`

| group | content | seeds |
|---|---|---|
| `cmapss_main`, `azure_main` | FedAvg, FedProx, FedPer, local-only, centralised, reference "trained on held-out site's own data", FedAvg w/o KG | 5 |
| `cmapss_dp`, `azure_dp` | DP-SGD σ ∈ {0.7,1,2} (C-MAPSS), {1,2} (Azure) vs no-DP at the same (shorter) schedule; ε, MIA AUC | 3 / 2 |
| `hetero` | C-MAPSS heterogeneity h ∈ {0, 0.5, 1} (engines moved between factories with prob. 1-h) × {FedAvg, FedPer} | 3 |
| `nfact` | 3 / 6 / 9 factories (each sub-dataset split into 1/2/3 factories) | 3 |

Hyper-parameters are at the top of `scripts/run_experiments.py`. FedProx μ=3e-4 was chosen on a separate tuning seed using
only the training factories' metrics (the held-out factory was never used for any selection). Because Adam rescales the
proximal gradient, larger μ (≥3e-3) over-regularised; at μ=3e-4 FedProx is almost identical to FedAvg.

## LLM explanations (real LLM)

`run_explain.py --llm anthropic` calls the Anthropic Messages API (`ANTHROPIC_API_KEY`, model via `--model` /
`CLAUDE_MODEL`, temperature 0). `--llm mock` is an **offline stand-in used only to test the pipeline**: its "ungrounded" mode
emulates generic textbook priors, so its hallucination numbers are **not evidence about any real LLM** (the report labels
them so). Any other LLM can be plugged in by providing a callable with the signature of `AnthropicLLM.__call__`.
The human evaluation is a CSV (`results/explain/human_eval_sheet_*.csv`, random A/B order, key column `A_is`) for raters to fill in.

## Design decisions and limitations (please read before reporting results)

* **Held-out factories**: FD004 / model4 never contribute training data, thresholds or model selection. Their own local
  normalisation statistics and KG are computed locally (what a new site could do), and the "reference" row shows a model
  trained on that site's own labelled data (an upper bound, not a federated method).
* **DP guarantee is per training window** (record-level, δ=1e-5, Poisson sampling approximated by sampling with replacement).
  Windows from the same engine/machine overlap and are strongly correlated, so the guarantee per engine/machine is weaker
  (group privacy). With a tiny LSTM, the MIA AUC is near 0.5 even without DP, so the attack is a weak probe - absence of
  leakage under this attack is not a proof of privacy. DP runs use a shorter schedule (they are ~10x slower), compared against no-DP at the same schedule.
* **What can still leak**: (i) model updates (gradient inversion, membership/attribute inference; DP-SGD bounds this per
  record, secure aggregation is *not* implemented - the server sees individual updates); (ii) the shared ontology (schema
  only - low risk); (iii) local KGs are never shared, but if they were, their statistics (failure counts, MTBF, error lifts,
  list of observed failure modes - e.g. model3/4 lack comp3 failures) reveal operational information; (iv) explanations
  generated by an external LLM send instance features and KG facts to that provider - use a self-hosted LLM if that is not acceptable.
* **KG ablation**: the KG influences the predictor only through derived input channels; on these datasets the LSTM can
  learn similar features from raw inputs, so a small/no gain is a legitimate outcome. The Azure KG recovers the planted
  structure (error→component, sensor→component) while C-MAPSS sensors are anonymous, so its KG relies on domain mapping.
* **Verifier**: "unsupported" = not verifiable against the factory's KG (upper bound on hallucination); "contradicted" = hard
  error. The KG itself is treated as ground truth for domain claims; claims about model output/observations are checked against
  the actual model output and data. Automatic checks complement but do not replace the human evaluation.
* **C-MAPSS** test RUL is capped at 125 (as the training target); metrics are on the last window of each test engine.
  Only 3 training factories exist (4 minus held-out) in the natural split - hence the `nfact` study that splits sub-datasets.
* Few seeds (3-5) → paired tests have low power; treat p-values as indicative. Everything is seeded.
* Data: see `data/README.md` (mirrors of the official datasets, row counts verified; swap in the official files if desired).

## Repository layout
```
fedkg/        common, metrics, clients, data_cmapss, data_azure, kg, models, fl, privacy, explain
scripts/      run_experiments.py  run_explain.py  make_report.py
data/         C-MAPSS and Azure PdM files (+ data/README.md)
results/      generated: runs.jsonl, report.md, figures/, explain/, models/
run_all.sh    one-command pipeline (quick | full)
```
