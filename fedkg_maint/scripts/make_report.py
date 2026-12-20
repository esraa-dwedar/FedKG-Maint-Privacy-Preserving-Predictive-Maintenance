"""Aggregate results/runs*.jsonl into results/report*.md (+ CSV tables and PNG figures).

  python scripts/make_report.py [--suffix _quick]

Statistics: mean +- std over seeds; paired t-test across seeds vs the reference (FedAvg with KG) with Cohen's dz.
With few seeds the tests have little power -- treat p-values as indicative.
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fedkg.common import RESULTS, read_jsonl
from fedkg.metrics import paired_test

ap = argparse.ArgumentParser()
ap.add_argument("--suffix", default="")
args = ap.parse_args()
runs = read_jsonl(os.path.join(RESULTS, f"runs{args.suffix}.jsonl"))
if not runs:
    sys.exit("no runs found")
FIG = os.path.join(RESULTS, f"figures{args.suffix}")
os.makedirs(FIG, exist_ok=True)

PRIMARY = {"cmapss": ("rmse", "score", "lower"), "azure": ("prauc", "f1", "higher")}
NAMES = {"fedavg": "FedAvg", "fedprox": "FedProx", "fedper": "FedPer (personalised)", "local": "Local-only (avg. of factory models)",
         "central": "Centralised (pooled data)", "local_heldout": "[reference] trained on the held-out site's own data"}


def rows(**flt):
    return [r for r in runs if all(r.get(k) == v for k, v in flt.items())]


def metric(r, which, key):
    d = r.get(which) or {}
    return d.get(key, np.nan)


def ms(vals, nd=3):
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return "n/a"
    return f"{v.mean():.{nd}f} ± {v.std(ddof=1) if len(v) > 1 else 0:.{nd}f} (n={len(v)})"


def seeds_of(rs):
    return {r["seed"]: r for r in rs}


def ptxt(ref, other, key, which="heldout"):
    a, b = seeds_of(ref), seeds_of(other)
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return "n/a"
    t = paired_test([metric(b[s], which, key) for s in common], [metric(a[s], which, key) for s in common])
    return f"Δ={t['mean_diff']:+.3f}, p={t['p']:.3f}, dz={t['dz']:+.2f}"


out = [f"# FedKG-Maint results ({'QUICK smoke test - numbers are meaningless' if args.suffix else 'full run'})\n"]
csv_rows = []

# ---------------------------------------------------------------- Table 1: main comparison
for ds, (pk, sk, direction) in PRIMARY.items():
    main = [r for r in rows(exp="main", dataset=ds)]
    if not main:
        continue
    ref = rows(exp="main", dataset=ds, method="fedavg", variant="kg")
    out.append(f"\n## Main comparison - {ds} (held-out factory; {pk} {direction} is better)\n")
    out.append(f"| Method | held-out {pk} | held-out {sk} | in-distribution {pk} (mean over factories) | comm. (MB, total) | vs FedAvg (paired over seeds) |")
    out.append("|---|---|---|---|---|---|")
    for m in ["fedavg", "fedprox", "fedper", "local", "central", "local_heldout"]:
        rs = rows(exp="main", dataset=ds, method=m, variant="kg")
        if not rs:
            continue
        out.append(f"| {NAMES[m]} | {ms([metric(r,'heldout',pk) for r in rs])} | {ms([metric(r,'heldout',sk) for r in rs], 3 if ds=='azure' else 0)} | "
                   f"{ms([metric(r,'local_macro',pk) for r in rs])} | {np.mean([r['comm_mb'] for r in rs]):.2f} | "
                   f"{ptxt(ref, rs, pk) if m!='fedavg' else '-'} |")
        csv_rows += [dict(table="main", dataset=ds, method=m, seed=r["seed"], heldout=metric(r, "heldout", pk), local=metric(r, "local_macro", pk)) for r in rs]
    # ablations
    nokg = rows(exp="main", dataset=ds, method="fedavg", variant="nokg")
    out.append(f"\n**Ablation - {ds}**\n")
    out.append(f"| Configuration | held-out {pk} | vs full (FedAvg + KG, no privacy) |")
    out.append("|---|---|---|")
    out.append(f"| Full: FedAvg + KG channels (no DP) | {ms([metric(r,'heldout',pk) for r in ref])} | - |")
    if nokg:
        out.append(f"| w/o knowledge graph (no KG channels) | {ms([metric(r,'heldout',pk) for r in nokg])} | {ptxt(ref, nokg, pk)} |")
    dp = [r for r in rows(exp="dp", dataset=ds) if r.get("sigma", 0) > 0]
    if dp:
        for sg in sorted({r["sigma"] for r in dp}):
            rs = [r for r in dp if r["sigma"] == sg]
            base = rows(exp="dp", dataset=ds, variant="nodp")
            out.append(f"| with DP-SGD sigma={sg} (eps<={np.mean([r['dp']['eps_max'] for r in rs]):.1f}; shorter schedule) | "
                       f"{ms([metric(r,'heldout',pk) for r in rs])} | {ptxt(base, rs, pk)} (vs. no-DP at same schedule) |")
    out.append("| w/o LLM | n/a for prediction metrics - see explanation results | |")

    # communication to target
    fed = {m: rows(exp="main", dataset=ds, method=m, variant="kg") for m in ("fedavg", "fedprox", "fedper")}
    if fed["fedavg"]:
        fin = np.mean([r["curve"][-1]["held"] for r in fed["fedavg"]])
        tgt = fin + 1.0 if direction == "lower" else fin - 0.01
        out.append(f"\n**Communication cost to reach target** ({pk} {'<=' if direction=='lower' else '>='} {tgt:.3f} on the held-out site = FedAvg final {'+1.0' if direction=='lower' else '-0.01'}); MB summed over all factories (up + down)\n")
        out.append("| Method | rounds | MB |")
        out.append("|---|---|---|")
        for m, rs in fed.items():
            hit = []
            for r in rs:
                for c in r["curve"]:
                    if (c["held"] <= tgt) if direction == "lower" else (c["held"] >= tgt):
                        hit.append((c["round"], c["comm_mb"])); break
            out.append(f"| {NAMES[m]} | {np.mean([h[0] for h in hit]):.1f} ({len(hit)}/{len(rs)} seeds) | {np.mean([h[1] for h in hit]):.2f} |" if hit else f"| {NAMES[m]} | not reached | - |")
    # convergence figure
    plt.figure(figsize=(5.5, 3.8))
    for m, rs in fed.items():
        if rs:
            L = min(len(r["curve"]) for r in rs)
            y = np.mean([[c["held"] for c in r["curve"][:L]] for r in rs], 0)
            x = np.mean([[c["comm_mb"] for c in r["curve"][:L]] for r in rs], 0)
            plt.plot(x, y, marker="o", ms=3, label=NAMES[m].split(" (")[0])
    plt.xlabel("communication (MB)"); plt.ylabel(f"held-out {pk}"); plt.title(f"{ds}: convergence on the held-out factory")
    plt.legend(); plt.tight_layout(); plt.savefig(os.path.join(FIG, f"convergence_{ds}.png"), dpi=140); plt.close()

# ---------------------------------------------------------------- Table 2: privacy
dprows = rows(exp="dp")
if dprows:
    out.append("\n## Privacy-utility trade-off (record-level DP-SGD inside each factory; delta=1e-5; clip=1.0)\n")
    out.append("eps is the maximum over factories of the per-window guarantee after all rounds (RDP accountant). Membership-inference AUC: 0.5 = no leakage detected by a loss-threshold attack.\n")
    out.append("| dataset | noise multiplier sigma | eps (max over factories) | held-out metric | MIA AUC (mean) |")
    out.append("|---|---|---|---|---|")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for i, ds in enumerate(("cmapss", "azure")):
        pk = PRIMARY[ds][0]
        pts = []
        for sg in sorted({r["sigma"] for r in dprows if r["dataset"] == ds}):
            rs = [r for r in dprows if r["dataset"] == ds and r["sigma"] == sg]
            eps = np.mean([r["dp"]["eps_max"] for r in rs]) if sg > 0 else float("inf")
            mia = ms([r.get("mia_auc_mean", np.nan) for r in rs])
            out.append(f"| {ds} | {sg if sg>0 else 'none (no DP)'} | {'inf' if sg==0 else f'{eps:.2f}'} | {ms([metric(r,'heldout',pk) for r in rs])} | {mia} |")
            pts.append((eps, np.mean([metric(r, "heldout", pk) for r in rs])))
        fin = [p for p in pts if np.isfinite(p[0])]
        if fin:
            ax[i].plot(*zip(*fin), marker="o", label="DP-SGD")
            base = [p for p in pts if not np.isfinite(p[0])]
            if base:
                ax[i].axhline(base[0][1], ls="--", c="gray", label="no DP")
            ax[i].set_xlabel("epsilon"); ax[i].set_ylabel(f"held-out {pk}"); ax[i].set_title(ds); ax[i].legend()
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "privacy_utility.png"), dpi=140); plt.close()

# ---------------------------------------------------------------- Table 3: heterogeneity / number of factories
het = rows(exp="hetero")
if het:
    out.append("\n## Effect of data heterogeneity (C-MAPSS, held-out FD004 RMSE; h=1 natural non-IID, h=0 fully mixed)\n")
    out.append("| h | FedAvg | FedPer |")
    out.append("|---|---|---|")
    for h in sorted({r["hetero"] for r in het}):
        out.append(f"| {h} | " + " | ".join(ms([metric(r, 'heldout', 'rmse') for r in het if r['hetero'] == h and r['method'] == m]) for m in ("fedavg", "fedper")) + " |")
nf = rows(exp="nfact")
if nf:
    out.append("\n## Effect of the number of factories (C-MAPSS, FedAvg, held-out FD004)\n")
    out.append("| factories | RMSE | NASA score | comm. (MB) |")
    out.append("|---|---|---|---|")
    for n in sorted({r["n_factories"] for r in nf}):
        rs = [r for r in nf if r["n_factories"] == n]
        out.append(f"| {n} | {ms([metric(r,'heldout','rmse') for r in rs])} | {ms([metric(r,'heldout','score') for r in rs], 0)} | {np.mean([r['comm_mb'] for r in rs]):.2f} |")

# ---------------------------------------------------------------- explanation results
for tag in ("mock", "anthropic"):
    p = os.path.join(RESULTS, "explain", f"summary_{tag}.json")
    if os.path.exists(p):
        S = json.load(open(p))
        out.append(f"\n## LLM explanations - {S['llm']}" + ("  (OFFLINE MOCK - pipeline test only, NOT evidence about real LLMs)" if tag == "mock" else "") + "\n")
        out.append("| dataset | mode | claims/expl. | supported | contradicted | unsupported | hallucination (contra.+unsup.) | faithful to model output | citation valid |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for ds, d in S["datasets"].items():
            for m in ("grounded", "ungrounded"):
                s = d["summary"][m]
                f = lambda k: "n/a" if s[k]["mean"] is None else f"{s[k]['mean']:.2f}"
                out.append(f"| {ds} (n={d['n']}) | {m} | {f('n_claims')} | {f('supported')} | {f('contradicted')} | {f('unsupported')} | {f('hallucination')} | {f('faithful_to_model')} | {f('citation_valid')} |")
            t = d["summary"]["paired_hallucination_grounded_vs_ungrounded"]
            out.append(f"| {ds} | paired test (hallucination, grounded - ungrounded) | | | | | Δ={t['mean_diff']:+.3f}, p={t['p']:.3g}, dz={t['dz']:+.2f} | | |")

open(os.path.join(RESULTS, f"report{args.suffix}.md"), "w").write("\n".join(out) + "\n")
pd.DataFrame(csv_rows).to_csv(os.path.join(RESULTS, f"main_runs{args.suffix}.csv"), index=False)
print("\n".join(out))
