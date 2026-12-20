"""Grounded vs ungrounded LLM explanations on the HELD-OUT factory, scored by the claim verifier.

  python scripts/run_explain.py --llm mock                       # offline pipeline test (NOT evidence about real LLMs)
  ANTHROPIC_API_KEY=... python scripts/run_explain.py --llm anthropic --model claude-sonnet-5-5
"""
import os, sys, json, argparse, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from fedkg.common import set_threads, RESULTS
from fedkg.data_cmapss import build_cmapss
from fedkg.data_azure import build_azure
from fedkg.models import RegTask, ClfTask, make_model
from fedkg import explain as E
from fedkg.metrics import paired_test, bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--llm", default="mock", choices=["mock", "anthropic"])
ap.add_argument("--model", default="claude-sonnet-5-5")
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--suffix", default="", help="use '_quick' to read models produced by run_experiments.py --quick")
ap.add_argument("--k_facts", type=int, default=10)
args = ap.parse_args()
set_threads(1)
llm = E.MockLLM() if args.llm == "mock" else E.AnthropicLLM(args.model)
rng = np.random.default_rng(0)
out = {"llm": llm.name, "datasets": {}}
os.makedirs(os.path.join(RESULTS, "explain"), exist_ok=True)
sheet = []

for ds in ("cmapss", "azure"):
    ck = torch.load(os.path.join(RESULTS, f"models{args.suffix}", f"{ds}_fedavg_seed0.pt"))
    if ds == "cmapss":
        _, held = build_cmapss(use_kg=True); task = RegTask()
    else:
        _, held = build_azure(use_kg=True); task = ClfTask()
    model = make_model(task, held.Xte.shape[-1], ck["cfg"]["hidden"]); model.load_state_dict(ck["state"]); model.eval()
    with torch.no_grad():
        P = torch.cat([task.predict(model(held.Xte[i:i + 4096])) for i in range(0, len(held.Xte), 4096)]).numpy()
    if ds == "cmapss":
        cand = np.where(P < 60)[0]          # engines predicted to be close to failure
    else:
        cand = np.where(task.any_score(P) > 0.5)[0]  # windows with a confident failure alarm (TP and FP)
    if len(cand) < args.n:   # barely-trained model: fall back to the most alarming windows so the pipeline still runs
        sc = P[:, 0] if ds == "cmapss" else task.any_score(P)
        cand = np.argsort(sc)[:args.n] if ds == "cmapss" else np.argsort(-sc)[:args.n]
        print(f"[{ds}] fewer than {args.n} confident alarms -> using the {len(cand)} most alarming windows")
    idx = rng.choice(cand, min(args.n, len(cand)), replace=False)
    insts = E.build_instances(ds, model, task, held, idx)
    res = {"grounded": [], "ungrounded": []}
    texts = []
    for inst in insts:
        facts = held.kg.retrieve(E.seeds_for(inst), max_facts=args.k_facts)
        for mode in ("grounded", "ungrounded"):
            g = mode == "grounded"
            raw = llm(E.make_prompt(inst, facts if g else None), g, inst, facts if g else None)
            resp = E.parse_json(raw)
            ev = E.evaluate_explanation(resp, inst, held.kg, facts if g else None)
            ev["id"] = inst["id"]
            res[mode].append(ev)
            texts.append({"id": inst["id"], "mode": mode, "explanation": (resp or {}).get("explanation", ""),
                          "recommendation": (resp or {}).get("recommendation", "")})
    summ = {}
    for m in ("grounded", "ungrounded"):
        summ[m] = {}
        for k in ("supported", "contradicted", "unsupported", "hallucination", "kg_supported", "faithful_to_model", "citation_valid", "n_claims"):
            v = np.array([r[k] for r in res[m]], float)
            v = v[~np.isnan(v)]
            summ[m][k] = {"mean": float(v.mean()) if len(v) else None, "ci95": bootstrap_ci(v) if len(v) > 1 else None}
    a = [r["hallucination"] for r in res["grounded"]]; b = [r["hallucination"] for r in res["ungrounded"]]
    summ["paired_hallucination_grounded_vs_ungrounded"] = paired_test(a, b)
    out["datasets"][ds] = {"n": len(insts), "summary": summ, "n_cand": int(len(cand))}
    json.dump({"instances": [E.public_view(i) for i in insts], "results": res, "texts": texts},
              open(os.path.join(RESULTS, "explain", f"{ds}_{args.llm}_detail.json"), "w"), indent=1, default=float)
    # blinded human-evaluation sheet (random A/B order) + key
    by = {}
    for t in texts:
        by.setdefault(t["id"], {})[t["mode"]] = t
    for iid, d in list(by.items())[:20]:
        flip = bool(rng.integers(2))
        A, B = (d["ungrounded"], d["grounded"]) if flip else (d["grounded"], d["ungrounded"])
        sheet.append({"item": iid, "A_explanation": A["explanation"], "A_recommendation": A["recommendation"],
                      "B_explanation": B["explanation"], "B_recommendation": B["recommendation"],
                      "A_is": A["mode"], "rating_A_correctness_1to5": "", "rating_B_correctness_1to5": "",
                      "rating_A_usefulness_1to5": "", "rating_B_usefulness_1to5": "", "preferred_AorB": ""})
    held.kg.to_json(os.path.join(RESULTS, "explain", f"{ds}_heldout_kg.json"))

json.dump(out, open(os.path.join(RESULTS, "explain", f"summary_{args.llm}.json"), "w"), indent=1, default=float)
with open(os.path.join(RESULTS, "explain", f"human_eval_sheet_{args.llm}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
    w.writeheader(); w.writerows(sheet)
for ds, d in out["datasets"].items():
    print(ds, "n=", d["n"])
    for m in ("grounded", "ungrounded"):
        s = d["summary"][m]
        print(f"  {m:11s} supported={s['supported']['mean']:.2f} contradicted={s['contradicted']['mean']:.2f} unsupported={s['unsupported']['mean']:.2f} "
              f"halluc={s['hallucination']['mean']:.2f} faithful_to_model={s['faithful_to_model']['mean']:.2f}")
