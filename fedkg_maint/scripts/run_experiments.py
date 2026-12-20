"""Resumable experiment queue. Appends one JSON record per run to results/runs.jsonl (skips finished runs).

Usage: python scripts/run_experiments.py [group ...]   groups: cmapss_main azure_main cmapss_dp hetero nfact azure_dp
"""
import os, sys, time, gc, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from fedkg.common import set_threads, append_jsonl, read_jsonl, RESULTS
from fedkg.data_cmapss import build_cmapss
from fedkg.data_azure import build_azure
from fedkg.models import RegTask, ClfTask
from fedkg.fl import run_method

ARGS = sys.argv[1:]
QUICK = "--quick" in ARGS
SUFFIX = "_quick" if QUICK else ""
SHARD = next((a.split("=")[1] for a in ARGS if a.startswith("--shard=")), None)   # e.g. --shard=0/4
THREADS = int(next((a.split("=")[1] for a in ARGS if a.startswith("--threads=")), 1))
GROUP_ARGS = [a for a in ARGS if not a.startswith("--")]
OUT = os.path.join(RESULTS, f"runs{SUFFIX}.jsonl")
MODELS = os.path.join(RESULTS, f"models{SUFFIX}")
MU = 0.0003  # FedProx mu, tuned on a separate seed using training-factory metrics only
if QUICK:   # tiny configuration: validates the whole pipeline in a few minutes, results are meaningless
    SEEDS5 = SEEDS3 = SEEDS2 = range(2)
    CM = AZ = dict(rounds=4, local_steps=10, mu=MU, eval_every=2)
    CM_DP = AZ_DP = dict(rounds=2, local_steps=5, mu=MU, eval_every=1)
else:
    SEEDS5, SEEDS3, SEEDS2 = range(5), range(3), range(2)
    CM = dict(rounds=30, local_steps=40, mu=MU, eval_every=2)
    AZ = dict(rounds=40, local_steps=40, mu=MU, eval_every=5)
    CM_DP = dict(rounds=20, local_steps=30, mu=MU, eval_every=5)
    AZ_DP = dict(rounds=20, local_steps=30, mu=MU, eval_every=5)


def done_keys():
    return {r["key"] for r in read_jsonl(OUT)}


def run(key, meta, method, clients, held, task, cfg, seed, dp=None, mia=False, save=None):
    if key in DONE:
        return
    if SHARD:
        i, n = map(int, SHARD.split("/"))
        if zlib.crc32(key.encode()) % n != i:
            return
    t = time.time()
    r = run_method(method, clients, held, task, cfg, seed, dp=dp, mia=mia)
    st = r.pop("_states")
    if save and st["global"] is not None:
        os.makedirs(MODELS, exist_ok=True)
        torch.save({"state": st["global"], "feats": clients[0].extra["feats"], "cfg": r["cfg"]}, os.path.join(MODELS, save))
    r.update(meta, key=key)
    append_jsonl(OUT, r)
    DONE.add(key)
    h = {k: round(v, 3) for k, v in r["heldout"].items() if k in ("rmse", "prauc", "f1")}
    print(f"[{time.strftime('%H:%M:%S')}] {key} {time.time()-t:.0f}s heldout={h}", flush=True)


def cmapss_main():
    for use_kg in (True, False):
        cl, held = build_cmapss(use_kg=use_kg, mia=use_kg)
        methods = ["fedavg", "fedprox", "fedper", "local", "central", "local_heldout"] if use_kg else ["fedavg"]
        for seed in SEEDS5:
            for m in methods:
                v = "kg" if use_kg else "nokg"
                run(f"cmapss_main|{m}|{v}|{seed}", dict(exp="main", dataset="cmapss", method=m, variant=v, seed=seed),
                    m, cl, held, RegTask(), CM, seed, mia=(use_kg and m == "fedavg"),
                    save="cmapss_fedavg_seed0.pt" if (use_kg and m == "fedavg" and seed == 0) else None)
        del cl, held; gc.collect()


def azure_main():
    for use_kg in (True, False):
        cl, held = build_azure(use_kg=use_kg)
        methods = ["fedavg", "fedprox", "fedper", "local", "central", "local_heldout"] if use_kg else ["fedavg"]
        for seed in SEEDS5:
            for m in methods:
                v = "kg" if use_kg else "nokg"
                run(f"azure_main|{m}|{v}|{seed}", dict(exp="main", dataset="azure", method=m, variant=v, seed=seed),
                    m, cl, held, ClfTask(), AZ, seed,
                    save="azure_fedavg_seed0.pt" if (use_kg and m == "fedavg" and seed == 0) else None)
        del cl, held; gc.collect()


def cmapss_dp():
    cl, held = build_cmapss(use_kg=True, mia=True)
    for seed in SEEDS3:
        run(f"cmapss_dp|fedavg|nodp|{seed}", dict(exp="dp", dataset="cmapss", method="fedavg", variant="nodp", sigma=0.0, seed=seed),
            "fedavg", cl, held, RegTask(), CM_DP, seed, mia=True)
        for sg in (0.7, 1.0, 2.0):
            run(f"cmapss_dp|fedavg|s{sg}|{seed}", dict(exp="dp", dataset="cmapss", method="fedavg", variant=f"sigma{sg}", sigma=sg, seed=seed),
                "fedavg", cl, held, RegTask(), CM_DP, seed, dp=dict(sigma=sg, clip=1.0), mia=True)


def hetero():
    for seed in SEEDS3:
        for h in (0.0, 0.5, 1.0):
            cl, held = build_cmapss(hetero=h, seed=seed, with_test=False)
            for m in ("fedavg", "fedper"):
                run(f"hetero|{m}|{h}|{seed}", dict(exp="hetero", dataset="cmapss", method=m, variant=f"h{h}", hetero=h, seed=seed),
                    m, cl, held, RegTask(), CM, seed)
            del cl, held; gc.collect()


def nfact():
    for seed in SEEDS3:
        for n in (3, 6, 9):
            cl, held = build_cmapss(n_factories=n, seed=seed, with_test=False)
            run(f"nfact|fedavg|{n}|{seed}", dict(exp="nfact", dataset="cmapss", method="fedavg", variant=f"n{n}", n_factories=n, seed=seed),
                "fedavg", cl, held, RegTask(), CM, seed)
            del cl, held; gc.collect()


def azure_dp():
    cl, held = build_azure(use_kg=True)
    for seed in SEEDS2:
        run(f"azure_dp|fedavg|nodp|{seed}", dict(exp="dp", dataset="azure", method="fedavg", variant="nodp", sigma=0.0, seed=seed),
            "fedavg", cl, held, ClfTask(), AZ_DP, seed, mia=True)
        for sg in (1.0, 2.0):
            run(f"azure_dp|fedavg|s{sg}|{seed}", dict(exp="dp", dataset="azure", method="fedavg", variant=f"sigma{sg}", sigma=sg, seed=seed),
                "fedavg", cl, held, ClfTask(), AZ_DP, seed, dp=dict(sigma=sg, clip=1.0), mia=True)


GROUPS = dict(cmapss_main=cmapss_main, azure_main=azure_main, cmapss_dp=cmapss_dp, hetero=hetero, nfact=nfact, azure_dp=azure_dp)

if __name__ == "__main__":
    set_threads(THREADS)
    DONE = done_keys()
    for g in (GROUP_ARGS or list(GROUPS)):
        print("== group", g, flush=True)
        GROUPS[g]()
    print("ALL DONE", flush=True)
