"""Federated learning engine: FedAvg, FedProx, FedPer (personalised), plus the two reference setups
(local-only in each factory, centralised on pooled data) and the optional record-level DP-SGD mechanism.

All methods get the same initialisation (per seed), optimiser, batch size and the same *per-factory* compute budget
(rounds x local_steps SGD steps per factory; centralised gets the sum over factories), so comparisons are fair.
"""
import math
import time
import numpy as np
import torch
from torch.func import functional_call, vmap, grad

from .common import seed_all
from .models import make_model, n_params
from .metrics import best_f1_threshold
from . import privacy as P

SHARED = {
    "fedavg": lambda k: True,
    "fedprox": lambda k: True,
    "fedper": lambda k: k.startswith("enc."),   # personalised: local head, shared encoder
}
DEFAULT_CFG = dict(rounds=30, local_steps=40, bs=128, lr=3e-3, mu=0.01, hidden=32, eval_every=2, delta=1e-5)


def _clone(sd):
    return {k: v.detach().clone() for k, v in sd.items()}


def local_train(model, state, X, y, task, steps, bs, lr, gen, mu=0.0, ref=None, dp=None):
    """Run `steps` Adam steps from `state` on (X, y). With dp: record-level DP-SGD (per-sample clip + Gaussian noise).
    With mu>0: FedProx proximal term mu/2 ||w - w_global||^2."""
    model.load_state_dict(state)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    if dp is not None:
        def f(p, x, yy):
            return task.loss(functional_call(model, p, (x[None],)), yy[None])
        psg = vmap(grad(f), in_dims=(None, 0, 0))
    for _ in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen)
        xb, yb = X[idx], y[idx]
        if dp is None:
            opt.zero_grad()
            task.loss(model(xb), yb).backward()
        else:
            params = {k: v.detach() for k, v in model.named_parameters()}
            g = psg(params, xb, yb)
            norms = torch.sqrt(sum((g[k].flatten(1) ** 2).sum(1) for k in g))
            scale = (dp["clip"] / (norms + 1e-12)).clamp(max=1.0)
            for k, p in model.named_parameters():
                gs = (g[k] * scale.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
                gs = gs + dp["sigma"] * dp["clip"] * torch.randn(gs.shape, generator=gen)
                p.grad = gs / bs
        if mu > 0:
            for k, p in model.named_parameters():
                p.grad += mu * (p.detach() - ref[k])
        opt.step()
    return _clone(model.state_dict())


def _lr(cfg, r):
    return cfg["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * r / cfg["rounds"])))


def _avg(dicts):
    return {k: float(np.nanmean([d[k] for d in dicts])) for k in dicts[0]}


def _wavg_states(states, weights, keys=None):
    w = np.asarray(weights, float) / np.sum(weights)
    return {k: sum(float(wi) * s[k] for wi, s in zip(w, states)) for k in states[0] if keys is None or keys(k)}


def _thresholds(task, model, clients, states):
    """Locally chosen decision thresholds (best F1 on each factory's own validation split); global = mean."""
    thr = {}
    for c in clients:
        if c.Xva is None or len(c.Xva) == 0:
            continue
        model.load_state_dict(states[c.name])
        s = task.scores(model, c.Xva)
        thr[c.name] = best_f1_threshold(s, c.yva.numpy().max(1))[0]
    return thr


def run_method(method, clients, held, task, cfg, seed, dp=None, mia=False):
    cfg = {**DEFAULT_CFG, **cfg}
    seed_all(seed)
    in_dim = clients[0].Xtr.shape[-1]
    model = make_model(task, in_dim, cfg["hidden"])
    init = _clone(model.state_dict())
    gen = torch.Generator().manual_seed(seed)
    R, S, bs = cfg["rounds"], cfg["local_steps"], cfg["bs"]
    K = len(clients)
    t0 = time.time()
    curve, comm_mb = [], 0.0
    shared = SHARED.get(method)
    n_shared = n_params(init, shared) if shared else 0

    def held_eval_states(g_state=None, head_states=None, ws=None):
        """State(s) used to score the held-out factory."""
        if method == "fedper":
            st = _clone(g_state)
            for k in head_states[0]:
                st[k] = sum(float(w) * h[k] for w, h in zip(ws, head_states)) / float(sum(ws))
            return [st]
        return [g_state]

    def held_primary(states):
        ms = []
        for st in states:
            model.load_state_dict(st)
            ms.append(task.evaluate(model, held.Xte, held.yte)[task.primary])
        return float(np.mean(ms))

    client_states, held_states = {}, []

    if method == "local":
        for c in clients:
            st = _clone(init)
            for r in range(R):
                st = local_train(model, st, c.Xtr, c.ytr, task, S, bs, _lr(cfg, r), gen, dp=dp)
            client_states[c.name] = st
        held_states = list(client_states.values())
    elif method == "local_heldout":   # reference only: the new site trains on its OWN labelled data
        st = _clone(init)
        for r in range(R):
            st = local_train(model, st, held.Xtr, held.ytr, task, S, bs, _lr(cfg, r), gen, dp=dp)
        client_states = {held.name: st}
        held_states = [st]
    elif method == "central":
        X = torch.cat([c.Xtr for c in clients]); y = torch.cat([c.ytr for c in clients])
        st = _clone(init)
        for r in range(R):
            st = local_train(model, st, X, y, task, S * K, bs, _lr(cfg, r), gen, dp=dp)
            if (r + 1) % cfg["eval_every"] == 0:
                curve.append({"round": r + 1, "held": held_primary([st]), "comm_mb": 0.0})
        client_states = {c.name: st for c in clients}
        held_states = [st]
    elif method in SHARED:
        g = _clone(init)
        heads = {c.name: _clone(init) for c in clients}
        mu = cfg["mu"] if method == "fedprox" else 0.0
        for r in range(R):
            ups, ws = [], []
            for c in clients:
                st = {**g, **{k: v for k, v in heads[c.name].items() if not shared(k)}}  # personal part stays local
                new = local_train(model, st, c.Xtr, c.ytr, task, S, bs, _lr(cfg, r), gen, mu=mu, ref=st, dp=dp)
                ups.append({k: v for k, v in new.items() if shared(k)})
                heads[c.name] = {k: v for k, v in new.items() if not shared(k)} or heads[c.name]
                ws.append(c.n)
            g = {**g, **_wavg_states(ups, ws)}
            comm_mb += 2 * K * n_shared * 4 / 1e6
            if (r + 1) % cfg["eval_every"] == 0 or r + 1 == R:
                hs = held_eval_states(g, [heads[c.name] for c in clients] if method == "fedper" else None, ws)
                curve.append({"round": r + 1, "held": held_primary(hs), "comm_mb": comm_mb})
        client_states = {c.name: {**g, **{k: v for k, v in heads[c.name].items() if not shared(k)}} for c in clients}
        held_states = held_eval_states(g, [heads[c.name] for c in clients] if method == "fedper" else None, ws)
    else:
        raise ValueError(method)

    # ---- final evaluation ---------------------------------------------------------------------------------
    res = {"method": method, "seed": seed, "cfg": cfg, "train_s": time.time() - t0, "comm_mb": comm_mb,
           "n_params": n_params(init), "n_shared": n_shared, "curve": curve}
    thr_c, thr_held = {}, None
    if task.name == "clf":
        if method == "local_heldout":
            thr_c = _thresholds(task, model, [held], client_states)
            thr_held = [thr_c[held.name]]
        else:
            thr_c = _thresholds(task, model, clients, client_states)
            if method == "local":
                thr_held = [thr_c[c.name] for c in clients]
            else:
                thr_held = [float(np.mean(list(thr_c.values())))] * len(held_states)
        gthr = float(np.mean(list(thr_c.values()))) if thr_c else None
        res["thresholds"] = thr_c
    # held-out
    ms = []
    for i, st in enumerate(held_states):
        model.load_state_dict(st)
        ms.append(task.evaluate(model, held.Xte, held.yte, thr=None if thr_held is None else thr_held[i]))
    res["heldout"] = _avg(ms)
    # local (in-distribution) tests
    res["local"] = {}
    tgt = [held] if method == "local_heldout" else clients
    for c in tgt:
        if c.Xte is None:
            continue
        model.load_state_dict(client_states[c.name])
        res["local"][c.name] = task.evaluate(model, c.Xte, c.yte, thr=thr_c.get(c.name) if task.name == "clf" else None)
    if res["local"]:
        res["local_macro"] = _avg(list(res["local"].values()))
    # privacy accounting + empirical leakage
    if dp is not None:
        eps = {c.name: P.epsilon(min(bs / c.n, 1.0), dp["sigma"], R * S, cfg["delta"]) for c in (tgt if method == "local_heldout" else clients)}
        res["dp"] = {"sigma": dp["sigma"], "clip": dp["clip"], "delta": cfg["delta"], "eps": eps, "eps_max": max(eps.values())}
    if mia:
        aucs = {}
        for c in clients:
            if "nonmember" not in c.extra:
                continue
            model.load_state_dict(client_states[c.name])
            aucs[c.name] = P.mia_auc(model, task, (c.Xtr, c.ytr), c.extra["nonmember"], seed=seed)
        res["mia_auc"] = aucs
        if aucs:
            res["mia_auc_mean"] = float(np.mean(list(aucs.values())))
    res["_states"] = {"global": held_states[0] if method != "local" else None}
    return res
