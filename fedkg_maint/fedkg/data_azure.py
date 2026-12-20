"""Microsoft Azure Predictive Maintenance: factories = machine models (model1..model4).

* Task: will component k (k=1..4) fail within the next 24h?  Input: last 24 hourly steps of
  [4 telemetry (locally z-scored), 5 error-code counts, 4 days-since-maintenance, machine age] (+ 8 KG channels).
* Factories differ in size, machine age and failure-mode mix (model3 and model4 never have comp3 failures).
* Held-out factory: model4 (never used for training; evaluated on its test period).
* Temporal split inside every factory: train < 2015-08-01 <= val < 2015-09-01 <= test (labels never cross a boundary).
"""
import os
import numpy as np
import pandas as pd
import torch

from .clients import Client
from .common import DATA
from . import kg as KGM

W, HORIZON = 24, 24
AZ_T_TRAIN = "2015-08-01 06:00:00"
AZ_T_VAL = "2015-09-01 06:00:00"
CACHE = os.path.join(DATA, "azure", ".arrays_cache.npz")  # built on first use (delete to rebuild)


def load_arrays(root=None):
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        return {k: z[k] for k in z.files}
    root = root or os.path.join(DATA, "azure")
    rd = lambda n: pd.read_csv(os.path.join(root, n), parse_dates=["datetime"]) if n != "PdM_machines.csv" else pd.read_csv(os.path.join(root, n))
    tele, err, mnt, fail, mach = rd("PdM_telemetry.csv"), rd("PdM_errors.csv"), rd("PdM_maint.csv"), rd("PdM_failures.csv"), rd("PdM_machines.csv")
    t0 = tele["datetime"].min()
    hr = lambda s: ((s - t0) / pd.Timedelta("1h")).astype(int).to_numpy()
    mids = np.sort(mach["machineID"].unique())
    M = len(mids)
    mi = {m: i for i, m in enumerate(mids)}
    T = int(hr(tele["datetime"]).max()) + 1
    TE = np.zeros((M, T, 4), np.float32)
    ti = tele["machineID"].map(mi).to_numpy()
    TE[ti, hr(tele["datetime"])] = tele[["volt", "rotate", "pressure", "vibration"]].to_numpy(np.float32)
    ER = np.zeros((M, T, 5), np.float32)
    h = hr(err["datetime"]); ok = (h >= 0) & (h < T)
    np.add.at(ER, (err["machineID"].map(mi).to_numpy()[ok], h[ok], err["errorID"].str[-1].astype(int).to_numpy()[ok] - 1), 1)
    FA = np.zeros((M, T, 4), np.float32)
    h = hr(fail["datetime"]); ok = (h >= 0) & (h < T)
    FA[fail["machineID"].map(mi).to_numpy()[ok], h[ok], fail["failure"].str[-1].astype(int).to_numpy()[ok] - 1] = 1
    MA = np.zeros((M, T, 4), np.float32)
    DY = np.full((M, T, 4), 365.0, np.float32)
    hh = np.arange(T)
    for (m, c), g in mnt.groupby(["machineID", "comp"]):
        ci, mx = int(c[-1]) - 1, mi[m]
        mh = np.sort(hr(g["datetime"]))
        inr = mh[(mh >= 0) & (mh < T)]
        MA[mx, inr, ci] = 1
        idx = np.searchsorted(mh, hh, side="right") - 1
        d = np.where(idx >= 0, (hh - mh[np.maximum(idx, 0)]) / 24.0, 365.0)
        DY[mx, :, ci] = np.minimum(d, 365.0)
    arr = dict(tele=TE, err=ER, fail=FA, maint=MA, days=DY,
               age=mach.set_index("machineID").loc[mids, "age"].to_numpy(np.float32),
               model=mach.set_index("machineID").loc[mids, "model"].to_numpy(str), mids=mids,
               t_train=np.array(int(((pd.Timestamp(AZ_T_TRAIN) - t0) / pd.Timedelta("1h")))),
               t_val=np.array(int(((pd.Timestamp(AZ_T_VAL) - t0) / pd.Timedelta("1h")))))
    np.savez(CACHE, **arr)
    return arr


def _factory_arrays(G, sel):
    A = {k: G[k][sel] for k in ("tele", "err", "fail", "maint", "days", "age")}
    A["machine_ids"] = G["mids"][sel]
    return A


def _windows(F, fail_cs, ts, ms_sel, stride):
    """Gather windows ending at hours in `ts` (array) for every machine in F (M,T,D)."""
    ts = np.asarray(ts)[::stride]
    mm, tt = np.meshgrid(np.arange(F.shape[0]), ts, indexing="ij")
    mm, tt = mm.ravel(), tt.ravel()
    X = F[mm[:, None], tt[:, None] + np.arange(-W + 1, 1)[None, :]]
    Y = fail_cs[mm, tt + HORIZON] - fail_cs[mm, tt]       # failures in (t, t+H]
    return torch.from_numpy(X.astype(np.float32)), torch.from_numpy((Y > 0).astype(np.float32))


def make_factory(name, G, sel, use_kg=True, stride_train=4, stride_val=6, stride_test=2):
    A = _factory_arrays(G, sel)
    tt, tv = int(G["t_train"]), int(G["t_val"])
    T = A["tele"].shape[1]
    # local normalisation: statistics from the factory's own training period only
    mu = A["tele"][:, :tt].reshape(-1, 4).mean(0)
    sd = A["tele"][:, :tt].reshape(-1, 4).std(0) + 1e-6
    A["tele_z"] = ((A["tele"] - mu) / sd).astype(np.float32)
    kg = KGM.build_azure_kg(name, A, tt)
    age = np.repeat((A["age"] / 20.0)[:, None, None], T, axis=1)
    F = np.concatenate([A["tele_z"], A["err"], A["days"] / 100.0, age], axis=-1)
    feats = ["volt", "rotate", "pressure", "vibration"] + [f"error{i}" for i in range(1, 6)] + \
            [f"days_comp{i}" for i in range(1, 5)] + ["age"]
    if use_kg:
        F = np.concatenate([F, KGM.azure_channels(kg, A["err"], A["days"])], axis=-1)
        feats += KGM.KG_CH_AZURE
    F = F.astype(np.float32)
    cs = np.concatenate([np.zeros((F.shape[0], 1, 4), np.float32), np.cumsum(A["fail"], axis=1)], axis=1)
    # cs[m, t+1] - cs[m, t'+1] indexing: define fail_cs so that fail_cs[t+H]-fail_cs[t] counts failures at hours t+1..t+H
    fail_cs = cs[:, 1:]
    tr_ts = np.arange(W - 1, tt - HORIZON)
    va_ts = np.arange(tt, tv - HORIZON)
    te_ts = np.arange(tv, T - HORIZON - 1)
    Xtr, ytr = _windows(F, fail_cs, tr_ts, None, stride_train)
    Xva, yva = _windows(F, fail_cs, va_ts, None, stride_val)
    Xte, yte = _windows(F, fail_cs, te_ts, None, stride_test)
    c = Client(name, Xtr, ytr, Xva, yva, Xte, yte, kg=kg)
    c.extra["nonmember"] = (Xva, yva)   # MIA non-members: later-period (validation) windows of the same machines
    c.extra.update(feats=feats, n_machines=int(F.shape[0]),
                   fail_counts={f"comp{i+1}": int(A["fail"][:, :tt, i].sum()) for i in range(4)})
    return c


def build_azure(heldout="model4", use_kg=True, **kw):
    G = load_arrays()
    models = sorted(set(G["model"]))
    clients = []
    for m in models:
        if m == heldout:
            continue
        clients.append(make_factory(m, G, np.where(G["model"] == m)[0], use_kg, **kw))
    held = make_factory(f"{heldout}(held-out)", G, np.where(G["model"] == heldout)[0], use_kg, **kw)
    return clients, held


def heterogeneity_report():
    G = load_arrays()
    rows = []
    for m in sorted(set(G["model"])):
        s = np.where(G["model"] == m)[0]
        T = G["fail"].shape[1]
        r = {"factory": m, "machines": len(s), "mean_age": float(G["age"][s].mean()),
             "volt_mean": float(G["tele"][s, :, 0].mean()), "rotate_mean": float(G["tele"][s, :, 1].mean()),
             "pressure_mean": float(G["tele"][s, :, 2].mean()), "vibration_mean": float(G["tele"][s, :, 3].mean())}
        for i in range(4):
            r[f"comp{i+1}_failures_per_machine_yr"] = float(G["fail"][s, :, i].sum() / len(s))
        rows.append(r)
    return pd.DataFrame(rows)
