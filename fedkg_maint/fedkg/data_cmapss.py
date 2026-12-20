"""NASA C-MAPSS: simulate factories from the four sub-datasets, local normalisation, windows, targets.

Factories = FD001..FD004 (different operating conditions / fault modes). One factory (default FD004, the hardest:
6 operating conditions + 2 fault modes) is HELD OUT: never used for training, only used to test generalisation to
a new site. Its own scaler/KG are built from its own data (as a real new site would do locally).
"""
import os
import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from scipy.stats import wasserstein_distance

from .clients import Client
from .common import DATA
from . import kg as KGM

COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = list(KGM.CMAPSS_SENSORS.keys())  # 14 informative sensors (constant sensors s1,5,6,10,16,18,19 dropped)
OPS = ["op1", "op2", "op3"]
RUL_CAP = 125
FAULT_MODES_BY_FD = {1: {"HPC_degradation"}, 2: {"HPC_degradation"},
                     3: {"HPC_degradation", "Fan_degradation"}, 4: {"HPC_degradation", "Fan_degradation"}}


def load_fd(fd, root=None):
    root = root or os.path.join(DATA, "cmapss")
    rd = lambda n: pd.read_csv(os.path.join(root, n), sep=r"\s+", header=None, names=COLS, usecols=range(26))
    tr, te = rd(f"train_FD00{fd}.txt"), rd(f"test_FD00{fd}.txt")
    rul = np.loadtxt(os.path.join(root, f"RUL_FD00{fd}.txt"))
    for d in (tr, te):
        d["fd"] = fd
        d["uid"] = fd * 10000 + d["unit"]
    mx = tr.groupby("unit")["cycle"].transform("max")
    tr["rul"] = np.minimum(mx - tr["cycle"], RUL_CAP).astype(np.float32)
    return tr, te, rul


class LocalScaler:
    """Per-factory normalisation. Statistics are computed ONLY from the factory's own data (never shared).
    Multi-condition factories are normalised per operating-condition cluster (KMeans on the 3 operating settings)."""

    def fit(self, df):
        ops = df[OPS].to_numpy(np.float64)
        self.k = 6 if ops[:, 0].std() > 1.0 else 1
        if self.k > 1:
            self.om, self.os = ops.mean(0), ops.std(0) + 1e-9
            self.km = KMeans(self.k, n_init=3, random_state=0).fit((ops - self.om) / self.os)
            lab = self.km.labels_
        else:
            lab = np.zeros(len(df), int)
        X = df[SENSORS].to_numpy(np.float64)
        self.mu = np.stack([X[lab == c].mean(0) if (lab == c).any() else X.mean(0) for c in range(self.k)])
        self.sd = np.stack([np.maximum(X[lab == c].std(0), 1e-4) if (lab == c).any() else X.std(0) for c in range(self.k)])
        return self

    def transform(self, df):
        out = df.copy()
        ops = df[OPS].to_numpy(np.float64)
        lab = self.km.predict((ops - self.om) / self.os) if self.k > 1 else np.zeros(len(df), int)
        X = (df[SENSORS].to_numpy(np.float64) - self.mu[lab]) / self.sd[lab]
        out[SENSORS] = X.astype(np.float32)
        return out


def _windows(df, feats, W, stride, ycol="rul"):
    Xs, ys = [], []
    for _, g in df.groupby("uid", sort=False):
        a = g[feats].to_numpy(np.float32)
        if len(a) < W:
            continue
        v = np.lib.stride_tricks.sliding_window_view(a, W, axis=0).transpose(0, 2, 1)  # (n-W+1, W, F)
        Xs.append(v[::stride])
        ys.append(g[ycol].to_numpy(np.float32)[W - 1:][::stride])
    return np.concatenate(Xs), np.concatenate(ys)


def _last_windows(df, feats, W):
    Xs = []
    for _, g in df.groupby("uid", sort=False):
        a = g[feats].to_numpy(np.float32)
        if len(a) < W:
            a = np.vstack([np.repeat(a[:1], W - len(a), 0), a])
        Xs.append(a[-W:])
    return np.stack(Xs)


def _all_test_windows(df, rul_final, feats, W, stride):
    """Windows over test engines with RUL labels (used as non-members in the membership-inference test)."""
    d = df.copy()
    n = d.groupby("uid")["cycle"].transform("max")
    uid_rul = dict(zip(sorted(d["uid"].unique()), rul_final))
    d["rul"] = np.minimum(d["uid"].map(uid_rul) + (n - d["cycle"]), RUL_CAP).astype(np.float32)
    return _windows(d, feats, W, stride)


def make_factory(name, df_train, df_test, rul_test, fault_modes, use_kg=True, W=30, stride=2, mia=False):
    scaler = LocalScaler().fit(df_train)
    dtr = scaler.transform(df_train)
    kg = KGM.build_cmapss_kg(name, dtr, fault_modes)
    feats = list(SENSORS)
    if use_kg:
        for k, v in KGM.cmapss_channels(kg, dtr).items():
            dtr[k] = v.astype(np.float32)
        feats += KGM.KG_CH_CMAPSS
    Xtr, ytr = _windows(dtr, feats, W, stride)
    c = Client(name=name, Xtr=torch.from_numpy(Xtr), ytr=torch.from_numpy(ytr / RUL_CAP), kg=kg)
    c.extra["feats"], c.extra["scaler"] = feats, scaler
    if df_test is not None:
        dte = scaler.transform(df_test)
        if use_kg:
            for k, v in KGM.cmapss_channels(kg, dte).items():
                dte[k] = v.astype(np.float32)
        c.Xte = torch.from_numpy(_last_windows(dte, feats, W))
        c.yte = torch.from_numpy(np.minimum(rul_test, RUL_CAP).astype(np.float32))  # true RUL (capped), cycles
        if mia:
            Xn, yn = _all_test_windows(dte, rul_test, feats, W, 5)
            c.extra["nonmember"] = (torch.from_numpy(Xn), torch.from_numpy(yn / RUL_CAP))
    return c


def build_cmapss(train_fds=(1, 2, 3), heldout_fd=4, n_factories=3, hetero=1.0, use_kg=True, seed=0,
                 window=30, stride=2, mia=False, with_test=True):
    """Returns (clients, heldout_client).

    n_factories: total training factories (multiple of len(train_fds)); each sub-dataset is split into n/len engines groups.
    hetero in [0,1]: probability that an engine stays in its own sub-dataset's factory; otherwise it is reassigned to a
    random factory (hetero=1: natural non-IID; hetero=0: fully mixed / ~IID)."""
    rng = np.random.default_rng(seed)
    raw = {fd: load_fd(fd) for fd in list(train_fds) + [heldout_fd]}
    groups = {fd: [] for fd in train_fds}
    for fd in train_fds:
        for uid in raw[fd][0]["uid"].unique():
            g = fd if rng.random() < hetero else int(rng.choice(train_fds))
            groups[g].append((fd, uid))
    k = n_factories // len(train_fds)
    clients = []
    for fd in train_fds:
        eng = groups[fd]
        rng.shuffle(eng)
        for j, part in enumerate(np.array_split(np.arange(len(eng)), k)):
            sel = [eng[i] for i in part]
            if not sel:
                continue
            df = pd.concat([raw[f][0][raw[f][0]["uid"].isin([u for ff, u in sel if ff == f])] for f in train_fds])
            fms = set().union(*[FAULT_MODES_BY_FD[f] for f in {f for f, _ in sel}])
            nm = f"FD00{fd}" if k == 1 else f"FD00{fd}_{j}"
            te = raw[fd][1] if (with_test and k == 1 and hetero >= 1.0) else None
            rl = raw[fd][2] if te is not None else None
            clients.append(make_factory(nm, df, te, rl, fms, use_kg, window, stride, mia=mia and te is not None))
    tr, te, rul = raw[heldout_fd]
    held = make_factory(f"FD00{heldout_fd}(held-out)", tr, te, rul, FAULT_MODES_BY_FD[heldout_fd], use_kg, window, stride)
    return clients, held


def heterogeneity_report(fds=(1, 2, 3, 4), n=4000, seed=0):
    """Mean 1-D Wasserstein distance (over the 14 sensors, in units of pooled std) between factories' raw data,
    and between their operating-condition counts: documents that the factories are non-identically distributed."""
    rng = np.random.default_rng(seed)
    dfs = {fd: load_fd(fd)[0] for fd in fds}
    pooled_sd = pd.concat(dfs.values())[SENSORS].std()
    rows = []
    for a in fds:
        for b in fds:
            if a >= b:
                continue
            da = dfs[a][SENSORS].sample(n, random_state=int(rng.integers(1e6)))
            db = dfs[b][SENSORS].sample(n, random_state=int(rng.integers(1e6)))
            w = np.mean([wasserstein_distance(da[s], db[s]) / pooled_sd[s] for s in SENSORS])
            rows.append({"factory_a": f"FD00{a}", "factory_b": f"FD00{b}", "mean_wasserstein_raw": float(w)})
    return pd.DataFrame(rows)
