"""Privacy mechanisms for federated training.

* Record-level DP-SGD inside each factory's local training (per-sample gradient clipping + Gaussian noise).
  The factory only ever releases model updates computed under DP-SGD, so every update leaving a factory is
  (eps, delta)-DP w.r.t. that factory's training windows (post-processing covers aggregation).
* Rényi-DP accountant for the (Poisson-)subsampled Gaussian mechanism with integer orders (Mironov et al. 2019),
  converted to (eps, delta) with the tighter conversion of Balle et al. 2020.
* Loss-threshold membership inference attack used as an empirical leakage probe.

Caveat (also in the README): the guarantee is per training *window*. Windows of the same engine/machine overlap and are
strongly correlated, so the per-engine (or per-machine) guarantee is weaker (group privacy).
"""
import math
import numpy as np
import torch
from scipy.special import gammaln, logsumexp

from .metrics import auc_roc

ORDERS = list(range(2, 65)) + [80, 96, 128, 192, 256]


def _log_binom(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def rdp_sgm(q, sigma, alpha):
    """RDP of the Poisson-subsampled Gaussian mechanism at integer order alpha."""
    if q == 0:
        return 0.0
    if q >= 1.0:
        return alpha / (2 * sigma ** 2)
    ks = np.arange(0, alpha + 1)
    logs = (_log_binom(alpha, ks) + (alpha - ks) * math.log(1 - q) + ks * math.log(q)
            + (ks ** 2 - ks) / (2 * sigma ** 2))
    return float(logsumexp(logs) / (alpha - 1))


def epsilon(q, sigma, steps, delta=1e-5, orders=ORDERS):
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for a in orders:
        r = steps * rdp_sgm(q, sigma, a)
        eps = r - (math.log(delta) + math.log(a)) / (a - 1) + math.log((a - 1) / a)
        best = min(best, eps)
    return max(best, 0.0)


@torch.no_grad()
def per_sample_losses(model, task, X, y, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        o = model(X[i:i + bs])
        out.append(task.per_sample_loss(o, y[i:i + bs]))
    return torch.cat(out).numpy()


def mia_auc(model, task, member, nonmember, n=3000, seed=0):
    """Loss-threshold membership inference: AUC of separating training windows (members) from windows of unseen
    engines of the same factory (non-members) using -loss as the membership score. 0.5 = no leakage detected."""
    rng = np.random.default_rng(seed)
    Xm, ym = member
    Xn, yn = nonmember
    im = rng.choice(len(Xm), min(n, len(Xm)), replace=False)
    inn = rng.choice(len(Xn), min(n, len(Xn)), replace=False)
    lm = per_sample_losses(model, task, Xm[im], ym[im])
    ln = per_sample_losses(model, task, Xn[inn], yn[inn])
    return auc_roc(-lm, -ln)
