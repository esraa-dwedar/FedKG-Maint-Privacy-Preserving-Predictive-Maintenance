import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def nasa_score(pred, true):
    """Asymmetric C-MAPSS scoring function (Saxena et al. 2008): late predictions are penalised more."""
    d = np.asarray(pred, dtype=float) - np.asarray(true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def best_f1_threshold(scores, y):
    """Threshold maximising F1 on (scores, y). Returns (threshold, f1)."""
    if y.sum() == 0:
        return 0.5, 0.0
    p, r, t = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def f1_at(scores, y, thr):
    pred = scores >= thr
    tp = float((pred & (y == 1)).sum())
    fp = float((pred & (y == 0)).sum())
    fn = float(((~pred) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-12)


def prauc(scores, y):
    return float(average_precision_score(y, scores)) if y.sum() > 0 else float("nan")


def paired_test(a, b):
    """Paired t-test across seeds (a vs b): mean difference, p-value, Cohen's dz."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    if n < 2 or np.allclose(d.std(ddof=1), 0):
        return {"n": n, "mean_diff": float(d.mean()) if n else float("nan"), "p": float("nan"), "dz": float("nan")}
    t, p = stats.ttest_rel(a, b)
    return {"n": n, "mean_diff": float(d.mean()), "p": float(p), "dz": float(d.mean() / d.std(ddof=1))}


def bootstrap_ci(x, n_boot=2000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, len(x), replace=True).mean() for _ in range(n_boot)]
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def auc_roc(pos_scores, neg_scores):
    """AUC for separating two score sets (used for membership inference)."""
    y = np.r_[np.ones(len(pos_scores)), np.zeros(len(neg_scores))]
    return float(roc_auc_score(y, np.r_[pos_scores, neg_scores]))
