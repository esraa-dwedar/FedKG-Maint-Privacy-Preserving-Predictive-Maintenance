import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import rmse, nasa_score, prauc, f1_at, best_f1_threshold

RUL_CAP = 125.0


class SeqNet(nn.Module):
    """LSTM encoder + MLP head. Parameter names start with 'enc.' / 'head.' so FedPer can share only the encoder."""

    def __init__(self, in_dim, out_dim, hidden=32, head_hidden=32):
        super().__init__()
        self.enc = nn.LSTM(in_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, head_hidden), nn.ReLU(), nn.Linear(head_hidden, out_dim))

    def forward(self, x):
        return self.head(self.enc(x)[0][:, -1])


class RegTask:
    """Remaining Useful Life regression (C-MAPSS). Targets are RUL/125; metrics in cycles."""
    name, out_dim, primary, higher_better = "reg", 1, "rmse", False

    def loss(self, out, y):
        return F.mse_loss(out.squeeze(-1), y)

    def per_sample_loss(self, out, y):
        return (out.squeeze(-1) - y) ** 2

    def predict(self, out):
        return out.squeeze(-1).clamp(0, 1) * RUL_CAP

    def evaluate(self, model, X, y_cycles, thr=None, **kw):
        p = predict_np(model, self, X)
        return {"rmse": rmse(p, y_cycles.numpy()), "score": nasa_score(p, y_cycles.numpy())}


class ClfTask:
    """Failure of component k within the next 24h (multi-label, 4 comps). Any-failure score = 1 - prod(1 - p_k)."""
    name, out_dim, primary, higher_better = "clf", 4, "prauc", True

    def __init__(self, pos_weight=4.0):
        self.pw = torch.tensor(pos_weight)

    def loss(self, out, y):
        return F.binary_cross_entropy_with_logits(out, y, pos_weight=self.pw)

    def per_sample_loss(self, out, y):
        return F.binary_cross_entropy_with_logits(out, y, pos_weight=self.pw, reduction="none").mean(-1)

    def predict(self, out):
        return torch.sigmoid(out)

    @staticmethod
    def any_score(p):
        return 1 - np.prod(1 - p, axis=1)

    def scores(self, model, X):
        return self.any_score(predict_np(model, self, X))

    def evaluate(self, model, X, y, thr=None, **kw):
        s = self.scores(model, X)
        ya = y.numpy().max(1)
        out = {"prauc": prauc(s, ya), "pos_rate": float(ya.mean())}
        if thr is not None:
            out["f1"] = f1_at(s, ya, thr)
        out["f1_oracle"] = best_f1_threshold(s, ya)[1]  # diagnostic only
        return out


@torch.no_grad()
def predict_np(model, task, X, bs=4096):
    model.eval()
    outs = [task.predict(model(X[i:i + bs])) for i in range(0, len(X), bs)]
    return torch.cat(outs).numpy()


def make_model(task, in_dim, hidden=32):
    return SeqNet(in_dim, task.out_dim, hidden)


def n_params(state, keys=None):
    return int(sum(v.numel() for k, v in state.items() if keys is None or keys(k)))
