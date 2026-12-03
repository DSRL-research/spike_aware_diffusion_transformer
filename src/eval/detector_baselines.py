import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.datasets import STD_EPS

GRU_TRAINING = dict(lr=5e-4, weight_decay=0.01, batch_size=64, epochs=40, patience=6, grad_clip=1.0, ema_decay=0.995)
GBM = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0)
LOGISTIC = dict(max_iter=2000, C=1.0)


def arrays(ds) -> dict:
    items = [ds[i] for i in range(len(ds))]
    return dict(hist=np.stack([it["hist"][:, 0].numpy() for it in items]),
                hist_feat=np.stack([it["hist_feat"].numpy() for it in items]),
                fut_feat=np.stack([it["fut_feat"].numpy() for it in items]),
                label=np.stack([it["label"][:, 0].numpy() for it in items]))


def tabular(a: dict, days: int) -> np.ndarray:
    N, F = a["label"].shape
    L = a["hist"].shape[1]
    idx = np.array([[L - 24 * j + h for j in range(1, days + 1)] for h in range(F)])
    last24 = a["hist"][:, -24:]
    window_stats = np.stack([a["hist"][:, -1], last24.mean(1), last24.max(1), last24.std(1)], axis=1)
    per_window = np.concatenate([window_stats, a["hist_feat"][:, -1]], axis=1)
    lead = np.broadcast_to(np.eye(F)[None], (N, F, F))
    return np.concatenate([a["fut_feat"], lead, a["hist"][:, idx],
                           np.broadcast_to(per_window[:, None, :], (N, F, per_window.shape[1]))],
                          axis=2).reshape(N * F, -1)


def logistic_probs(x_train, y_train, x_eval: tuple) -> tuple:
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(**LOGISTIC).fit(scaler.transform(x_train), y_train)
    return tuple(model.predict_proba(scaler.transform(x))[:, 1] for x in x_eval)


def gbm_probs(x_train, y_train, x_eval: tuple, seed: int) -> tuple:
    model = HistGradientBoostingClassifier(**GBM, random_state=seed).fit(x_train, y_train)
    return tuple(model.predict_proba(x)[:, 1] for x in x_eval)


def tp_margins(series, ds_split, k: float) -> np.ndarray:
    he = series.windows["hist_end"].to_numpy()[ds_split.indices]
    L, F = series.cfg.history, series.cfg.horizon
    j = series.obs_cols.index("obs__theoretical_power")
    hist = np.stack([series.history_values[e - L:e] for e in he]).astype(np.float32)
    threshold = hist.mean(1) + k * (hist.std(1) + STD_EPS)
    return np.stack([series.obs_raw[e:e + F, j] for e in he]) - threshold[:, None]


class PlainGRU(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_fut: int, horizon: int):
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_fut + horizon, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))
        self.register_buffer("lead", torch.eye(horizon))

    def forward(self, hist, hist_feat, fut_feat):
        _, h = self.gru(torch.cat([hist, hist_feat], dim=-1))
        B = hist.shape[0]
        z = torch.cat([h[-1][:, None, :].expand(B, self.horizon, -1), fut_feat, self.lead.expand(B, -1, -1)], dim=-1)
        return self.head(z).squeeze(-1)
