import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from configs.base import ROOT
from src.baselines.loading import own_namespace

PATCHTST_DIR = ROOT / "third_party" / "PatchTST" / "PatchTST_supervised"
MODEL = dict(e_layers=3, n_heads=16, d_model=128, d_ff=256, dropout=0.2, fc_dropout=0.2, head_dropout=0.0, individual=0,
             patch_len=16, stride=8, padding_patch="end", revin=1, affine=0, subtract_last=0, decomposition=0,
             kernel_size=25)
SETTINGS = {
    "heat": dict(model=dict(d_model=16, n_heads=4, d_ff=128, dropout=0.3, fc_dropout=0.3, patch_len=24, stride=2),
                 training=dict(learning_rate=2.5e-3, batch_size=16, train_epochs=100, patience=100, lradj="constant",
                               pct_start=0.3)),
    "wind": dict(model={}, training=dict(learning_rate=1e-4, batch_size=128, train_epochs=100, patience=20, lradj="TST",
                                         pct_start=0.4)),
}


def patchtst_module():
    name = "official_patchtst"
    if name not in sys.modules:
        own_namespace(PATCHTST_DIR)
        spec = importlib.util.spec_from_file_location(name, PATCHTST_DIR / "models" / "PatchTST.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def build_model(history: int, horizon: int, **overrides):
    args = SimpleNamespace(enc_in=1, seq_len=history, pred_len=horizon, **dict(MODEL, **overrides))
    return patchtst_module().Model(args)


class PatchTSTWindows(Dataset):
    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        return {"x": it["hist"], "y": it["fut"], "window": it["window"], "mean": it["mean"], "std": it["std"],
                "fut_raw": it["fut_raw"], "label": it["label"][:, 0]}


def adjust_learning_rate(optimizer, scheduler) -> None:
    for group in optimizer.param_groups:
        group["lr"] = scheduler.get_last_lr()[0]


def adjust_learning_rate_epoch(optimizer, epoch: int, settings: dict) -> None:
    lr = settings["learning_rate"]
    if settings["lradj"] == "type1":
        new = lr * (0.5 ** ((epoch - 1) // 1))
    elif settings["lradj"] == "type3":
        new = lr if epoch < 3 else lr * (0.9 ** ((epoch - 3) // 1))
    elif settings["lradj"] == "constant":
        new = lr
    else:
        raise ValueError(f"lradj {settings['lradj']!r} not implemented")
    for group in optimizer.param_groups:
        group["lr"] = new


@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    out = {k: [] for k in ("pred_norm", "y_true", "spike", "mean", "std", "window")}
    for b in loader:
        out["pred_norm"].append(model(b["x"].float().to(device))[:, :, 0].cpu().numpy())
        out["y_true"].append(b["fut_raw"].numpy())
        out["spike"].append(b["label"].bool().numpy())
        for k in ("mean", "std", "window"):
            out[k].append(b[k].numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["hist_end"] = loader.dataset.base.series.windows["hist_end"].to_numpy()[res["window"]]
    return res
