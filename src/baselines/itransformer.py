import importlib.util
import sys
import types
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from configs.base import ROOT
from src.baselines.loading import own_namespace

ITRANSFORMER_DIR = ROOT / "third_party" / "iTransformer"
MODEL = dict(e_layers=3, d_model=512, d_ff=512, n_heads=8, dropout=0.1, activation="gelu", factor=1, use_norm=True,
             class_strategy="projection", output_attention=False, embed="timeF", freq="h")
SETTINGS = {
    "heat": dict(model=dict(e_layers=2, d_model=512, d_ff=2048),
                 training=dict(learning_rate=1e-4, batch_size=128, train_epochs=3, patience=3)),
    "wind": dict(model=dict(e_layers=2, d_model=128, d_ff=128),
                 training=dict(learning_rate=1e-4, batch_size=32, train_epochs=10, patience=3)),
}


def itransformer_module():
    name = "official_itransformer"
    if name not in sys.modules:
        if "reformer_pytorch" not in sys.modules:
            try:
                import reformer_pytorch
            except ImportError:
                stub = types.ModuleType("reformer_pytorch")
                stub.LSHSelfAttention = None
                sys.modules["reformer_pytorch"] = stub
        own_namespace(ITRANSFORMER_DIR)
        spec = importlib.util.spec_from_file_location(name, ITRANSFORMER_DIR / "model" / "iTransformer.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def build_model(history: int, horizon: int, **overrides):
    return itransformer_module().Model(SimpleNamespace(seq_len=history, pred_len=horizon, **dict(MODEL, **overrides)))


class ITransformerWindows(Dataset):
    def __init__(self, base):
        self.base = base
        names = list(base.series.hist_feature_names)
        self.mark_idx = [i for i, n in enumerate(names) if n.startswith("cal__")]
        self.var_idx = [i for i, n in enumerate(names) if not n.startswith("cal__")]

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        feat = it["hist_feat"]
        return {"x": torch.cat([feat[:, self.var_idx], it["hist"]], dim=1), "x_mark": feat[:, self.mark_idx],
                "y": it["fut"], "window": it["window"], "mean": it["mean"], "std": it["std"], "fut_raw": it["fut_raw"],
                "label": it["label"][:, 0]}


def forward(model, b, device):
    x = b["x"].float().to(device)
    mark = b["x_mark"].float().to(device) if b["x_mark"].shape[-1] else None
    return model(x, mark, None, None)[:, :, -1:]


def adjust_learning_rate(optimizer, epoch: int, learning_rate: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = learning_rate * (0.5 ** ((epoch - 1) // 1))


@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    out = {k: [] for k in ("pred_norm", "y_true", "spike", "mean", "std", "window")}
    for b in loader:
        out["pred_norm"].append(forward(model, b, device)[:, :, 0].cpu().numpy())
        out["y_true"].append(b["fut_raw"].numpy())
        out["spike"].append(b["label"].bool().numpy())
        for k in ("mean", "std", "window"):
            out[k].append(b[k].numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["hist_end"] = loader.dataset.base.series.windows["hist_end"].to_numpy()[res["window"]]
    return res
