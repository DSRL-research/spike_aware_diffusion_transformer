import importlib
import sys
import types

import numpy as np
import torch
from torch.utils.data import Dataset

from configs.base import ROOT

TFT_DIR = ROOT / "third_party" / "tft-torch"
KNOWN_LAGS = ("tgt_level__lag_24", "tgt_level__lag_168", "tgt_level__same_hour_mean_7d")
QUANTILES = [0.1, 0.5, 0.9]
MODEL = dict(state_size=160, dropout=0.1, attention_heads=4, lstm_layers=1, output_quantiles=QUANTILES)
TRAINING = dict(learning_rate=0.001, max_gradient_norm=0.01, batch_size=64, epochs=100, patience=5, min_delta=1e-4)
MODEL_KEYS = ("historical_ts_numeric", "future_ts_numeric", "static_feats_categorical")


class Config(dict):
    def __getattr__(self, key):
        value = self[key]
        return Config(value) if isinstance(value, dict) else value


def tft_modules():
    if "omegaconf" not in sys.modules:
        try:
            import omegaconf
        except ImportError:
            stub = types.ModuleType("omegaconf")
            stub.DictConfig = dict
            sys.modules["omegaconf"] = stub
    if str(TFT_DIR) not in sys.path:
        sys.path.insert(0, str(TFT_DIR))
    return importlib.import_module("tft_torch.tft"), importlib.import_module("tft_torch.loss")


class TFTWindows(Dataset):
    def __init__(self, base):
        self.base = base
        s = base.series
        names = s.hist_feature_names
        self.historical = ["target"] + list(names)
        self.lag_cols = [s.level_cols.index(n) for n in KNOWN_LAGS if n in names]
        self.future = list(s.fut_feature_names) + [n for n in KNOWN_LAGS if n in names]

    def data_props(self) -> dict:
        return dict(num_historical_numeric=len(self.historical), num_future_numeric=len(self.future),
                    num_static_categorical=1, static_categorical_cardinalities=[1])

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        it = self.base[i]
        s, F = self.base.series, self.base.cfg.horizon
        he = int(s.windows["hist_end"].iloc[int(it["window"])])
        mean, std = float(it["mean"]), float(it["std"])
        fut = it["fut_feat"]
        if self.lag_cols:
            lags = torch.from_numpy(((s.level[he:he + F][:, self.lag_cols] - mean) / std).astype(np.float32))
            fut = torch.cat([fut, lags], dim=1)
        return {
            "historical_ts_numeric": torch.cat([it["hist"], it["hist_feat"]], dim=1),
            "future_ts_numeric": fut,
            "static_feats_categorical": torch.zeros(1, dtype=torch.long),
            "target": it["fut"][:, 0],
            "window": it["window"], "mean": it["mean"], "std": it["std"], "fut_raw": it["fut_raw"],
            "label": it["label"][:, 0],
        }


def build_model(dataset: TFTWindows):
    tft, _ = tft_modules()
    config = Config(model=dict(MODEL), task_type="regression", target_window_start=None,
                    data_props=dataset.data_props())
    return tft.TemporalFusionTransformer(config)


@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    mid = QUANTILES.index(0.5)
    out = {k: [] for k in ("quantiles", "y_true", "spike", "mean", "std", "window")}
    for b in loader:
        out["quantiles"].append(model({k: b[k].to(device) for k in MODEL_KEYS})["predicted_quantiles"].cpu().numpy())
        out["y_true"].append(b["fut_raw"].numpy())
        out["spike"].append(b["label"].bool().numpy())
        for k in ("mean", "std", "window"):
            out[k].append(b[k].numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["pred_norm"] = res.pop("quantiles")[..., mid]
    res["hist_end"] = loader.dataset.base.series.windows["hist_end"].to_numpy()[res["window"]]
    return res
