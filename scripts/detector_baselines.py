import argparse
import copy
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from configs import DATASETS, dataset_module
from src.datasets import SeriesData, make_datasets, make_loader
from src.eval import detector_baselines as db
from src.eval.detector_metrics import best_f1_threshold, ece, threshold_metrics
from src.pipeline import RESULTS, detector_dir, write_json
from src.seed import seed_everything

CPU_THREADS = 8
COLUMNS = {"auprc": "AUPRC", "auroc": "AUROC", "f1": "F1", "precision": "Precision", "recall": "Recall", "ece": "ECE"}
NAMES = {"detector": "Detector", "gru": "Plain GRU", "tp_threshold": "Threshold on theoretical power",
         "logistic": "Logistic regression", "gbm": "Gradient boosting"}


def scores(p_val, y_val, p_test, y_test) -> dict:
    out = dict(auprc=float(average_precision_score(y_test.ravel(), p_test.ravel())),
               auroc=float(roc_auc_score(y_test.ravel(), p_test.ravel())), ece=ece(p_test, y_test))
    out.update(threshold_metrics(p_test, y_test, best_f1_threshold(p_val, y_val)))
    return out


def gru_probs(ds: dict, hidden: int, seed: int) -> tuple:
    torch.set_num_threads(CPU_THREADS)
    tr = db.GRU_TRAINING
    seed_everything(seed)
    item = ds["train"][0]
    horizon, n_fut = item["fut_feat"].shape
    model = db.PlainGRU(1 + item["hist_feat"].shape[1], hidden, n_fut, horizon)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    x = lambda b: (b["hist"].float(), b["hist_feat"].float(), b["fut_feat"].float())

    @torch.no_grad()
    def logits(net, split):
        net.eval()
        return np.concatenate([net(*x(b)).numpy() for b in make_loader(ds[split], 256, False, seed, num_workers=4)])

    y_val = np.stack([ds["val"][i]["label"][:, 0].numpy() for i in range(len(ds["val"]))])
    best, best_state, wait = -1.0, None, 0
    for epoch in range(1, tr["epochs"] + 1):
        model.train()
        for b in make_loader(ds["train"], tr["batch_size"], True, seed + epoch, drop_last=True, num_workers=4):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(*x(b)), b["label"][:, :, 0].float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(tr["ema_decay"]).add_(pm, alpha=1 - tr["ema_decay"])
        auprc = float(average_precision_score(y_val.ravel(), logits(ema, "val").ravel()))
        if auprc > best:
            best, best_state, wait = auprc, copy.deepcopy(ema.state_dict()), 0
        else:
            wait += 1
            if wait >= tr["patience"]:
                break
    ema.load_state_dict(best_state)
    sigmoid = lambda z: 1 / (1 + np.exp(-z.astype(np.float64)))
    return sigmoid(logits(ema, "val")), sigmoid(logits(ema, "test"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds_mod = dataset_module(args.dataset)
    series = SeriesData(ds_mod.DATA)
    ds = make_datasets(ds_mod.DATA, series)
    arr = {s: db.arrays(ds[s]) for s in ("train", "val", "test")}
    y_val, y_test = arr["val"]["label"], arr["test"]["label"]
    days = ds_mod.DATA.history // 24 if args.dataset.startswith("wind") else 7
    X = {s: db.tabular(arr[s], days) for s in arr}
    y_train = arr["train"]["label"].ravel()
    rows = {"detector": [], "gru": [], "logistic": [], "gbm": []}
    for seed in ds_mod.DETECTOR_SEEDS:
        folder = detector_dir(args.dataset)
        if seed != ds_mod.DETECTOR_SEED:
            folder = folder / f"seed_{seed}"
        rows["detector"].append(json.loads((folder / "metrics.json").read_text())["metrics"]["test"])
        p_val, p_test = gru_probs(ds, ds_mod.detector().detector.d_model, seed)
        rows["gru"].append(scores(p_val, y_val, p_test, y_test))
        p_val, p_test = db.gbm_probs(X["train"], y_train, (X["val"], X["test"]), seed)
        rows["gbm"].append(scores(p_val.reshape(y_val.shape), y_val, p_test.reshape(y_test.shape), y_test))
    p_val, p_test = db.logistic_probs(X["train"], y_train, (X["val"], X["test"]))
    rows["logistic"].append(scores(p_val.reshape(y_val.shape), y_val, p_test.reshape(y_test.shape), y_test))
    if "future__obs__theoretical_power" in series.fut_feature_names:
        k = ds_mod.DATA.spike_k
        margins = {s: db.tp_margins(series, ds[s], k) for s in ("train", "val", "test")}
        scale = float(np.std(margins["train"]))
        platt = LogisticRegression().fit(margins["train"].reshape(-1, 1) / scale, y_train)
        prob = lambda m: platt.predict_proba(m.reshape(-1, 1) / scale)[:, 1].reshape(m.shape)
        rows["tp_threshold"] = [scores(prob(margins["val"]), y_val, prob(margins["test"]), y_test)]
    lines = [f"# {args.dataset}: spike detectors on the test split (mean ± std over seeds where n > 1)", "",
             "| model | n | " + " | ".join(COLUMNS.values()) + " |",
             "|---|---|" + "---|" * len(COLUMNS)]
    for name, runs in rows.items():
        cells = [f"{np.mean([r[c] for r in runs]):.3f}" + (f" ± {np.std([r[c] for r in runs], ddof=1):.3f}"
                                                           if len(runs) > 1 else "") for c in COLUMNS]
        lines.append(f"| {NAMES[name]} | {len(runs)} | " + " | ".join(cells) + " |")
    write_json(RESULTS / args.dataset / "detector_baselines.json", rows)
    (RESULTS / args.dataset / "detector_baselines.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
