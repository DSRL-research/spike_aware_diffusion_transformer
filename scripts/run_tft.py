import argparse
import copy

import torch

from configs import DATASETS, dataset_module
from src.baselines import tft
from src.datasets import SeriesData, make_datasets, make_loader
from src.pipeline import RESULTS, save_predictions, score_split, write_json
from src.seed import seed_everything

DEVICE = "cuda"
LOADER_WORKERS = 4
EVAL_BATCH = 64


def fit(model, train_loader, val_loader) -> list:
    s = tft.TRAINING
    _, loss_mod = tft.tft_modules()
    quantiles = torch.tensor(tft.QUANTILES, device=DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=s["learning_rate"])
    loss_of = lambda b: loss_mod.get_quantiles_loss_and_q_risk(
        model({k: b[k].to(DEVICE) for k in tft.MODEL_KEYS})["predicted_quantiles"], b["target"].to(DEVICE),
        quantiles)[0]
    best, best_state, reference, wait, history = float("inf"), None, float("inf"), 0, []
    for epoch in range(1, s["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for b in train_loader:
            optimizer.zero_grad()
            loss = loss_of(b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss in epoch {epoch}")
            loss.backward()
            for p in model.parameters():
                if p.grad is not None:
                    torch.nn.utils.clip_grad_norm_(p, s["max_gradient_norm"])
            optimizer.step()
            total, n = total + loss.item() * len(b["target"]), n + len(b["target"])
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for b in val_loader:
                vt, vn = vt + loss_of(b).item() * len(b["target"]), vn + len(b["target"])
        val = vt / vn
        history.append(dict(epoch=epoch, train_loss=total / n, val_loss=val))
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        if val < reference - s["min_delta"]:
            reference, wait = val, 0
        else:
            wait += 1
            if wait >= s["patience"]:
                break
    model.load_state_dict(best_state)
    return history


def run(dataset: str, seed: int) -> dict:
    ds_mod = dataset_module(dataset)
    out = RESULTS / dataset / "tft" / f"seed_{seed}"
    seed_everything(seed)
    series = SeriesData(ds_mod.DATA)
    data = make_datasets(ds_mod.DATA, series)
    train, val, test = (tft.TFTWindows(data[k]) for k in ("train", "val", "test"))
    model = tft.build_model(train).to(DEVICE)
    train_loader = make_loader(train, tft.TRAINING["batch_size"], shuffle=True, seed=seed, drop_last=True,
                               num_workers=LOADER_WORKERS)
    history = fit(model, train_loader, make_loader(val, EVAL_BATCH, shuffle=False, seed=seed,
                                                   num_workers=LOADER_WORKERS))
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    pred = tft.predict(model, make_loader(test, EVAL_BATCH, shuffle=False, seed=seed, num_workers=LOADER_WORKERS),
                       DEVICE)
    save_predictions(out / "predictions_test.npz", pred)
    metrics = score_split(ds_mod, pred)
    write_json(out / "metrics.json", dict(test=metrics, history=history))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    for seed in args.seeds or dataset_module(args.dataset).SEEDS:
        m = run(args.dataset, seed)
        print(f"TFT {args.dataset} seed {seed}: R2 {m['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
