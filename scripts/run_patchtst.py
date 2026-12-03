import argparse
import copy

import numpy as np
import torch

from configs import dataset_module
from src.baselines import patchtst as pt
from src.datasets import SeriesData, make_datasets, make_loader
from src.pipeline import RESULTS, save_predictions, score_split, write_json
from src.seed import seed_everything

DATASETS = ("heat", "wind")
DEVICE = "cuda"
LOADER_WORKERS = 4


def fit(model, train_loader, val_loader, s: dict) -> list:
    optimizer = torch.optim.Adam(model.parameters(), lr=s["learning_rate"])
    criterion = torch.nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer=optimizer, steps_per_epoch=len(train_loader),
                                                    pct_start=s["pct_start"], epochs=s["train_epochs"],
                                                    max_lr=s["learning_rate"])
    best, best_state, counter, history = None, None, 0, []
    for epoch in range(s["train_epochs"]):
        model.train()
        losses = []
        for b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(b["x"].float().to(DEVICE)), b["y"].float().to(DEVICE))
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
            if s["lradj"] == "TST":
                pt.adjust_learning_rate(optimizer, scheduler)
                scheduler.step()
        model.eval()
        with torch.no_grad():
            val = float(np.average([criterion(model(b["x"].float().to(DEVICE)), b["y"].float().to(DEVICE)).item()
                                    for b in val_loader]))
        history.append(dict(epoch=epoch + 1, train_loss=float(np.average(losses)), val_loss=val))
        if best is None or val < best:
            best, best_state, counter = val, copy.deepcopy(model.state_dict()), 0
        else:
            counter += 1
            if counter >= s["patience"]:
                break
        if s["lradj"] != "TST":
            pt.adjust_learning_rate_epoch(optimizer, epoch + 1, s)
    model.load_state_dict(best_state)
    return history


def run(dataset: str, seed: int) -> dict:
    ds_mod, settings = dataset_module(dataset), pt.SETTINGS[dataset]
    out = RESULTS / dataset / "patchtst" / f"seed_{seed}"
    seed_everything(seed)
    series = SeriesData(ds_mod.DATA)
    data = make_datasets(ds_mod.DATA, series)
    model = pt.build_model(ds_mod.DATA.history, ds_mod.DATA.horizon, **settings["model"]).to(DEVICE)
    train, val, test = (pt.PatchTSTWindows(data[k]) for k in ("train", "val", "test"))
    s = settings["training"]
    train_loader = make_loader(train, s["batch_size"], shuffle=True, seed=seed, drop_last=True,
                               num_workers=LOADER_WORKERS)
    history = fit(model, train_loader, make_loader(val, 256, shuffle=False, seed=seed, num_workers=LOADER_WORKERS), s)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    pred = pt.predict(model, make_loader(test, 256, shuffle=False, seed=seed, num_workers=LOADER_WORKERS), DEVICE)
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
        print(f"PatchTST {args.dataset} seed {seed}: R2 {m['r2']:.4f}", flush=True)


if __name__ == "__main__":
    main()
