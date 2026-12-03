import argparse
from dataclasses import replace

import numpy as np

from configs import DATASETS, dataset_module
from src.eval.metrics import KEYS, format_row, table_header
from src.eval.significance import p_text, run_tests, signed
from src.pipeline import RESULTS, day_table, load_predictions, model_dir, run_forecaster, score_split, write_json

MODELS = ("diffusion", "direct", "s1", "s2", "s3")
NAMES = {"diffusion": "Diffusion only", "direct": "Direct regression", "s1": "S1", "s2": "S2", "s3": "S3"}
METRICS = ("mae", "rmse", "spike_mae_1.5", "spike_rmse_1.5")


def train(dataset: str, seed: int) -> None:
    ds = dataset_module(dataset)
    out = model_dir(dataset, "direct", seed)
    if (out / "predictions_test.npz").exists():
        return
    cfg = replace(ds.forecaster("diffusion"), name=f"{dataset}/direct", model_type="diffusion_direct")
    run_forecaster(cfg, seed, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    unit, scale = ds.UNIT
    for seed in ds.SEEDS:
        train(args.dataset, seed)
    preds = {m: [load_predictions(model_dir(args.dataset, m, s) / "predictions_test.npz") for s in ds.SEEDS]
             for m in MODELS}
    rows = {m: [score_split(ds, p) for p in ps] for m, ps in preds.items()}
    best = max(("s1", "s2", "s3"), key=lambda m: np.mean([r["r2"] for r in rows[m]]))
    tables = {m: [day_table(ds, p) for p in ps] for m, ps in preds.items()}
    tests = {f"direct|diffusion|{m}": ("direct", "diffusion", m) for m in METRICS}
    tests.update({f"{best}|direct|{m}": (best, "direct", m) for m in METRICS})
    res = run_tests(tests, tables, ds.BLOCK_DAYS)
    scaled = {k: [{m: x[m] * (1 if m in ("r2", "smape") else scale) for m in KEYS} for x in v] for k, v in rows.items()}
    lines = [f"# {args.dataset}: direct multi-horizon regression, test, seeds {', '.join(map(str, ds.SEEDS))} ({unit})",
             ""] + table_header() + [format_row(NAMES[m], scaled[m]) for m in MODELS]
    lines += ["", f"Paired block bootstrap ({ds.BLOCK_DAYS}-day blocks), Holm over {len(tests)} tests, * p < 0.05.", "",
              "| comparison | metric | Δ | 95% CI | p |", "|---|---|---|---|---|"]
    for key, t in res.items():
        a, b, m = key.split("|")
        lines.append(f"| {NAMES[a]} - {NAMES[b]} | {m} | {signed(t['diff'] * scale)} | [{signed(t['low'] * scale)}, "
                     f"{signed(t['high'] * scale)}] | {p_text(t['p_holm'])}{'*' if t['p_holm'] < 0.05 else ''} |")
    write_json(RESULTS / args.dataset / "direct.json", dict(metrics=scaled, tests=res))
    (RESULTS / args.dataset / "direct.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
