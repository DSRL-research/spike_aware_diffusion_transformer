import argparse

import numpy as np

from configs import DATASETS, dataset_module
from src.eval.metrics import SPIKE_KS
from src.eval.significance import p_text, run_tests, signed
from src.pipeline import RESULTS, day_table, load_predictions, model_dir, score_split, write_json

OURS = ("diffusion", "s1", "s2", "s3")
BASELINES = ("transformer", "dlinear", "tft", "patchtst", "itransformer", "timegrad", "csdi")
NAMES = {"diffusion": "Diffusion only", "s1": "S1", "s2": "S2", "s3": "S3", "transformer": "Transformer",
         "dlinear": "DLinear", "tft": "TFT", "patchtst": "PatchTST", "itransformer": "iTransformer",
         "timegrad": "TimeGrad", "csdi": "CSDI"}
LABELS = {"mae": "MAE", "rmse": "RMSE"}
LABELS.update({f"spike_mae_{k}": f"Spike-MAE k={k}" for k in SPIKE_KS})
LABELS.update({f"spike_rmse_{k}": f"Spike-RMSE k={k}" for k in SPIKE_KS})
TABLES = [(f"spike metrics, k = {k}", (f"spike_mae_{k}", f"spike_rmse_{k}")) for k in SPIKE_KS]
TABLES.append(("overall metrics", ("mae", "rmse")))


def cell(t: dict, scale: float) -> str:
    star = "*" if t["p_holm"] < 0.05 else ""
    return (f"{signed(t['diff'] * scale)} [{signed(t['low'] * scale)}, {signed(t['high'] * scale)}] | "
            f"{p_text(t['p_holm'])}{star}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    unit, scale = ds.UNIT
    preds = {m: [load_predictions(model_dir(args.dataset, m, s) / "predictions_test.npz") for s in ds.SEEDS]
             for m in OURS + BASELINES}
    r2 = {m: float(np.mean([score_split(ds, p)["r2"] for p in preds[m]])) for m in OURS}
    best = max(OURS, key=r2.get)
    tables = {m: [day_table(ds, p) for p in ps] for m, ps in preds.items()}
    lines = [f"# {args.dataset}: paired block bootstrap on the overlap-averaged test forecasts ({unit})", "",
             f"Difference (first minus second, mean over seeds {', '.join(map(str, ds.SEEDS))}) with its 95% bootstrap "
             f"interval and the Holm-corrected p-value; {ds.BLOCK_DAYS}-day blocks; * p < 0.05.", "",
             f"## {NAMES[best]} against the baselines (highest mean R² among our models)", ""]
    out = {"best": best}
    for title, metrics in TABLES:
        tests = {f"{b}|{m}": (best, b, m) for b in BASELINES for m in metrics}
        res = run_tests(tests, tables, ds.BLOCK_DAYS)
        out[title] = res
        header = " | ".join(f"Δ {LABELS[m]} [95% CI] | p" for m in metrics)
        lines += [f"### {title}", "", f"| baseline | {header} |", "|---|" + "---|---|" * len(metrics)]
        lines += [f"| {NAMES[b]} | " + " | ".join(cell(res[f"{b}|{m}"], scale) for m in metrics) + " |"
                  for b in BASELINES]
        lines.append("")
    lines += ["## Integration strategies against diffusion only (Holm over S1, S2, S3 per metric)", "",
              "| metric | " + " | ".join(f"{NAMES[s]} Δ [95% CI] | p" for s in OURS[1:]) + " |",
              "|---|" + "---|---|" * 3]
    out["strategies"] = {}
    for m in LABELS:
        res = run_tests({s: (s, "diffusion", m) for s in OURS[1:]}, tables, ds.BLOCK_DAYS)
        out["strategies"][m] = res
        lines.append(f"| {LABELS[m]} | " + " | ".join(cell(res[s], scale) for s in OURS[1:]) + " |")
    write_json(RESULTS / args.dataset / "significance.json", out)
    (RESULTS / args.dataset / "significance.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
