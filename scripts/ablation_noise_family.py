import argparse
import json
from pathlib import Path

from configs import DATASETS, dataset_module
from configs.base import NoiseConfig
from src.datasets import SeriesData
from src.eval.metrics import summarize
from src.eval.significance import p_text, run_tests, signed
from src.integration import s1_shift
from src.models.spike_probs import SpikeProbTable
from src.pipeline import (RESULTS, day_table, load_predictions, model_dir, probabilities_path, run_forecaster,
                          save_predictions, score_split, write_json)

FAMILIES = ("gaussian", "student_t")
MODELS = ("diffusion", "s1", "s2", "s3")
LABELS = {"johnson_su": "Johnson-SU", "gaussian": "Gaussian", "student_t": "Student-t"}
COLUMNS = (("mae", "MAE"), ("rmse", "RMSE"), ("r2", None), ("spike_mae_1.5", "Spike-MAE"),
           ("spike_rmse_1.5", "Spike-RMSE"))


def family_dir(dataset: str, fam: str, model: str, seed: int) -> Path:
    if fam == "johnson_su":
        return model_dir(dataset, model, seed)
    return RESULTS / dataset / f"noise_{fam}" / model / f"seed_{seed}"


def noise_config(dataset: str, fam: str) -> NoiseConfig:
    params = json.loads((RESULTS / dataset / "noise_families.json").read_text())[fam]
    return NoiseConfig(family=fam, student_df=params.get("student_df", 5), base=dict(params["base"]),
                       clamp_a=tuple(params["clamp_a"]), clamp_b=tuple(params["clamp_b"]),
                       clamp_loc=tuple(params["clamp_loc"]), clamp_scale=tuple(params["clamp_scale"]))


def train(dataset: str) -> None:
    ds = dataset_module(dataset)
    kappa, beta = ds.S1
    table = SpikeProbTable(probabilities_path(dataset), SeriesData(ds.DATA)).probs
    for fam in FAMILIES:
        for seed in ds.SEEDS:
            for model in ("diffusion", "s2", "s3"):
                out = family_dir(dataset, fam, model, seed)
                if not (out / "predictions_test.npz").exists():
                    run_forecaster(ds.forecaster(model, noise_config(dataset, fam)), seed, out,
                                   probabilities_path(dataset), eq32=ds.EQ32.get(model, 0.0))
            for split in ("val", "test"):
                pred = load_predictions(family_dir(dataset, fam, "diffusion", seed) / f"predictions_{split}.npz")
                pred["pred_norm"] = pred["pred_norm"] + s1_shift(table[pred["window"]], kappa, beta)
                save_predictions(family_dir(dataset, fam, "s1", seed) / f"predictions_{split}.npz", pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    train(args.dataset)
    unit, scale = ds.UNIT
    preds = {(fam, m): [load_predictions(family_dir(args.dataset, fam, m, s) / "predictions_test.npz")
                        for s in ds.SEEDS] for fam in ("johnson_su",) + FAMILIES for m in MODELS}
    tables = {key: [day_table(ds, p) for p in ps] for key, ps in preds.items()}
    tests = {(fam, m, metric): ((fam, m), ("johnson_su", m), metric) for fam in FAMILIES for m in MODELS
             for metric, label in COLUMNS if label}
    res = run_tests(tests, tables, ds.BLOCK_DAYS)
    lines = [f"# {args.dataset}: noise families, test, seeds {', '.join(map(str, ds.SEEDS))} ({unit}); Δ = difference "
             f"to the same model with Johnson-SU noise, * Holm p < 0.05 over {len(tests)} tests "
             f"(paired block bootstrap, {ds.BLOCK_DAYS}-day blocks)", "",
             "| model | noise | MAE | RMSE | R² | Spike-MAE | Spike-RMSE |", "|---|---|---|---|---|---|---|"]
    out = {}
    for m in MODELS:
        for fam in ("johnson_su",) + FAMILIES:
            per_seed = [{k: v * (1 if k in ("r2", "smape") else scale) for k, v in score_split(ds, p).items()}
                        for p in preds[(fam, m)]]
            s = summarize(per_seed)
            out[f"{m}|{fam}"] = s
            cells = []
            for k, label in COLUMNS:
                d = 4 if k == "r2" else 2
                cell = f"{s[k]['mean']:.{d}f}±{s[k]['std']:.{d}f}"
                if fam != "johnson_su" and label:
                    t = res[(fam, m, k)]
                    cell += f" Δ = {signed(t['diff'] * scale)}" + ("*" if t["p_holm"] < 0.05 else "")
                cells.append(cell)
            lines.append(f"| {m} | {LABELS[fam]} | " + " | ".join(cells) + " |")
    write_json(RESULTS / args.dataset / "noise_family.json",
               dict(metrics=out, tests={"|".join(k): v for k, v in res.items()}))
    (RESULTS / args.dataset / "noise_family.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
