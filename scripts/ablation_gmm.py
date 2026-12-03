import argparse
import copy

from configs import DATASETS, dataset_module
from src.datasets import SeriesData, make_datasets
from src.eval.evaluate import predict
from src.eval.metrics import KEYS, format_row, table_header
from src.eval.significance import p_text, run_tests, signed
from src.integration import GMMSpikeProbs, s1_shift
from src.models.spike_probs import SpikeProbTable
from src.pipeline import (RESULTS, day_table, load_forecaster, load_predictions, model_dir, probabilities_path,
                          save_predictions, score_split, write_json)
from src.seed import seed_everything

NAMES = {"diffusion": "Diffusion only", "s1": "S1 (detector)", "s1_gmm": "S1 (GMM)", "s2": "S2 (detector)",
         "s2_gmm": "S2 (GMM)", "s3": "S3 (detector)", "s3_gmm": "S3 (GMM)"}
METRICS = ("mae", "rmse", "spike_mae_1.5", "spike_rmse_1.5")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    unit, scale = ds.UNIT
    series = SeriesData(ds.DATA)
    data = make_datasets(ds.DATA, series)
    detector = SpikeProbTable(probabilities_path(args.dataset), series)
    kappa, beta = ds.S1
    preds, shifts = {k: [] for k in NAMES}, {k: [] for k in NAMES}
    for seed in ds.SEEDS:
        gmm = GMMSpikeProbs(detector.probs, data["val"].indices, seed=seed)
        pred = load_predictions(model_dir(args.dataset, "diffusion", seed) / "predictions_test.npz")
        for name, shift in (("diffusion", None), ("s1", s1_shift(detector.probs[pred["window"]], kappa, beta)),
                            ("s1_gmm", s1_shift(gmm.table(pred["window"]), kappa, beta))):
            preds[name].append(pred)
            shifts[name].append(shift)
        for v in ("s2", "s3"):
            cfg = copy.deepcopy(ds.forecaster(v))
            cfg.diffusion.x0_spike_scale = ds.EQ32[v]
            model, noise = load_forecaster(cfg, model_dir(args.dataset, v, seed), series)
            for name, probs in ((v, detector), (f"{v}_gmm", gmm)):
                out = RESULTS / args.dataset / "gmm" / name / f"seed_{seed}" / "predictions_test.npz"
                if out.exists():
                    p = load_predictions(out)
                else:
                    seed_everything(seed)
                    p = predict(cfg, data["test"], model, noise, probs, seed=seed)
                    save_predictions(out, p)
                preds[name].append(p)
                shifts[name].append(None)
        print(f"{args.dataset} seed {seed} done", flush=True)
    rows = {k: [score_split(ds, p, s) for p, s in zip(preds[k], shifts[k])] for k in NAMES}
    tables = {k: [day_table(ds, p, s) for p, s in zip(preds[k], shifts[k])] for k in NAMES}
    tests = {f"{v}|{m}": (f"{v}_gmm", v, m) for v in ("s1", "s2", "s3") for m in METRICS}
    res = run_tests(tests, tables, ds.BLOCK_DAYS)
    scaled = {k: [{m: x[m] * (1 if m in ("r2", "smape") else scale) for m in KEYS} for x in v] for k, v in rows.items()}
    seeds = ", ".join(map(str, ds.SEEDS))
    lines = [f"# {args.dataset}: detector vs GMM spike probabilities, test, seeds {seeds} ({unit})", ""]
    lines += table_header() + [format_row(NAMES[k], v) for k, v in scaled.items()]
    lines += ["", f"GMM minus detector, paired block bootstrap ({ds.BLOCK_DAYS}-day blocks), "
              f"Holm over {len(tests)} tests, * p < 0.05.", "", "| strategy | metric | Δ | 95% CI | p |",
              "|---|---|---|---|---|"]
    for key, t in res.items():
        v, m = key.split("|")
        lines.append(f"| {v.upper()} | {m} | {signed(t['diff'] * scale)} | [{signed(t['low'] * scale)}, "
                     f"{signed(t['high'] * scale)}] | {p_text(t['p_holm'])}{'*' if t['p_holm'] < 0.05 else ''} |")
    write_json(RESULTS / args.dataset / "gmm.json", dict(metrics=scaled, tests=res))
    (RESULTS / args.dataset / "gmm.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
