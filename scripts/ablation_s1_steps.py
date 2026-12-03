import argparse

import numpy as np

from configs import DATASETS, dataset_module
from src.datasets import SeriesData
from src.eval.significance import metric, p_text, run_tests, signed
from src.models.spike_probs import SpikeProbTable
from src.pipeline import RESULTS, day_table, load_predictions, model_dir, probabilities_path, write_json

MODELS = ("diffusion", "s1", "s2", "s3")
NAMES = {"diffusion": "Diffusion only", "s1": "S1", "s2": "S2", "s3": "S3"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    unit, scale = ds.UNIT
    kappa, _ = ds.S1
    probs = SpikeProbTable(probabilities_path(args.dataset), SeriesData(ds.DATA)).probs
    preds = {m: [load_predictions(model_dir(args.dataset, m, s) / "predictions_test.npz") for s in ds.SEEDS]
             for m in MODELS}
    first = preds["diffusion"][0]
    adjusted, spike = probs[first["window"]] >= kappa, first["spike"].astype(bool)
    steps = dict(steps_adjusted=float(adjusted.mean()), adjusted_that_are_spikes=float(spike[adjusted].mean()),
                 spike_steps_adjusted=float(adjusted[spike].mean()),
                 non_spike_steps_adjusted=float(adjusted[~spike].mean()))
    tables = {m: [day_table(ds, p) for p in ps] for m, ps in preds.items()}
    non_spike = {m: [float(metric(t[1].sum(axis=0), "non_spike_mae")) * scale for t in ts] for m, ts in tables.items()}
    res = run_tests({m: (m, "diffusion", "non_spike_mae") for m in MODELS[1:]}, tables, ds.BLOCK_DAYS)
    lines = [f"# {args.dataset}: forecast steps adjusted by S1 (kappa {kappa}) and MAE on non-spike hours, test", "",
             "| steps adjusted | adjusted steps that are spikes | spike steps adjusted | non-spike steps adjusted |",
             "|---|---|---|---|", "| " + " | ".join(f"{100 * v:.1f}%" for v in steps.values()) + " |", "",
             f"| model | non-spike MAE ({unit}) | Δ to diffusion only | 95% CI | p |", "|---|---|---|---|---|"]
    for m in MODELS:
        cells = [f"{np.mean(non_spike[m]):.2f} ± {np.std(non_spike[m], ddof=1):.2f}"]
        if m in res:
            t = res[m]
            cells += [f"{signed(t['diff'] * scale)}", f"[{signed(t['low'] * scale)}, {signed(t['high'] * scale)}]",
                      f"{p_text(t['p_holm'])}{'*' if t['p_holm'] < 0.05 else ''}"]
        else:
            cells += ["", "", ""]
        lines.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    lines += ["", f"Paired block bootstrap ({ds.BLOCK_DAYS}-day blocks), Holm over S1, S2, S3, * p < 0.05."]
    write_json(RESULTS / args.dataset / "s1_steps.json", dict(steps=steps, non_spike_mae=non_spike, tests=res))
    (RESULTS / args.dataset / "s1_steps.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
