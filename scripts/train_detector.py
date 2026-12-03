import argparse

from configs import DATASETS, dataset_module
from src.pipeline import detector_dir, run_detector

COLUMNS = ("spike_rate", "auprc", "auroc", "f1", "precision", "recall", "brier_skill", "ece", "threshold")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    ds = dataset_module(args.dataset)
    for seed in args.seeds or (ds.DETECTOR_SEED,):
        out = detector_dir(args.dataset)
        if seed != ds.DETECTOR_SEED:
            out = out / f"seed_{seed}"
        metrics = run_detector(ds.detector(), seed, out, ds.PROBABILITY_WINDOWS)
        print(f"seed {seed}")
        print("| split | " + " | ".join(COLUMNS) + " |")
        for split, m in metrics.items():
            print(f"| {split} | " + " | ".join(f"{m[c]:.3f}" for c in COLUMNS) + " |")


if __name__ == "__main__":
    main()
