# Spike-aware diffusion transformer for energy forecasting

Code for the paper [*Spike-aware diffusion transformer model for energy forecasting*](https://doi.org/10.2139/ssrn.7429396) (A. Mateescu, T. Cioara, G. Papias,
V. Michalakopoulos, E. Sarmas, I. Anghel).

## Setup

Python 3.12 and a CUDA GPU (the experiments ran on an NVIDIA GeForce RTX 4060 Ti, 8 GB).

```bash
pip install -r requirements.txt        # or: conda env create -f environment.yml
bash scripts/fetch_third_party.sh      # official code of the baselines, only needed to run them
```

`fetch_third_party.sh` downloads the authors' code, unchanged, into `third_party/`: [CSDI](https://arxiv.org/abs/2107.03502)
([ermongroup/CSDI](https://github.com/ermongroup/CSDI), commit `7f24a43`), [TimeGrad](https://proceedings.mlr.press/v139/rasul21a.html)
([zalandoresearch/pytorch-ts](https://github.com/zalandoresearch/pytorch-ts), release v0.6.0, with two modules of gluonts
0.9.0), [DLinear](https://arxiv.org/abs/2205.13504) ([cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear), commit `0c11366`),
[PatchTST](https://arxiv.org/abs/2211.14730) ([yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST), commit `204c21e`),
[iTransformer](https://arxiv.org/abs/2310.06625) ([thuml/iTransformer](https://github.com/thuml/iTransformer), commit `c2426e6`) and
[TFT](https://doi.org/10.1016/j.ijforecast.2021.03.012) (the PyTorch implementation [PlaytikaOSS/tft-torch](https://github.com/PlaytikaOSS/tft-torch), commit
`f226b30`). The adapters in `src/baselines/` feed them the same windows, features and scaling as our models. The final
hyperparameters of every baseline are listed in `baseline_hyperparameters.md`.

## Data

Put the raw files in `data/raw/` and build the processed tables:
**Heat demand.** `data/processed/heat.parquet` is included. It is derived from the district heat demand data of
[De Mulder (2023)](https://doi.org/10.5281/zenodo.7845368), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes: outages removed
from the target and filled causally in the history; calendar and target-history features added (`data/prepare_heat.py`).

The weather variables used by the heat spike detector (temperature, humidity, wind speed, cloud cover, rainfall, solar
irradiation) come from a third-party source that cannot be redistributed, so they are not included. The heat
forecasters and baselines do not use weather and run on the included table. Retraining the heat detector
(`train_detector heat`, `sensitivity_k`) requires adding hourly weather for the same period, as the columns
`Temperature`, `Humidity`, `Wind Speed`, `Cloud Cover`, `Rainfall` and `Solar Irradiation` of
`data/raw/heatDemand.csv` (with `Time` and `Power`), then running `python -m data.prepare_heat`. With weather from
another source, the detector results will differ from the paper.

**Wind power.** Put `Vestas_V52_preprocessed_history_data.csv` (10-minute `Timestamp`, `WindSpeed`,
`StdDevWindSpeed`, `WindDirection`, `ActivePower` (MW), `TheoreticalPower` (MW), `Pitch`, `GenRPM`, `EnvirTemp`) in
`data/raw/` and run `python -m data.prepare_wind`. Source: Vestas V52 turbine SCADA data
([Byrne and MacArtain, 2022](https://doi.org/10.17632/tm988rs48k.2)) with the theoretical power of
[Michalakopoulos et al.](https://doi.org/10.1016/j.renene.2025.124008)

**Wind power without the theoretical power.** The dataset `wind_nofuture` uses the same table as `wind`, without the
theoretical power at the target hours (`configs/wind_nofuture.py`). DLinear, PatchTST and iTransformer use no inputs of
the target hours, so their `wind` runs serve both wind datasets.

| dataset | raw file | source |
|---|---|---|
| heat demand | `heatDemand.csv`: hourly `Time` (UTC), `Power`, `Temperature`, `Humidity`, `Wind Speed`, `Cloud Cover`, `Rainfall`, `Solar Irradiation` | [De Mulder (2023)](https://doi.org/10.5281/zenodo.7845368), district heat demand of a city district in Belgium |
| wind power | `Vestas_V52_preprocessed_history_data.csv`: 10-minute `Timestamp`, `WindSpeed`, `StdDevWindSpeed`, `WindDirection`, `ActivePower` (MW), `TheoreticalPower` (MW), `Pitch`, `GenRPM`, `EnvirTemp` | Vestas V52 turbine SCADA data ([Byrne and MacArtain, 2022](https://doi.org/10.17632/tm988rs48k.2)) with the theoretical power of [Michalakopoulos et al.](https://doi.org/10.1016/j.renene.2025.124008) |

```bash
python -m data.prepare_heat
python -m data.prepare_wind
```

`checkpoints/heat/` holds the trained heat-demand models of the paper: the spike detector (`detector.pt`, seed 0), its
probabilities for every window (`probabilities.npz`) and, for seeds 42-46, the diffusion transformer with its noise
sampler (`model.pt`, `noise.pt`) for diffusion only, S2 and S3. S1 uses the diffusion-only model and the detector
probabilities, so it has no checkpoint of its own. To reproduce the heat results of the paper without training:

```bash
python -m scripts.evaluate_pretrained
```

This writes the validation and test predictions of diffusion only, S1, S2 and S3 to `results/heat/`, in the same
layout as steps 1 and 2, and prints the test table. `python -m scripts.ablation_gmm heat` then runs without training. With
the weather columns added (see Data), `--detector` recomputes the probabilities and the detector metrics from
`detector.pt`.
## Reproducing the results

All commands run from the repository root and write to `results/<dataset>/`. Run them in this order for each dataset

| step | command | results |
|---|---|---|
| 1 | `python -m scripts.train_detector <dataset>` | spike detector, its probabilities for every window, classification metrics (AUROC, AUPRC, precision, recall and F1 at the validation-optimal threshold, Brier skill, ECE); `--seeds 0 1 2 3 4` also trains the other detector seeds of the paper |
| 2 | `python -m scripts.train_forecasters <dataset>` | transformer baseline, diffusion only, S1, S2, S3: test predictions and the overall and spike-point metrics at k = 1.5, 2.0 and 2.5 |
| 3 | `python -m scripts.run_dlinear <dataset>`, `python -m scripts.run_tft <dataset>`, `python -m scripts.run_patchtst <dataset>`, `python -m scripts.run_itransformer <dataset>`, `python -m scripts.run_timegrad <dataset>`, `python -m scripts.run_csdi <dataset>` | state-of-the-art baselines (DLinear, PatchTST and iTransformer on `heat` and `wind`) |
| 4 | `python -m scripts.significance <dataset>` | paired block bootstrap of the best of our models against every baseline (Holm-corrected per table) and of S1-S3 against diffusion only (Holm-corrected over the three strategies per metric), with differences and 95% bootstrap intervals |

Ablations (after steps 1 and 2):

| command | results |
|---|---|
| `python -m scripts.ablation_baseline_s1` | S1 applied to the transformer baseline and to diffusion only |
| `python -m scripts.fit_noise_families <dataset>`, then `python -m scripts.ablation_noise_family <dataset>` | Gaussian and Student-t noise instead of Johnson-SU, with block-bootstrap tests against Johnson-SU |
| `python -m scripts.ablation_gmm <dataset>` | detector probabilities replaced by draws of a Gaussian mixture fitted to them (no timing information), with block-bootstrap tests against the detector |
| `python -m scripts.ablation_direct <dataset>` | direct multi-horizon regression with the transformer of diffusion only (no noisy input, no noise loss, one forward pass), with block-bootstrap tests against diffusion only and against the best strategy |
| `python -m scripts.ablation_s1_steps <dataset>` | share of forecast steps adjusted by S1 and MAE on the non-spike hours, with block-bootstrap tests of S1-S3 against diffusion only |
| `python -m scripts.detector_baselines <dataset>` (after `train_detector <dataset> --seeds 0 1 2 3 4`) | spike detector against a plain GRU, logistic regression, gradient boosting and, on `wind`, a threshold on the theoretical power |
| `python -m scripts.sensitivity_k` | spike threshold k of the detector labels (1.0, 1.5, 2.0, 2.5) |

## Settings

| | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| history / horizon | 168 h / 24 h | 72 h / 24 h | 72 h / 24 h |
| split (chronological, 24-window gaps) | 70 / 20 / 10 % | 60 / 20 / 20 % | 60 / 20 / 20 % |
| spike | target > history mean + 1.5 history std | same | same |
| spike metrics | k = 1.5, 2.0, 2.5 | k = 1.5, 2.0, 2.5 | k = 1.5, 2.0, 2.5 |
| S1 (kappa, beta) | (0.1, 0.75) | (0.9, 0.1) | (0.7, 4.0) |
| Eq. 32 scale for S2 / S3 | 0.2 / 0.2 | 0 / 0 | 0.3 / 0.3 |
| seeds | forecasters, baselines and noise-family study 42-46, detector 0 (other detector seeds 1-4); k study 42-44 | forecasters, baselines and noise-family study 42-46, detector 0 (other detector seeds 1-4) | forecasters, baselines and noise-family study 42-46, detector 0 (other detector seeds 1-4) |
| bootstrap block length | 3 days | 8 days | 8 days |

All hyperparameters are in `configs/heat.py`, `configs/wind.py`, `configs/wind_nofuture.py` and `configs/base.py`. Metrics are computed on the test
split after averaging the overlapping forecasts of each hour; wind forecasts are clipped at zero. Training uses
deterministic GPU algorithms and fixed seeds, so reruns on the same hardware and software give the same numbers, except
TimeGrad, whose dilated convolutions run with non-deterministic cuDNN kernels (the deterministic ones are about 200 times
slower).

## Layout

```
configs/      dataset settings and model hyperparameters
data/         preparation of the processed tables
src/          datasets, models, training, sampling, metrics, integration strategies, baseline adapters
scripts/      experiments
```
## License

The code is released under the MIT License (`LICENSE`). The heat-demand data in `data/processed/` is derived from
[De Mulder (2023)](https://doi.org/10.5281/zenodo.7845368) and remains under CC BY 4.0.