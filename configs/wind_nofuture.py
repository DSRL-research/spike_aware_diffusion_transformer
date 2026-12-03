from dataclasses import replace

from configs import wind
from configs.base import ExperimentConfig, NoiseConfig

SEEDS = wind.SEEDS
DETECTOR_SEED = wind.DETECTOR_SEED
DETECTOR_SEEDS = wind.DETECTOR_SEEDS
S1 = (0.7, 4.0)
EQ32 = {"s2": 0.3, "s3": 0.3}
CLIP_AT_ZERO = True
UNIT = wind.UNIT
PROBABILITY_WINDOWS = "all"
BLOCK_DAYS = wind.BLOCK_DAYS

DATA = replace(wind.DATA, future_known=())
VANILLA_DATA = replace(wind.VANILLA_DATA, future_known=())
VANILLA_TRAINING = wind.VANILLA_TRAINING


def detector() -> ExperimentConfig:
    return replace(wind.detector(), name="wind_nofuture/detector", data=DATA)


def forecaster(variant: str = "diffusion", noise: NoiseConfig = None) -> ExperimentConfig:
    return replace(wind.forecaster(variant, noise), name=f"wind_nofuture/{variant}", data=DATA)
