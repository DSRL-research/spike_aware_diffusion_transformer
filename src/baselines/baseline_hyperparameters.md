## Transformer

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| layers | 6 | 4 | 4 |
| attention heads | 8 | 8 | 8 |
| model dimension | 256 | 128 | 128 |
| dropout | 0.1 | 0.1 | 0.1 |
| optimizer | AdamW | AdamW | AdamW |
| learning rate | 3e-5 | 5e-4 | 5e-4 |
| weight decay | 0.01 | 1e-5 | 1e-5 |
| batch size | 16 | 32 | 32 |
| maximum epochs | 100 | 50 | 50 |
| early-stopping patience | 3 | 5 | 5 |
| gradient clipping | 1.0 | 1.0 | 1.0 |
| EMA decay | 0.995 | - | - |

## DLinear

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| moving-average kernel | 25 | 25 | 25 |
| optimizer | Adam | Adam | Adam |
| learning rate | 0.05 | 0.001 | 0.001 |
| learning-rate schedule | halved every epoch | halved every epoch | halved every epoch |
| batch size | 16 | 16 | 16 |
| maximum epochs | 10 | 10 | 10 |
| early-stopping patience | 3 | 3 | 3 |



## PatchTST

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| encoder layers | 3 | 3 | 3 |
| attention heads | 4 | 16 | 16 |
| model dimension | 16 | 128 | 128 |
| feed-forward dimension | 128 | 256 | 256 |
| dropout | 0.3 | 0.2 | 0.2 |
| head dropout | 0.3 | 0.2 | 0.2 |
| patch length | 24 | 16 | 16 |
| stride | 2 | 8 | 8 |
| RevIN | yes | yes | yes |
| optimizer | Adam | Adam | Adam |
| learning rate | 2.5e-3 | 1e-4 | 1e-4 |
| learning-rate schedule | constant | one-cycle, 40% warm-up | one-cycle, 40% warm-up |
| batch size | 16 | 128 | 128 |
| maximum epochs | 100 | 100 | 100 |
| early-stopping patience | 100 | 20 | 20 |

## iTransformer

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| encoder layers | 2 | 2 | 2 |
| attention heads | 8 | 8 | 8 |
| model dimension | 512 | 128 | 128 |
| feed-forward dimension | 2048 | 128 | 128 |
| dropout | 0.1 | 0.1 | 0.1 |
| optimizer | Adam | Adam | Adam |
| learning rate | 1e-4 | 1e-4 | 1e-4 |
| learning-rate schedule | halved every epoch | halved every epoch | halved every epoch |
| batch size | 128 | 32 | 32 |
| maximum epochs | 3 | 10 | 10 |
| early-stopping patience | 3 | 3 | 3 |

## TimeGrad

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| GRU layers | 2 | 2 | 2 |
| GRU cells | 128 | 40 | 40 |
| dropout | 0.1 | 0.1 | 0.1 |
| conditioning length | 100 | 100 | 100 |
| denoiser residual layers | 8 | 8 | 8 |
| denoiser residual channels | 8 | 32 | 8 |
| dilation cycle | 2 | 2 | 2 |
| diffusion steps | 100 | 100 | 100 |
| noise schedule | linear, beta up to 0.1 | linear, beta up to 0.1 | linear, beta up to 0.1 |
| lags | 1, 24, 168 | 1, 24, 168 | 1, 24, 168 |
| optimizer | Adam | Adam | Adam |
| learning rate | 1e-3 | 1e-3 | 1e-3 |
| weight decay | 1e-6 | 1e-6 | 1e-6 |
| one-cycle peak learning rate | 1e-3 | 1e-2 | 1e-3 |
| batch size | 64 | 64 | 64 |
| maximum epochs | 100 | 100 | 100 |
| batches per epoch | 100 | 100 | 100 |
| early-stopping patience | 10 | 10 | 10 |
| samples per forecast | 100 | 100 | 100 |

## CSDI

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| residual layers | 4 | 4 | 4 |
| channels | 64 | 64 | 64 |
| attention heads | 8 | 8 | 8 |
| diffusion embedding | 128 | 128 | 128 |
| time embedding | 128 | 128 | 128 |
| feature embedding | 16 | 16 | 16 |
| diffusion steps | 50 | 50 | 50 |
| noise schedule | quadratic, beta 1e-4 to 0.5 | quadratic, beta 1e-4 to 0.5 | quadratic, beta 1e-4 to 0.5 |
| optimizer | Adam | Adam | Adam |
| learning rate | 1e-3 | 1e-3 | 1e-3 |
| weight decay | 1e-6 | 1e-6 | 1e-6 |
| learning-rate decay | x0.1 at 75% and 90% of training | x0.1 at 75% and 90% of training | x0.1 at 75% and 90% of training |
| batch size | 8 | 8 | 8 |
| epochs | 100 | 100 | 100 |
| batches per epoch | all | 700 | 700 |
| samples per forecast | 5 | 5 | 5 |

## Plain GRU

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| GRU layers | 1 | 1 | 1 |
| hidden size | 64 | 256 | 256 |
| head hidden size | 64 | 64 | 64 |
| head dropout | 0.1 | 0.1 | 0.1 |
| optimizer | AdamW | AdamW | AdamW |
| learning rate | 5e-4 | 5e-4 | 5e-4 |
| weight decay | 0.01 | 0.01 | 0.01 |
| batch size | 64 | 64 | 64 |
| maximum epochs | 40 | 40 | 40 |
| early-stopping patience | 6 | 6 | 6 |
| gradient clipping | 1.0 | 1.0 | 1.0 |
| EMA decay | 0.995 | 0.995 | 0.995 |

## Logistic regression

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| inverse regularization strength C | 1.0 | 1.0 | 1.0 |
| maximum iterations | 2000 | 2000 | 2000 |
| feature standardization | yes | yes | yes |

## Gradient boosting

| hyperparameter | heat demand | wind power | wind power without theoretical power |
|---|---|---|---|
| boosting iterations | 300 | 300 | 300 |
| learning rate | 0.05 | 0.05 | 0.05 |
| maximum leaf nodes | 31 | 31 | 31 |
| L2 regularization | 1.0 | 1.0 | 1.0 |
