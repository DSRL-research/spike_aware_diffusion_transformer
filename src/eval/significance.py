import numpy as np

from src.eval.metrics import SPIKE_KS, forecast, overlap_average

N_RESAMPLES = 10_000
SUBSETS = ("all",) + SPIKE_KS + ("non_spike",)
COLUMN = {"mae": ("all", 1), "rmse": ("all", 2), "non_spike_mae": ("non_spike", 1)}
COLUMN.update({f"spike_mae_{k}": (k, 1) for k in SPIKE_KS})
COLUMN.update({f"spike_rmse_{k}": (k, 2) for k in SPIKE_KS})


def holm(pvalues: dict) -> dict:
    order = sorted(pvalues, key=pvalues.get)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvalues[k]))
        out[k] = running
    return out


def daily_sums(pred: dict, spikes: dict, index, shift=None, clip: bool = False) -> tuple:
    he = np.asarray(pred["hist_end"])
    f = forecast(pred, shift, clip)
    n_total = int(he.max()) + f.shape[1]
    count = np.zeros(n_total)
    for e in he:
        count[e:e + f.shape[1]] += 1
    covered = np.flatnonzero(count > 0)
    err = overlap_average(he, f, n_total) - overlap_average(he, pred["y_true"], n_total)
    masks = {k: overlap_average(he, spikes[k].astype(np.float64), n_total) >= 0.5 for k in SPIKE_KS}
    masks["all"] = np.ones(len(err), bool)
    masks["non_spike"] = ~masks[SPIKE_KS[0]]
    days, inv = np.unique(index[covered].normalize().asi8, return_inverse=True)
    cols = []
    for name in SUBSETS:
        m = masks[name].astype(np.float64)
        cols += [np.bincount(inv, m, len(days)), np.bincount(inv, np.abs(err) * m, len(days)),
                 np.bincount(inv, err ** 2 * m, len(days))]
    return days, np.stack(cols, axis=1)


def metric(sums: np.ndarray, name: str) -> np.ndarray:
    subset, j = COLUMN[name]
    base = 3 * SUBSETS.index(subset)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = sums[..., base + j] / sums[..., base]
    return np.sqrt(v) if j == 2 else v


def block_weights(n: int, block: int, rng) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(N_RESAMPLES, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(N_RESAMPLES, -1)[:, :n]
    w = np.zeros((N_RESAMPLES, n))
    np.add.at(w, (np.repeat(np.arange(N_RESAMPLES), n), idx.ravel()), 1)
    return w


def paired_bootstrap(a: list, b: list, name: str, block: int) -> dict:
    days = sorted(set.intersection(*[set(d) for d, _ in a + b]))
    mats = lambda tables: [s[np.searchsorted(d, days)] for d, s in tables]
    ma, mb = mats(a), mats(b)
    stat = lambda ms, w: np.nanmean([metric(w @ m, name) for m in ms], axis=0)
    one = np.ones((1, len(days)))
    observed = float(stat(ma, one)[0] - stat(mb, one)[0])
    w = block_weights(len(days), block, np.random.default_rng(block))
    resampled = stat(ma, w) - stat(mb, w)
    resampled = resampled[np.isfinite(resampled)]
    p = float((np.sum(np.abs(resampled - observed) >= abs(observed)) + 1) / (len(resampled) + 1))
    low, high = np.percentile(resampled, [2.5, 97.5])
    return dict(n_days=len(days), diff=observed, low=float(low), high=float(high), p=p)


def run_tests(tests: dict, tables: dict, block: int) -> dict:
    out = {key: paired_bootstrap(tables[a], tables[b], name, block) for key, (a, b, name) in tests.items()}
    for key, p in holm({k: v["p"] for k, v in out.items()}).items():
        out[key]["p_holm"] = p
    return out


def signed(x: float, digits: int = 2) -> str:
    s = f"{x:+.{digits}f}"
    return f"{0:.{digits}f}" if float(s) == 0 else s


def p_text(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"
