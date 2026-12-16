"""T: Google's TimesFM forecasting model, tested like everything else.

Each day (and each hour for Bitcoin) TimesFM sees the last 512 closing prices (log scale) and forecasts
the next one. We hold the direction it forecasts until the next close.
  T1  daily, always in: SPY QQQ IWM DIA BTC ETH
  T2  daily, only when its 10%-90% forecast band is entirely on one side (confident)
  T3  Bitcoin hourly, always in (2020 onward)
Costs charged when the position changes. First run installs TimesFM + PyTorch (~1 GB) into the cache and
downloads the model weights, then forecasts for a few hours on the Pi's CPU. Forecasts are cached.
"""
import importlib
import os
import subprocess
import sys

import numpy as np

CONTEXT = 512


def load_model(cache: str, log=print):
    """Returns (forecast_fn, name) or (None, reason). forecast_fn(list of 1-D arrays) -> (point, q10, q90)."""
    target = os.path.join(cache, "pydeps")
    os.makedirs(target, exist_ok=True)
    if target not in sys.path:
        sys.path.insert(0, target)
    os.environ.setdefault("HF_HOME", os.path.join(cache, "hf"))
    try:
        import timesfm                                           # noqa: F401
    except ImportError:
        log("  installing TimesFM + PyTorch (CPU) once, about 1 GB, 10-20 min on a Pi...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", target, "timesfm[torch]"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return None, "couldn't install TimesFM: " + (r.stderr or r.stdout)[-200:].strip()
        importlib.invalidate_caches()
    try:
        import timesfm
    except Exception as e:
        return None, f"TimesFM installed but won't import: {str(e)[:150]}"
    errors = []
    try:                                                        # TimesFM 2.5 interface
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
        m.compile(timesfm.ForecastConfig(max_context=CONTEXT, max_horizon=16, normalize_inputs=True,
                                         use_continuous_quantile_head=True))

        def fc25(batch):
            point, q = m.forecast(horizon=1, inputs=batch)
            return _unpack(point, q)
        return fc25, "TimesFM 2.5 (200M)"
    except Exception as e:
        errors.append(f"2.5: {str(e)[:80]}")
    try:                                                        # TimesFM 1.x / 2.0 interface
        tfm = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend="cpu", per_core_batch_size=32, horizon_len=1,
                                                             context_len=CONTEXT),
                              checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-2.0-500m-pytorch"))

        def fc20(batch):
            point, q = tfm.forecast(batch, freq=[0] * len(batch))
            return _unpack(point, q)
        return fc20, "TimesFM 2.0 (500M)"
    except Exception as e:
        errors.append(f"2.0: {str(e)[:80]}")
    return None, "TimesFM wouldn't load (" + "; ".join(errors) + ")"


def _unpack(point, q):
    point = np.asarray(point, float).reshape(len(point), -1)[:, 0]
    q = np.asarray(q, float)
    if q.ndim == 3 and q.shape[-1] >= 10:
        return point, q[:, 0, 1], q[:, 0, -1]                     # deciles: [mean, q10 ... q90]
    return point, point, point


def forecasts(logp: np.ndarray, fc, cache_path: str, start: int, batch=64, log=print):
    """One-step forecasts of logp[t] from logp[t-512:t], for t >= max(start, 512). Cached incrementally."""
    n = len(logp)
    have = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}
    out = {k: (have[k] if k in have and len(have[k]) == n else np.full(n, np.nan)) for k in ("p", "lo", "hi")}
    todo = [t for t in range(max(start, CONTEXT), n) if not np.isfinite(out["p"][t])]
    for k in range(0, len(todo), batch):
        ts = todo[k:k + batch]
        ctx = [logp[t - CONTEXT:t] for t in ts]
        p, lo, hi = fc(ctx)
        out["p"][ts], out["lo"][ts], out["hi"][ts] = p, lo, hi
        if (k // batch) % 20 == 0:
            np.savez_compressed(cache_path, **out)
            log(f"  TimesFM: {min(k + batch, len(todo))}/{len(todo)} forecasts")
    np.savez_compressed(cache_path, **out)
    return out


def positions(logp, f, confident=False):
    """Position for the step ending at t (decided at t-1's close)."""
    last = np.r_[np.nan, logp[:-1]]
    pos = np.sign(f["p"] - last)
    if confident:
        pos = np.where(f["lo"] > last, 1.0, np.where(f["hi"] < last, -1.0, 0.0))
    return np.nan_to_num(pos)


def pnl(logp, pos, cost):
    """Daily (or hourly) P&L: position x return, minus costs whenever the position changes."""
    r = np.r_[0.0, np.exp(np.diff(logp)) - 1]
    change = np.abs(np.diff(np.r_[0.0, pos]))
    return pos * r - cost * change
