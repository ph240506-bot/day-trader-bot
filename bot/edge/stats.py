"""The statistics that decide what counts as an edge. Small on purpose: every line here is a rule.

  t (Newey-West, 5 lags): how many 'units of luck' the average day sits above zero, allowing for runs of
      good or bad days. Plain t-stats overstate certainty when days are correlated.
  Holm: when k ideas reach the holdout, the strongest must beat a k-times stricter bar, the next k-1, ...
"""
import math

import numpy as np

DEV_T = 2.0          # to reach the holdout, an idea needs t >= 2 (and a positive average) on 2016-2021
ALPHA = 0.05         # family-wise error rate on the holdout


def nw_t(x, lags: int = 5) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan")
    m = x.mean()
    e = x - m
    s = float(e @ e) / n
    for L in range(1, min(lags, n - 1) + 1):
        s += 2.0 * (1.0 - L / (lags + 1.0)) * float(e[L:] @ e[:-L]) / n
    if s <= 0:
        return float("nan") if m == 0 else math.copysign(99.0, m)
    return m / math.sqrt(s / n)


def p_one_sided(t: float) -> float:
    if not np.isfinite(t):
        return 1.0
    return 0.5 * math.erfc(t / math.sqrt(2.0))


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values (same order as given)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def max_drawdown(daily) -> float:
    eq = np.cumsum(np.asarray(daily, float))
    if not len(eq):
        return 0.0
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    return float((peak - eq).max())


def summary(daily, trades, lags: int = 5) -> dict:
    """daily: P&L for EVERY trading day of the period (0 on days without a trade). trades: per-trade P&L."""
    daily = np.asarray(daily, float)
    trades = np.asarray(trades, float)
    n = len(daily)
    out = {"days": n, "trades": int(len(trades)), "active_days": int((daily != 0).sum())}
    if n < 20:
        return {**out, "mean_bp": float("nan"), "t": float("nan"), "sharpe": float("nan"), "ann_pct": float("nan"),
                "trade_bp": float("nan"), "win": float("nan"), "dd_pct": float("nan"),
                "h1_bp": float("nan"), "h2_bp": float("nan")}
    sd = daily.std(ddof=1)
    half = n // 2
    return {**out,
            "mean_bp": daily.mean() * 1e4,
            "t": nw_t(daily, lags),
            "sharpe": daily.mean() / sd * math.sqrt(252) if sd > 0 else float("nan"),
            "ann_pct": daily.mean() * 252 * 100,
            "trade_bp": trades.mean() * 1e4 if len(trades) else float("nan"),
            "win": float((trades > 0).mean()) if len(trades) else float("nan"),
            "dd_pct": max_drawdown(daily) * 100,
            "h1_bp": daily[:half].mean() * 1e4,
            "h2_bp": daily[half:].mean() * 1e4}


def verdict(dev: dict, hold: dict, holm_p: float, hold_2x: dict) -> tuple[bool, str]:
    """An edge = positive and significant after Holm on the holdout, both holdout halves positive, and it
    doesn't vanish at double costs."""
    if hold.get("days", 0) < 20 or not (hold["t"] == hold["t"]):
        return False, "not enough holdout data"
    if hold["mean_bp"] <= 0:
        return False, "lost money on the holdout"
    if holm_p >= ALPHA:
        return False, f"holdout not strong enough (Holm p={holm_p:.2f})"
    if hold["h1_bp"] <= 0 or hold["h2_bp"] <= 0:
        return False, "only worked in one half of the holdout"
    if hold_2x["mean_bp"] <= 0:
        return False, "gone at double costs"
    return True, "EDGE"
