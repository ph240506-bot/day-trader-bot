"""Pool maths: Uniswap V2 pairs, Uniswap V3 pools (within the current price range) and the best
two-pool arbitrage size.

Both pool types are reduced to "virtual reserves" (x, y) and a fee factor g = 1 - fee, because a V3
pool trades exactly like a V2 pool with reserves x = L/sqrtP, y = L*sqrtP until the price leaves the
current tick range. Bigger trades that would cross a range boundary are only approximate here; the
Foundry replay then measures them exactly.
"""
import math

Q96 = 2 ** 96


def v2_out(amount_in, r_in, r_out, fee_bps=30):
    """Exact integer output of a Uniswap-V2-style swap."""
    a = amount_in * (10_000 - fee_bps)
    return a * r_out // (r_in * 10_000 + a)


def v3_virtual(sqrt_price_x96, liquidity):
    """(reserve0, reserve1) of the virtual constant-product pool, raw token units."""
    if not sqrt_price_x96 or not liquidity:
        return 0.0, 0.0
    sp = sqrt_price_x96 / Q96
    return liquidity / sp, liquidity * sp


def two_pool(y1, x1, g1, x2, y2, g2):
    """Borrow Y, buy X from pool 1 (reserves y1 of Y, x1 of X), sell X to pool 2 (x2, y2).

    Returns (best Y input, profit in Y). Closed form: the two swaps chained are again a constant-product
    swap with reserves Ea = x2*y1/D and Eb = g2*x1*y2/D (D = x2 + g2*x1) and fee g1.
    """
    if min(y1, x1, x2, y2) <= 0:
        return 0.0, 0.0
    d = x2 + g2 * x1
    ea, eb = x2 * y1 / d, g2 * x1 * y2 / d
    if eb * g1 <= ea:
        return 0.0, 0.0
    dy = (math.sqrt(ea * eb * g1) - ea) / g1
    out = eb * g1 * dy / (ea + g1 * dy)
    return dy, out - dy


def chain_out(dy, y1, x1, g1, x2, y2, g2):
    """Y back from putting dy of Y through both pools (float, for checks)."""
    dx = x1 * g1 * dy / (y1 + g1 * dy)
    return y2 * g2 * dx / (x2 + g2 * dx)
