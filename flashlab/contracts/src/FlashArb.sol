// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// Research-only flash-loan arbitrage between two pools (Uniswap V2 / SushiSwap / Uniswap V3).
///
/// simulate() ALWAYS reverts with Outcome(profit, gasUsed), so nothing is ever kept: it's built to be
/// replayed on a copy of Ethereum (Foundry fork) to measure what a gap really paid. There is no owner,
/// no withdraw and no way to keep profit - it is deliberately not something to deploy with real money.
///
/// Route: borrow `loan`, swap it for `mid` on poolBuy, swap the `mid` back to `loan` on poolSell, repay.
/// kind 0 = Uniswap-V2-style pair (0.3% fee), kind 1 = Uniswap V3 pool, kind 2 = Aerodrome volatile pool.

interface IV2Pair {
    function getReserves() external view returns (uint112, uint112, uint32);
    function token0() external view returns (address);
    function swap(uint256 amount0Out, uint256 amount1Out, address to, bytes calldata data) external;
}

interface IAeroPool {
    function token0() external view returns (address);
    function getAmountOut(uint256 amountIn, address tokenIn) external view returns (uint256);
    function swap(uint256 amount0Out, uint256 amount1Out, address to, bytes calldata data) external;
}

interface IV3Pool {
    function token0() external view returns (address);
    function swap(address recipient, bool zeroForOne, int256 amountSpecified, uint160 sqrtPriceLimitX96,
                  bytes calldata data) external returns (int256 amount0, int256 amount1);
}

interface IMorpho {
    function flashLoan(address token, uint256 assets, bytes calldata data) external;
}

interface IAavePool {
    function flashLoanSimple(address receiver, address asset, uint256 amount, bytes calldata params,
                             uint16 referralCode) external;
}

contract FlashArb {
    struct Route {
        address loan;
        address mid;
        address poolBuy;
        uint8 kindBuy;
        address poolSell;
        uint8 kindSell;
    }

    /// profit is in the loan token's smallest unit (negative = could not repay; gasUsed is 0 then).
    error Outcome(int256 profit, uint256 gasUsed);
    error BadCallback();
    error TokenCallFailed();

    uint160 internal constant MIN_SQRT = 4295128739;
    uint160 internal constant MAX_SQRT = 1461446703485210103287273052203988822378723970342;

    address public immutable morpho;
    address public immutable aave;

    address private expectedPool;
    int256 private lastProfit;

    constructor(address morpho_, address aave_) {
        morpho = morpho_;
        aave = aave_;
    }

    function simulate(Route calldata r, uint256 amount, bool useAave) external {
        uint256 g0 = gasleft();
        bytes memory data = abi.encode(r);
        if (useAave) IAavePool(aave).flashLoanSimple(address(this), r.loan, amount, data, 0);
        else IMorpho(morpho).flashLoan(r.loan, amount, data);
        revert Outcome(lastProfit, g0 - gasleft());          // undo everything, report the result
    }

    // ---- lenders call back here
    function onMorphoFlashLoan(uint256 assets, bytes calldata data) external {
        if (msg.sender != morpho) revert BadCallback();
        Route memory r = abi.decode(data, (Route));
        _arb(r, assets, assets);                              // Morpho charges no fee
        _call(r.loan, abi.encodeWithSelector(0x095ea7b3, morpho, assets));      // it pulls the repayment
    }

    function executeOperation(address asset, uint256 amount, uint256 premium, address initiator,
                              bytes calldata params) external returns (bool) {
        if (msg.sender != aave || initiator != address(this)) revert BadCallback();
        Route memory r = abi.decode(params, (Route));
        _arb(r, amount, amount + premium);
        _call(asset, abi.encodeWithSelector(0x095ea7b3, aave, amount + premium));
        return true;
    }

    function uniswapV3SwapCallback(int256 amount0Delta, int256 amount1Delta, bytes calldata data) external {
        if (msg.sender != expectedPool) revert BadCallback();
        address tokenIn = abi.decode(data, (address));
        uint256 owe = uint256(amount0Delta > 0 ? amount0Delta : amount1Delta);
        _call(tokenIn, abi.encodeWithSelector(0xa9059cbb, msg.sender, owe));
    }

    // ---- internals
    function _arb(Route memory r, uint256 amount, uint256 owed) internal {
        uint256 got = _swap(r.poolBuy, r.kindBuy, r.loan, r.mid, amount);
        uint256 back = _swap(r.poolSell, r.kindSell, r.mid, r.loan, got);
        int256 p = int256(back) - int256(owed);
        if (p < 0) revert Outcome(p, 0);
        lastProfit = p;
    }

    function _swap(address pool, uint8 kind, address tIn, address tOut, uint256 amtIn)
        internal returns (uint256 out)
    {
        tOut;
        if (kind == 0) {
            (uint112 r0, uint112 r1,) = IV2Pair(pool).getReserves();
            bool zeroIn = IV2Pair(pool).token0() == tIn;
            (uint256 rIn, uint256 rOut) = zeroIn ? (uint256(r0), uint256(r1)) : (uint256(r1), uint256(r0));
            out = amtIn * 997 * rOut / (rIn * 1000 + amtIn * 997);
            _call(tIn, abi.encodeWithSelector(0xa9059cbb, pool, amtIn));
            IV2Pair(pool).swap(zeroIn ? 0 : out, zeroIn ? out : 0, address(this), "");
        } else if (kind == 2) {
            out = IAeroPool(pool).getAmountOut(amtIn, tIn);      // the pool applies its own fee
            bool zeroIn = IAeroPool(pool).token0() == tIn;
            _call(tIn, abi.encodeWithSelector(0xa9059cbb, pool, amtIn));
            IAeroPool(pool).swap(zeroIn ? 0 : out, zeroIn ? out : 0, address(this), "");
        } else {
            bool zeroForOne = IV3Pool(pool).token0() == tIn;
            expectedPool = pool;
            (int256 a0, int256 a1) = IV3Pool(pool).swap(
                address(this), zeroForOne, int256(amtIn), zeroForOne ? MIN_SQRT + 1 : MAX_SQRT - 1, abi.encode(tIn));
            expectedPool = address(0);
            out = uint256(-(zeroForOne ? a1 : a0));
        }
    }

    /// transfer/approve that also works with tokens that return nothing (USDT).
    function _call(address token, bytes memory payload) internal {
        (bool ok, bytes memory ret) = token.call(payload);
        if (!ok || (ret.length != 0 && !abi.decode(ret, (bool)))) revert TokenCallFailed();
    }
}
