// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "forge-std/Test.sol";
import "../src/FlashArb.sol";

// ------------------------------------------------------------------ minimal mocks (no network needed)
contract MockToken {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;
    bool public returnsNothing;                                   // behave like USDT

    constructor(bool usdtStyle) { returnsNothing = usdtStyle; }
    function mint(address to, uint256 v) external { balanceOf[to] += v; }

    function transfer(address to, uint256 v) external returns (bool) {
        _move(msg.sender, to, v);
        _ret();
        return true;
    }
    function transferFrom(address f, address to, uint256 v) external returns (bool) {
        require(allowance[f][msg.sender] >= v, "allowance");
        allowance[f][msg.sender] -= v;
        _move(f, to, v);
        _ret();
        return true;
    }
    function approve(address s, uint256 v) external returns (bool) {
        if (returnsNothing) require(v == 0 || allowance[msg.sender][s] == 0, "usdt approve");
        allowance[msg.sender][s] = v;
        _ret();
        return true;
    }
    // non-returning versions for the mocks (the real lenders/pools use safeTransfer for the same reason)
    function send(address to, uint256 v) external { _move(msg.sender, to, v); }
    function pull(address f, address to, uint256 v) external {
        require(allowance[f][msg.sender] >= v, "allowance");
        allowance[f][msg.sender] -= v;
        _move(f, to, v);
    }
    function _move(address f, address to, uint256 v) internal {
        require(balanceOf[f] >= v, "balance");
        balanceOf[f] -= v;
        balanceOf[to] += v;
    }
    function _ret() internal view {
        if (returnsNothing) assembly { return(0, 0) }
    }
}

contract MockV2 {
    address public token0;
    address public token1;
    uint112 r0;
    uint112 r1;

    constructor(address a, address b, uint112 ra, uint112 rb) {
        (token0, token1, r0, r1) = a < b ? (a, b, ra, rb) : (b, a, rb, ra);
        MockToken(a).mint(address(this), ra);
        MockToken(b).mint(address(this), rb);
    }
    function getReserves() external view returns (uint112, uint112, uint32) { return (r0, r1, 0); }
    function swap(uint256 o0, uint256 o1, address to, bytes calldata) external {
        if (o0 > 0) MockToken(token0).send(to, o0);
        if (o1 > 0) MockToken(token1).send(to, o1);
        uint256 b0 = MockToken(token0).balanceOf(address(this));
        uint256 b1 = MockToken(token1).balanceOf(address(this));
        uint256 in0 = b0 > r0 - o0 ? b0 - (r0 - o0) : 0;
        uint256 in1 = b1 > r1 - o1 ? b1 - (r1 - o1) : 0;
        uint256 a0 = b0 * 1000 - in0 * 3;
        uint256 a1 = b1 * 1000 - in1 * 3;
        require(a0 * a1 >= uint256(r0) * r1 * 1e6, "K");           // same check as the real pair
        (r0, r1) = (uint112(b0), uint112(b1));
    }
}

/// Aerodrome stand-in: a V2 pair that quotes its own fee through getAmountOut.
contract MockAero is MockV2 {
    uint256 public feeBps;
    constructor(address a, address b, uint112 ra, uint112 rb, uint256 f) MockV2(a, b, ra, rb) { feeBps = f; }
    function getAmountOut(uint256 amtIn, address tIn) external view returns (uint256) {
        (uint112 x0, uint112 x1,) = this.getReserves();
        (uint256 rIn, uint256 rOut) = tIn == token0 ? (uint256(x0), uint256(x1)) : (uint256(x1), uint256(x0));
        uint256 a = amtIn * (10000 - feeBps);
        return a * rOut / (rIn * 10000 + a);
    }
}

/// V3 stand-in at a fixed price: out = in * num / den (minus 0.05%), paid only after the callback pays.
contract MockV3 {
    address public token0;
    address public token1;
    uint256 num;
    uint256 den;

    constructor(address a, address b, uint256 n, uint256 d) {
        require(a < b);
        (token0, token1, num, den) = (a, b, n, d);
        MockToken(a).mint(address(this), 1e30);
        MockToken(b).mint(address(this), 1e30);
    }
    function swap(address to, bool zeroForOne, int256 amt, uint160, bytes calldata data)
        external returns (int256, int256)
    {
        uint256 inAmt = uint256(amt);
        uint256 out = zeroForOne ? inAmt * num / den : inAmt * den / num;
        out = out * 9995 / 10000;
        (address tin, address tout) = zeroForOne ? (token0, token1) : (token1, token0);
        MockToken(tout).send(to, out);
        uint256 before = MockToken(tin).balanceOf(address(this));
        (int256 d0, int256 d1) = zeroForOne ? (amt, -int256(out)) : (-int256(out), amt);
        FlashArb(msg.sender).uniswapV3SwapCallback(d0, d1, data);
        require(MockToken(tin).balanceOf(address(this)) >= before + inAmt, "IIA");
        return (d0, d1);
    }
}

contract MockMorpho {
    function flashLoan(address token, uint256 assets, bytes calldata data) external {
        MockToken(token).send(msg.sender, assets);
        FlashArb(msg.sender).onMorphoFlashLoan(assets, data);
        MockToken(token).pull(msg.sender, address(this), assets);
    }
}

contract MockAave {
    function flashLoanSimple(address receiver, address asset, uint256 amount, bytes calldata params, uint16)
        external
    {
        uint256 fee = amount * 5 / 10000;
        MockToken(asset).send(receiver, amount);
        require(FlashArb(receiver).executeOperation(asset, amount, fee, msg.sender, params), "exec");
        MockToken(asset).pull(receiver, address(this), amount + fee);
    }
}

// ------------------------------------------------------------------ tests
contract FlashArbTest is Test {
    MockToken usd;
    MockToken eth;
    MockMorpho morpho;
    MockAave aave;
    FlashArb arb;

    function setUp() public {
        usd = new MockToken(true);                                 // USDT-style, returns nothing
        eth = new MockToken(false);
        morpho = new MockMorpho();
        aave = new MockAave();
        usd.mint(address(morpho), 1e30);
        usd.mint(address(aave), 1e30);
        arb = new FlashArb(address(morpho), address(aave));
    }

    function outcome(FlashArb.Route memory r, uint256 amt, bool useAave) internal returns (int256 p, uint256 g) {
        try arb.simulate(r, amt, useAave) {
            revert("simulate must always revert");
        } catch (bytes memory err) {
            assertEq(bytes4(err), FlashArb.Outcome.selector, "unexpected revert");
            bytes memory body = new bytes(err.length - 4);
            for (uint256 i; i < body.length; i++) body[i] = err[i + 4];
            (p, g) = abi.decode(body, (int256, uint256));
        }
    }

    function pools() internal returns (MockV2 cheap, MockV2 dear) {
        cheap = new MockV2(address(eth), address(usd), 1000e18, 2_000_000e6);   // ETH at $2000
        dear = new MockV2(address(eth), address(usd), 1000e18, 2_100_000e6);    // ETH at $2100
    }

    function test_gap_is_profitable_and_nothing_is_kept() public {
        (MockV2 cheap, MockV2 dear) = pools();
        FlashArb.Route memory r = FlashArb.Route(address(usd), address(eth), address(cheap), 0, address(dear), 0);
        (int256 p, uint256 g) = outcome(r, 20_000e6, false);
        assertGt(p, 200e6);                                         // ~2.4% gap minus 0.6% fees on $20k
        assertGt(g, 0);
        assertEq(usd.balanceOf(address(arb)), 0);                   // reverted: no profit stays anywhere
        (uint112 a,,) = cheap.getReserves();
        assertEq(a, address(eth) < address(usd) ? 1000e18 : 2_000_000e6);   // pools untouched
    }

    function test_wrong_direction_reports_shortfall() public {
        (MockV2 cheap, MockV2 dear) = pools();
        FlashArb.Route memory r = FlashArb.Route(address(usd), address(eth), address(dear), 0, address(cheap), 0);
        (int256 p, uint256 g) = outcome(r, 20_000e6, false);
        assertLt(p, 0);
        assertEq(g, 0);
    }

    function test_aave_premium_is_paid() public {
        (MockV2 cheap, MockV2 dear) = pools();
        FlashArb.Route memory r = FlashArb.Route(address(usd), address(eth), address(cheap), 0, address(dear), 0);
        (int256 pm,) = outcome(r, 20_000e6, false);
        (int256 pa,) = outcome(r, 20_000e6, true);
        assertEq(pm - pa, int256(uint256(20_000e6) * 5 / 10000));
    }

    function test_aerodrome_leg() public {
        (MockV2 cheap,) = pools();
        MockAero aero = new MockAero(address(eth), address(usd), 1000e18, 2_100_000e6, 30);
        FlashArb.Route memory r = FlashArb.Route(address(usd), address(eth), address(cheap), 0, address(aero), 2);
        (int256 p,) = outcome(r, 20_000e6, false);
        assertGt(p, 200e6);
    }

    function test_v3_leg_and_callback_guard() public {
        (address a, address b) = address(eth) < address(usd) ? (address(eth), address(usd)) : (address(usd), address(eth));
        // price of token1 per token0 chosen so ETH sells for ~$2100 here
        MockV3 v3 = a == address(eth) ? new MockV3(a, b, 2100e6, 1e18) : new MockV3(a, b, 1e18, 2100e6);
        (MockV2 cheap,) = pools();
        FlashArb.Route memory r = FlashArb.Route(address(usd), address(eth), address(cheap), 0, address(v3), 1);
        (int256 p,) = outcome(r, 20_000e6, false);
        assertGt(p, 300e6);
        vm.expectRevert(FlashArb.BadCallback.selector);
        arb.uniswapV3SwapCallback(1, 0, abi.encode(address(usd)));   // random callers can't pull tokens
    }
}
