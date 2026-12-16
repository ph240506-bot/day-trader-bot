// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import "forge-std/Test.sol";
import "../src/FlashArb.sol";

/// Driven by verify.py: replays one gap on a fork of Ethereum at the end of a given block.
/// Prints "RESULT <amount> <profit> <gas>" or "FAILED <amount> <revert data>" per amount tried.
contract Replay is Test {
    function test_replay() public {
        if (!vm.envOr("REPLAY", false)) return;                // skipped in ordinary `forge test`
        FlashArb arb = new FlashArb(vm.envAddress("MORPHO"), vm.envAddress("AAVE"));
        FlashArb.Route memory r = FlashArb.Route(
            vm.envAddress("LOAN"), vm.envAddress("MID"),
            vm.envAddress("POOL_BUY"), uint8(vm.envUint("KIND_BUY")),
            vm.envAddress("POOL_SELL"), uint8(vm.envUint("KIND_SELL")));
        uint256[] memory amounts = vm.envUint("AMOUNTS", ",");
        bool useAave = vm.envOr("USE_AAVE", false);
        for (uint256 i; i < amounts.length; i++) {
            try arb.simulate(r, amounts[i], useAave) {
                console.log(string.concat("FAILED ", vm.toString(amounts[i]), " no-outcome"));
            } catch (bytes memory err) {
                if (err.length == 68 && bytes4(err) == FlashArb.Outcome.selector) {
                    (int256 p, uint256 g) = abi.decode(strip(err), (int256, uint256));
                    console.log(string.concat("RESULT ", vm.toString(amounts[i]), " ", vm.toString(p), " ",
                                              vm.toString(g)));
                } else {
                    console.log(string.concat("FAILED ", vm.toString(amounts[i]), " ", vm.toString(err)));
                }
            }
        }
    }

    function strip(bytes memory e) internal pure returns (bytes memory o) {
        o = new bytes(e.length - 4);
        for (uint256 i; i < o.length; i++) o[i] = e[i + 4];
    }
}
