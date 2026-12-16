// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

// Stand-ins placed at real mainnet addresses on a local anvil chain (anvil_setCode) for the end-to-end
// test in tests/test_flashlab_e2e.py. No constructors: state is set with plain calls after placement.

contract E2EToken {
    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    function setBalance(address who, uint256 v) external { balanceOf[who] = v; }
    function transfer(address to, uint256 v) external returns (bool) { _move(msg.sender, to, v); return true; }
    function approve(address s, uint256 v) external returns (bool) { allowance[msg.sender][s] = v; return true; }
    function transferFrom(address f, address to, uint256 v) external returns (bool) {
        require(allowance[f][msg.sender] >= v, "allowance");
        allowance[f][msg.sender] -= v;
        _move(f, to, v);
        return true;
    }
    function _move(address f, address to, uint256 v) internal {
        require(balanceOf[f] >= v, "balance");
        balanceOf[f] -= v;
        balanceOf[to] += v;
    }
}

contract E2EFactory {
    mapping(address => mapping(address => address)) public getPair;
    function setPair(address a, address b, address p) external { getPair[a][b] = p; getPair[b][a] = p; }
    function getPool(address, address, uint24) external pure returns (address) { return address(0); }
}

contract E2EPair {
    event Sync(uint112 reserve0, uint112 reserve1);
    address public token0;
    address public token1;
    uint112 r0;
    uint112 r1;

    function init(address a, address b) external { (token0, token1) = (a, b); }
    function set(uint112 a, uint112 b) external {
        E2EToken(token0).setBalance(address(this), a);
        E2EToken(token1).setBalance(address(this), b);
        (r0, r1) = (a, b);
        emit Sync(a, b);
    }
    function getReserves() external view returns (uint112, uint112, uint32) { return (r0, r1, 0); }
    function swap(uint256 o0, uint256 o1, address to, bytes calldata) external {
        if (o0 > 0) E2EToken(token0).transfer(to, o0);
        if (o1 > 0) E2EToken(token1).transfer(to, o1);
        uint256 b0 = E2EToken(token0).balanceOf(address(this));
        uint256 b1 = E2EToken(token1).balanceOf(address(this));
        uint256 in0 = b0 > r0 - o0 ? b0 - (r0 - o0) : 0;
        uint256 in1 = b1 > r1 - o1 ? b1 - (r1 - o1) : 0;
        require((b0 * 1000 - in0 * 3) * (b1 * 1000 - in1 * 3) >= uint256(r0) * r1 * 1e6, "K");
        (r0, r1) = (uint112(b0), uint112(b1));
        emit Sync(r0, r1);
    }
}

interface IFlashBorrower { function onMorphoFlashLoan(uint256 assets, bytes calldata data) external; }

contract E2EMorpho {
    function flashLoan(address token, uint256 assets, bytes calldata data) external {
        E2EToken(token).transfer(msg.sender, assets);
        IFlashBorrower(msg.sender).onMorphoFlashLoan(assets, data);
        E2EToken(token).transferFrom(msg.sender, address(this), assets);
    }
}
