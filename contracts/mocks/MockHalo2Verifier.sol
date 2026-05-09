// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract MockHalo2Verifier {
    bool public result = true;

    function setResult(bool nextResult) external {
        result = nextResult;
    }

    function verifyProof(bytes calldata, uint256[] calldata) external view returns (bool) {
        return result;
    }
}
