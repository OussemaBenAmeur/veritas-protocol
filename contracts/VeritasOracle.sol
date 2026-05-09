// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IHalo2Verifier {
    function verifyProof(bytes calldata proof, uint256[] calldata instances) external returns (bool);
}

contract VeritasOracle {
    IHalo2Verifier public immutable verifier;

    struct RiskProfile {
        uint256 submissionCount;
        uint256 totalRiskScore;
        uint256 lastScore;
        uint256 lastTimestamp;
        bool flagged;
    }

    mapping(bytes32 => RiskProfile) public reputations;

    event VerdictIssued(
        bytes32 indexed entityHash,
        uint256 riskScore,
        bool flagged,
        uint256 timestamp
    );

    error EmptyInstances();
    error InvalidVerifier();
    error InvalidZkProof();

    constructor(address verifierAddress) {
        if (verifierAddress == address(0)) revert InvalidVerifier();
        verifier = IHalo2Verifier(verifierAddress);
    }

    function submitProof(
        bytes calldata proof,
        uint256[] calldata instances,
        bytes32 entityHash,
        uint256 threshold
    ) external {
        if (instances.length == 0) revert EmptyInstances();
        if (!verifier.verifyProof(proof, instances)) revert InvalidZkProof();

        // EZKL exposes public outputs as fixed-point field elements.
        uint256 riskScore = instances[0];

        RiskProfile storage profile = reputations[entityHash];
        profile.submissionCount += 1;
        profile.totalRiskScore += riskScore;
        profile.lastScore = riskScore;
        profile.lastTimestamp = block.timestamp;
        profile.flagged = riskScore > threshold;

        emit VerdictIssued(entityHash, riskScore, profile.flagged, block.timestamp);
    }

    function averageRisk(bytes32 entityHash) external view returns (uint256) {
        RiskProfile storage profile = reputations[entityHash];
        if (profile.submissionCount == 0) {
            return 0;
        }
        return profile.totalRiskScore / profile.submissionCount;
    }
}
