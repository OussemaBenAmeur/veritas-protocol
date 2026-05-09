const { expect } = require("chai");
const { ethers } = require("hardhat");
const { anyValue } = require("@nomicfoundation/hardhat-chai-matchers/withArgs");

describe("VeritasOracle", function () {
  async function deployFixture() {
    const Verifier = await ethers.getContractFactory("MockHalo2Verifier");
    const verifier = await Verifier.deploy();
    await verifier.waitForDeployment();

    const Oracle = await ethers.getContractFactory("VeritasOracle");
    const oracle = await Oracle.deploy(await verifier.getAddress());
    await oracle.waitForDeployment();

    return { verifier, oracle };
  }

  it("records a valid verdict and rolling average", async function () {
    const { oracle } = await deployFixture();
    const entityHash = ethers.keccak256(ethers.toUtf8Bytes("entity-1"));

    await expect(oracle.submitProof("0x1234", [65], entityHash, 60))
      .to.emit(oracle, "VerdictIssued")
      .withArgs(entityHash, 65, true, anyValue);

    await oracle.submitProof("0x1234", [35], entityHash, 60);

    const profile = await oracle.reputations(entityHash);
    expect(profile.submissionCount).to.equal(2);
    expect(profile.totalRiskScore).to.equal(100);
    expect(profile.lastScore).to.equal(35);
    expect(profile.flagged).to.equal(false);
    expect(await oracle.averageRisk(entityHash)).to.equal(50);
  });

  it("rejects invalid proofs", async function () {
    const { verifier, oracle } = await deployFixture();
    const entityHash = ethers.keccak256(ethers.toUtf8Bytes("entity-2"));

    await verifier.setResult(false);

    await expect(oracle.submitProof("0x1234", [65], entityHash, 60))
      .to.be.revertedWithCustomError(oracle, "InvalidZkProof");
  });

  it("rejects empty public instances", async function () {
    const { oracle } = await deployFixture();
    const entityHash = ethers.keccak256(ethers.toUtf8Bytes("entity-3"));

    await expect(oracle.submitProof("0x1234", [], entityHash, 60))
      .to.be.revertedWithCustomError(oracle, "EmptyInstances");
  });
});
