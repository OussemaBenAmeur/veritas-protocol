const fs = require("fs");
const path = require("path");
const hre = require("hardhat");
require("dotenv").config();

async function main() {
  const verifier = await resolveVerifier();
  const verifierAddress = await verifier.getAddress();
  console.log("Halo2Verifier address:", verifierAddress);

  const Oracle = await hre.ethers.getContractFactory("VeritasOracle");
  const oracle = await Oracle.deploy(verifierAddress);
  await oracle.waitForDeployment();
  const oracleAddress = await oracle.getAddress();
  console.log("VeritasOracle deployed to:", oracleAddress);

  writeDeployment({
    network: hre.network.name,
    verifier: verifierAddress,
    oracle: oracleAddress
  });
}

async function resolveVerifier() {
  if (process.env.VERIFIER_ADDRESS) {
    const verifierAddress = process.env.VERIFIER_ADDRESS;
    const signer = (await hre.ethers.getSigners())[0];
    return {
      getAddress: async () => verifierAddress,
      signer
    };
  }

  try {
    const Verifier = await hre.ethers.getContractFactory("Halo2Verifier");
    const verifier = await Verifier.deploy();
    await verifier.waitForDeployment();
    console.log("Halo2Verifier deployed to:", await verifier.getAddress());
    return verifier;
  } catch (error) {
    throw new Error(
      "No VERIFIER_ADDRESS was provided and a compiled Halo2Verifier artifact was not found. " +
        "Run `python zk/compile_circuit.py` first, or set VERIFIER_ADDRESS in .env. " +
        `Original error: ${error.message}`
    );
  }
}

function writeDeployment(deployment) {
  const directory = path.join(__dirname, "..", "deployments");
  fs.mkdirSync(directory, { recursive: true });
  const file = path.join(directory, `${deployment.network}.json`);
  fs.writeFileSync(file, JSON.stringify(deployment, null, 2) + "\n");
  console.log("Deployment saved to:", file);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
