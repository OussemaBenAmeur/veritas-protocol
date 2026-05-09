from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from eth_account import Account
from web3 import Web3


ROOT = Path(__file__).resolve().parents[1]
ZK_DIR = ROOT / "zk"
DEFAULT_INPUT = ZK_DIR / "input.json"
DEFAULT_PROOF = ZK_DIR / "proof.json"
DEFAULT_SETTINGS = ZK_DIR / "settings.json"
DEFAULT_ARTIFACT = ROOT / "artifacts" / "contracts" / "VeritasOracle.sol" / "VeritasOracle.json"


def main() -> None:
    args = parse_args()
    load_dotenv(ROOT / ".env")

    features = load_features(args)
    proof_bytes, instances = generate_proof(features, args.skip_local_verify)
    print(f"Proof bytes: {len(proof_bytes)}")
    print(f"Public instances: {instances}")

    if args.dry_run:
        print("Dry run complete. Skipping chain submission.")
        return

    threshold = scale_threshold(args.threshold, args.threshold_is_scaled)
    submit_to_chain(proof_bytes, instances, args.entity, threshold)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a Veritas proof and submit it on-chain.")
    parser.add_argument("--features", type=float, nargs=20, help="20 normalized feature values.")
    parser.add_argument("--features-file", type=Path, help="JSON file with a 20-value list or {'features': [...]}.")
    parser.add_argument("--entity", required=True, help="Entity identifier, e.g. a wallet address or customer ID.")
    parser.add_argument("--threshold", type=float, default=50.0, help="Risk threshold on the 0-ish to 100-ish score.")
    parser.add_argument(
        "--threshold-is-scaled",
        action="store_true",
        help="Treat --threshold as already scaled for the verifier public instance.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Generate proof but do not submit a transaction.")
    parser.add_argument("--skip-local-verify", action="store_true", help="Skip EZKL local proof verification.")
    return parser.parse_args()


def load_features(args: argparse.Namespace) -> list[float]:
    if args.features and args.features_file:
        raise SystemExit("Use either --features or --features-file, not both.")
    if args.features:
        return list(args.features)
    if args.features_file:
        payload = json.loads(args.features_file.read_text())
        values = read_feature_payload(payload)
        if len(values) != 20:
            raise SystemExit("--features-file must contain exactly 20 values.")
        return [float(value) for value in values]
    raise SystemExit("Provide --features or --features-file.")


def read_feature_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise SystemExit("--features-file must contain a JSON list or object.")
    if "features" in payload:
        return payload["features"]
    if "input_data" in payload and payload["input_data"]:
        return payload["input_data"][0]
    raise SystemExit("--features-file must contain `features` or `input_data`.")


def generate_proof(features: list[float], skip_local_verify: bool) -> tuple[bytes, list[int]]:
    input_data = {"input_data": [features]}
    DEFAULT_INPUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_INPUT.write_text(json.dumps(input_data, indent=2) + "\n")

    command = [sys.executable, str(ZK_DIR / "generate_proof.py")]
    if skip_local_verify:
        command.append("--skip-verify")
    subprocess.run(command, cwd=ROOT, check=True)

    proof_data = json.loads(DEFAULT_PROOF.read_text())
    proof_bytes = parse_proof_bytes(proof_data)
    instances = parse_instances(proof_data)
    if not instances:
        raise SystemExit("Proof has no public instances. Ensure EZKL output visibility is public.")
    return proof_bytes, instances


def parse_proof_bytes(proof_data: dict[str, Any]) -> bytes:
    proof = proof_data.get("proof")
    if isinstance(proof, list):
        return bytes(proof)
    if not isinstance(proof, str):
        raise SystemExit("Unsupported proof.json format: missing string/list `proof` field.")
    proof = proof.removeprefix("0x")
    return bytes.fromhex(proof)


def parse_instances(proof_data: dict[str, Any]) -> list[int]:
    instances = proof_data.get("instances", [])
    flattened = list(flatten(instances))
    return [parse_public_instance(value) for value in flattened]


def flatten(values):
    for value in values:
        if isinstance(value, list):
            yield from flatten(value)
        else:
            yield value


def parse_public_instance(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.removeprefix("0x")
        if len(normalized) == 64:
            return int.from_bytes(bytes.fromhex(normalized), "little")
        if value.startswith("0x") or any(char in "abcdefABCDEF" for char in normalized):
            return int(normalized, 16)
        return int(normalized)
    raise SystemExit(f"Unsupported public instance value: {value!r}")


def scale_threshold(threshold: float, already_scaled: bool) -> int:
    if already_scaled:
        return int(threshold)

    scale = load_output_scale(DEFAULT_SETTINGS)
    return int(round(threshold * (2**scale)))


def load_output_scale(settings_path: Path) -> int:
    if not settings_path.exists():
        return 0

    settings = json.loads(settings_path.read_text())
    candidates = (
        settings.get("model_output_scales"),
        settings.get("output_scales"),
        settings.get("run_args", {}).get("output_scale") if isinstance(settings.get("run_args"), dict) else None,
        settings.get("output_scale"),
    )
    for candidate in candidates:
        if isinstance(candidate, list) and candidate:
            return int(candidate[0])
        if isinstance(candidate, int):
            return candidate
    return 0


def submit_to_chain(proof_bytes: bytes, instances: list[int], entity_id: str, threshold: int) -> None:
    rpc_url = required_env("SEPOLIA_RPC_URL")
    private_key = required_env("PRIVATE_KEY")
    oracle_address = required_env("ORACLE_ADDRESS")

    w3 = Web3(Web3.HTTPProvider(rpc_url))
    if not w3.is_connected():
        raise SystemExit("Could not connect to SEPOLIA_RPC_URL.")

    account = Account.from_key(private_key)
    oracle = w3.eth.contract(address=Web3.to_checksum_address(oracle_address), abi=load_oracle_abi())
    entity_hash = Web3.keccak(text=entity_id)

    tx = oracle.functions.submitProof(
        proof_bytes,
        instances,
        entity_hash,
        threshold,
    ).build_transaction(
        {
            "from": account.address,
            "nonce": w3.eth.get_transaction_count(account.address),
            "chainId": w3.eth.chain_id,
            "gas": 500_000,
            "gasPrice": w3.eth.gas_price,
        }
    )

    signed = account.sign_transaction(tx)
    raw_transaction = getattr(signed, "raw_transaction", None) or signed.rawTransaction
    tx_hash = w3.eth.send_raw_transaction(raw_transaction)
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)

    print(f"Tx hash: {tx_hash.hex()}")
    print(f"Status: {'SUCCESS' if receipt.status == 1 else 'FAILED'}")

    profile = oracle.functions.reputations(entity_hash).call()
    print(f"Entity: {entity_id}")
    print(f"Last risk score: {profile[2]}")
    print(f"Flagged: {profile[4]}")
    print(f"Submission count: {profile[0]}")


def load_oracle_abi() -> list[dict[str, Any]]:
    if not DEFAULT_ARTIFACT.exists():
        raise SystemExit(
            f"Missing Hardhat artifact: {DEFAULT_ARTIFACT}\n"
            "Run `npm run compile` before submitting on-chain."
        )
    artifact = json.loads(DEFAULT_ARTIFACT.read_text())
    return artifact["abi"]


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


if __name__ == "__main__":
    main()
