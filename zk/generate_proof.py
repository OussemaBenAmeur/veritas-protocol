from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    ezkl = import_ezkl()

    for path, hint in (
        (args.input, "Create an input with `python model/train.py` or the CLI."),
        (args.compiled_model, "Run `python zk/compile_circuit.py` first."),
        (args.pk, "Run `python zk/compile_circuit.py` first."),
        (args.vk, "Run `python zk/compile_circuit.py` first."),
        (args.settings, "Run `python zk/compile_circuit.py` first."),
        (args.srs, "Run `python zk/compile_circuit.py` first."),
    ):
        require_file(path, hint)

    args.witness.parent.mkdir(parents=True, exist_ok=True)
    args.proof.parent.mkdir(parents=True, exist_ok=True)

    print("[1/3] Generating witness...")
    run_ezkl(
        lambda: ezkl.gen_witness(
            data=str(args.input),
            model=str(args.compiled_model),
            output=str(args.witness),
        )
    )

    print("[2/3] Generating proof...")
    ok = run_ezkl(
        lambda: ezkl.prove(
            witness=str(args.witness),
            model=str(args.compiled_model),
            pk_path=str(args.pk),
            proof_path=str(args.proof),
            srs_path=str(args.srs),
        )
    )
    require_ok(ok, "proof generation failed")

    if not args.skip_verify:
        print("[3/3] Verifying proof locally...")
        ok = run_ezkl(
            lambda: ezkl.verify(
                proof_path=str(args.proof),
                settings_path=str(args.settings),
                vk_path=str(args.vk),
                srs_path=str(args.srs),
            )
        )
        require_ok(ok, "local proof verification failed")
    else:
        print("[3/3] Skipping local verification.")

    if args.calldata:
        print("Encoding EVM calldata...")
        run_ezkl(lambda: ezkl.encode_evm_calldata(proof=str(args.proof), calldata=str(args.calldata)))

    print(f"Generated proof: {args.proof}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate and verify an EZKL proof for Veritas.")
    parser.add_argument("--input", type=Path, default=ROOT / "zk" / "input.json")
    parser.add_argument("--compiled-model", type=Path, default=ROOT / "zk" / "model.compiled")
    parser.add_argument("--settings", type=Path, default=ROOT / "zk" / "settings.json")
    parser.add_argument("--srs", type=Path, default=ROOT / "zk" / "kzg.srs")
    parser.add_argument("--pk", type=Path, default=ROOT / "zk" / "pk.key")
    parser.add_argument("--vk", type=Path, default=ROOT / "zk" / "vk.key")
    parser.add_argument("--witness", type=Path, default=ROOT / "zk" / "witness.json")
    parser.add_argument("--proof", type=Path, default=ROOT / "zk" / "proof.json")
    parser.add_argument("--calldata", type=Path, default=None)
    parser.add_argument("--skip-verify", action="store_true")
    return parser.parse_args()


def import_ezkl():
    try:
        return importlib.import_module("ezkl")
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency `ezkl`. Install dependencies with `pip install -r requirements.txt`."
        ) from exc


def require_file(path: Path, hint: str) -> None:
    if not path.exists():
        raise SystemExit(f"Missing required file: {path}\n{hint}")


def require_ok(result, message: str) -> None:
    if result is False:
        raise SystemExit(message)


def run_ezkl(call):
    async def runner():
        result = call()
        if inspect.isawaitable(result):
            return await result
        return result

    return asyncio.run(runner())


if __name__ == "__main__":
    main()
