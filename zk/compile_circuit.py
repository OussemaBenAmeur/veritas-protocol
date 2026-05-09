from __future__ import annotations

import argparse
import asyncio
import importlib
import inspect
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    ezkl = import_ezkl()

    require_file(args.model, "Run `python model/train.py` before compiling the circuit.")
    require_file(args.calibration_data, "Run `python model/train.py` to generate calibration data.")

    args.settings.parent.mkdir(parents=True, exist_ok=True)
    args.compiled_model.parent.mkdir(parents=True, exist_ok=True)
    args.verifier_sol.parent.mkdir(parents=True, exist_ok=True)

    run_args = build_run_args(ezkl)

    print("[1/5] Generating EZKL settings...")
    ok = run_ezkl(
        lambda: ezkl.gen_settings(
            model=str(args.model),
            output=str(args.settings),
            py_run_args=run_args,
        )
    )
    require_ok(ok, "settings generation failed")

    print("[2/5] Calibrating settings...")
    calibration_kwargs = {
        "data": str(args.calibration_data),
        "model": str(args.model),
        "settings": str(args.settings),
        "target": args.target,
        "lookup_safety_margin": args.lookup_safety_margin,
    }
    if args.max_logrows is not None:
        calibration_kwargs["max_logrows"] = args.max_logrows
    ok = run_ezkl(lambda: ezkl.calibrate_settings(**calibration_kwargs))
    require_ok(ok, "settings calibration failed")

    print("[3/5] Compiling ONNX to EZKL circuit...")
    ok = run_ezkl(
        lambda: ezkl.compile_circuit(
            model=str(args.model),
            compiled_circuit=str(args.compiled_model),
            settings_path=str(args.settings),
        )
    )
    require_ok(ok, "circuit compilation failed")

    print("[4/5] Fetching SRS and generating proving/verifying keys...")
    ok = run_ezkl(lambda: ezkl.get_srs(settings_path=str(args.settings), srs_path=str(args.srs)))
    require_ok(ok, "SRS generation/download failed")

    ok = run_ezkl(
        lambda: ezkl.setup(
            model=str(args.compiled_model),
            vk_path=str(args.vk),
            pk_path=str(args.pk),
            srs_path=str(args.srs),
        )
    )
    require_ok(ok, "key setup failed")

    print("[5/5] Creating EVM verifier...")
    ok = run_ezkl(
        lambda: ezkl.create_evm_verifier(
            vk_path=str(args.vk),
            settings_path=str(args.settings),
            sol_code_path=str(args.verifier_sol),
            abi_path=str(args.verifier_abi),
            srs_path=str(args.srs),
        )
    )
    require_ok(ok, "EVM verifier generation failed")

    print(f"Generated verifier: {args.verifier_sol}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compile the Veritas ONNX model into an EZKL circuit.")
    parser.add_argument("--model", type=Path, default=ROOT / "model" / "model.onnx")
    parser.add_argument("--calibration-data", type=Path, default=ROOT / "zk" / "calibration.json")
    parser.add_argument("--settings", type=Path, default=ROOT / "zk" / "settings.json")
    parser.add_argument("--compiled-model", type=Path, default=ROOT / "zk" / "model.compiled")
    parser.add_argument("--srs", type=Path, default=ROOT / "zk" / "kzg.srs")
    parser.add_argument("--pk", type=Path, default=ROOT / "zk" / "pk.key")
    parser.add_argument("--vk", type=Path, default=ROOT / "zk" / "vk.key")
    parser.add_argument("--verifier-sol", type=Path, default=ROOT / "contracts" / "Halo2Verifier.sol")
    parser.add_argument("--verifier-abi", type=Path, default=ROOT / "contracts" / "Halo2Verifier.abi")
    parser.add_argument("--target", choices=("resources", "accuracy"), default="resources")
    parser.add_argument("--lookup-safety-margin", type=int, default=2)
    parser.add_argument("--max-logrows", type=int, default=None)
    return parser.parse_args()


def import_ezkl():
    try:
        return importlib.import_module("ezkl")
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency `ezkl`. Install dependencies with `pip install -r requirements.txt`."
        ) from exc


def build_run_args(ezkl):
    if not hasattr(ezkl, "PyRunArgs"):
        return None

    run_args = ezkl.PyRunArgs()
    run_args.input_visibility = "private"
    run_args.output_visibility = "public"
    run_args.param_visibility = "fixed"
    return run_args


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
