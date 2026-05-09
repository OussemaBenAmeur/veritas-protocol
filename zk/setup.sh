#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${ROOT_DIR}"

python -m pip install -r requirements.txt
if ! python -c "import importlib.util; raise SystemExit(0 if importlib.util.find_spec('torch') else 1)"; then
  python -m pip install -r requirements-torch-cpu.txt
fi
python model/train.py
python zk/compile_circuit.py
python zk/generate_proof.py
