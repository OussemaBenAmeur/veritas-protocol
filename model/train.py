from __future__ import annotations

import argparse
import inspect
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .dataset import load_dataset
except ImportError:
    from dataset import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX_PATH = ROOT / "model" / "model.onnx"
DEFAULT_METADATA_PATH = ROOT / "model" / "training_metadata.json"
DEFAULT_SAMPLE_PATH = ROOT / "model" / "sample_input.json"
DEFAULT_ZK_INPUT_PATH = ROOT / "zk" / "input.json"
DEFAULT_CALIBRATION_PATH = ROOT / "zk" / "calibration.json"
DEFAULT_ONNX_OPSET = 11


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int = 20) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class RiskScorer(nn.Module):
    """Wrap an autoencoder and expose a public 0-ish to 100-ish risk score."""

    def __init__(self, autoencoder: Autoencoder, threshold: float) -> None:
        super().__init__()
        self.autoencoder = autoencoder
        self.register_buffer("threshold", torch.tensor(max(threshold, 1e-8), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reconstructed = self.autoencoder(x)
        mse = torch.mean(torch.square(reconstructed - x), dim=1, keepdim=True)
        return mse / self.threshold * 50.0


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    dataset = load_dataset(
        csv_path=args.csv,
        target_column=args.target_column,
        n_features=args.features,
        synthetic_samples=args.synthetic_samples,
        test_size=args.test_size,
        random_state=args.seed,
    )

    model = Autoencoder(input_dim=args.features)
    train_autoencoder(model, dataset.x_train_normal, args)

    model.eval()
    normal_errors = reconstruction_errors(model, dataset.x_test_normal)
    fraud_errors = reconstruction_errors(model, dataset.x_test_fraud)
    threshold = float(np.percentile(normal_errors, args.threshold_percentile))

    scorer = RiskScorer(model, threshold)
    scorer.eval()
    export_onnx(scorer, args.output, args.features, args.opset)

    normal_scores = normal_errors / max(threshold, 1e-8) * 50.0
    fraud_scores = fraud_errors / max(threshold, 1e-8) * 50.0
    metadata = {
        "input_features": args.features,
        "feature_names": dataset.feature_names,
        "threshold_percentile": args.threshold_percentile,
        "reconstruction_threshold": threshold,
        "normal_error_mean": float(np.mean(normal_errors)),
        "fraud_error_mean": float(np.mean(fraud_errors)) if len(fraud_errors) else None,
        "normal_risk_score_mean": float(np.mean(normal_scores)),
        "fraud_risk_score_mean": float(np.mean(fraud_scores)) if len(fraud_scores) else None,
        "parameter_count": count_parameters(model),
        "onnx_opset": args.opset,
        "onnx_output": "risk_score = reconstruction_mse / threshold * 50",
    }
    write_json(args.metadata, metadata)
    write_ezkl_inputs(dataset, args)

    print(f"Saved ONNX model: {args.output}")
    print(f"Saved metadata: {args.metadata}")
    print(f"Parameter count: {metadata['parameter_count']}")
    print(f"Normal mean risk score: {metadata['normal_risk_score_mean']:.2f}")
    if metadata["fraud_risk_score_mean"] is not None:
        print(f"Fraud mean risk score: {metadata['fraud_risk_score_mean']:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and export the Veritas anomaly scorer.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional fraud dataset CSV.")
    parser.add_argument("--target-column", default=None, help="Target column for CSV datasets.")
    parser.add_argument("--features", type=int, default=20, help="Model input feature count.")
    parser.add_argument("--synthetic-samples", type=int, default=10_000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-cuda", action="store_true", help="Force CPU training.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--threshold-percentile", type=float, default=95.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--sample-output", type=Path, default=DEFAULT_SAMPLE_PATH)
    parser.add_argument("--zk-input", type=Path, default=DEFAULT_ZK_INPUT_PATH)
    parser.add_argument("--calibration-output", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--opset", type=int, default=DEFAULT_ONNX_OPSET)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def train_autoencoder(model: Autoencoder, x_train_normal: np.ndarray, args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    model.to(device)
    data = TensorDataset(torch.from_numpy(x_train_normal))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = nn.MSELoss()

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)

        if epoch == 1 or epoch == args.epochs or epoch % 5 == 0:
            avg_loss = total_loss / len(x_train_normal)
            print(f"epoch={epoch:02d} train_mse={avg_loss:.6f}")

    model.to("cpu")


def reconstruction_errors(model: Autoencoder, values: np.ndarray) -> np.ndarray:
    if len(values) == 0:
        return np.array([], dtype=np.float32)
    with torch.no_grad():
        x = torch.from_numpy(values.astype(np.float32))
        reconstructed = model(x)
        errors = torch.mean(torch.square(reconstructed - x), dim=1)
    return errors.numpy()


def export_onnx(model: nn.Module, output_path: Path, features: int, opset: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy_input = torch.randn(1, features, dtype=torch.float32)
    kwargs = build_onnx_export_kwargs(opset)
    torch.onnx.export(model, dummy_input, str(output_path), **kwargs)


def build_onnx_export_kwargs(opset: int) -> dict:
    kwargs = {
        "input_names": ["input"],
        "output_names": ["risk_score"],
        "opset_version": opset,
        "dynamic_axes": None,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    return kwargs


def write_ezkl_inputs(dataset, args: argparse.Namespace) -> None:
    sample = dataset.x_test_fraud[0] if len(dataset.x_test_fraud) else dataset.x_test[0]
    calibration = dataset.x_test[: min(32, len(dataset.x_test))]

    write_json(args.sample_output, {"input_data": [sample.astype(float).tolist()]})
    write_json(args.zk_input, {"input_data": [sample.astype(float).tolist()]})
    write_json(args.calibration_output, {"input_data": calibration.astype(float).tolist()})


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


if __name__ == "__main__":
    main()
