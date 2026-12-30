"""只读评估已有 MNIST 数据，不自动下载。"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import numpy as np
import torch
from torchvision import datasets
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from .common import DEFAULT_DATA, DEFAULT_WEIGHTS, DEFAULT_RESULTS, ROOT, mnist_transform
from .inference import load_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    model = load_model(args.weights.resolve())
    dataset = datasets.MNIST(str(args.data_dir), train=False, download=False, transform=mnist_transform())
    loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            predicted.extend(model(images).argmax(1).tolist())
            actual.extend(labels.tolist())
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    report = classification_report(actual, predicted, labels=list(range(10)), output_dict=True, zero_division=0)
    errors = int((actual != predicted).sum())
    weights_path = args.weights.resolve()
    weights_file = (weights_path.relative_to(ROOT).as_posix()
                    if weights_path.is_relative_to(ROOT) else weights_path.as_posix())
    metrics = {"accuracy": float((actual == predicted).mean()), "samples": len(actual),
               "correct": len(actual)-errors, "errors": errors, "classification_report": report,
               "weights_file": weights_file,
               "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
               "dataset": "MNIST test", "device": "cpu", "python": platform.python_version(),
               "versions": {name: importlib.metadata.version(name) for name in
                            ["torch", "torchvision", "numpy", "Pillow", "matplotlib", "scikit-learn"]}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(confusion_matrix(actual, predicted, labels=list(range(10)))).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("MNIST Confusion Matrix")
    fig.tight_layout(); fig.savefig(args.output_dir / "confusion_matrix.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, idx in zip(axes.flat, np.flatnonzero(actual != predicted)[:12]):
        ax.imshow(dataset.data[idx], cmap="gray")
        ax.set_title(f"True: {actual[idx]}, Pred: {predicted[idx]}")
    fig.tight_layout(); fig.savefig(args.output_dir / "wrong_predictions.png", dpi=200); plt.close(fig)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(classification_report(actual, predicted, digits=4, zero_division=0))
    print(json.dumps({key: metrics[key] for key in ["accuracy", "samples", "correct", "errors", "weights_sha256"]}))

if __name__ == "__main__":
    main()
