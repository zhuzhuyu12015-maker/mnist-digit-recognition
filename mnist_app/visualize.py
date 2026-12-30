"""保存第一层前八个激活图，无需图形界面。"""
import argparse
from pathlib import Path
import torch
from torchvision import datasets
from .common import DEFAULT_DATA, DEFAULT_WEIGHTS, DEFAULT_RESULTS, mnist_transform
from .inference import load_model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dataset = datasets.MNIST(str(args.data_dir), train=False, download=False, transform=mnist_transform())
    image, label = dataset[args.index]
    model = load_model(args.weights.resolve())
    with torch.inference_mode():
        features = torch.relu(model.conv1(image.unsqueeze(0)))
        predicted = model(image.unsqueeze(0)).argmax(1).item()
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    axes.flat[0].imshow(image[0], cmap="gray")
    axes.flat[0].set_title(f"Label: {label}, Pred: {predicted}")
    for i, ax in enumerate(list(axes.flat)[1:]):
        ax.imshow(features[0, i], cmap="gray"); ax.set_title(f"Feature map {i+1}")
    for ax in axes.flat:
        ax.axis("off")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(args.output_dir / "cnn_features.png", dpi=200); plt.close(fig)
    print(f"Label: {label}, Pred: {predicted}, features: {tuple(features.shape)}")

if __name__ == "__main__":
    main()
