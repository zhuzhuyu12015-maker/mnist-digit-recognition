# MNIST Digit Recognition

[中文说明](README_CN.md)

A learning project based on PyTorch Examples MNIST, with a shared inference pipeline, a Chinese Gradio UI, API client, evaluation artifacts and tests. This project does not claim a new CNN architecture.

![Web interface demo](docs/screenshots/demo.png)

## Features and Gradio demo

- Train and evaluate the upstream CNN; inspect first-layer activations.
- Predict a single white-background, dark-stroke digit via CLI or Gradio.
- Inspect all ten probabilities and the 28×28 preprocessed image; toggle stroke enhancement or clear the canvas.
- Run `/recognize` using the Python client; four outputs: digit, probabilities, preview, status.

Local HTTP and API inference are verified. Mouse drawing and browser button interaction have not been verified.

## Model and preprocessing

```text
[N,1,28,28] → Conv(1,32,3) → ReLU → Conv(32,64,3) → ReLU
→ MaxPool(2) → Dropout(0.25) → Flatten(9216)
→ Linear(9216,128) → ReLU → Dropout(0.5) → Linear(128,10)
→ LogSoftmax → [N,10]
```

The output contains log probabilities; inference applies exp(). Training, evaluation and inference share normalization `(x - 0.1307) / 0.3081`. Custom inputs are composited onto white, converted to grayscale, inverted, cropped at threshold 40, resized within 20×20 and centered on 28×28. Optional 3×3 maximum filtering thickens strokes. Invalid/blank inputs are rejected; dimensions must be 1–4096 pixels. CPU inference uses eval(), inference_mode() and a cached model.

## Verified evaluation

The existing unchanged weights achieved **98.90% on the standard MNIST test set**: 9,890 correct and 110 incorrect out of 10,000 samples. See [metrics](results/metrics.json) for per-class precision, recall, F1, environment and weight SHA256.

![Confusion matrix](results/confusion_matrix.png)

![Misclassified examples](results/wrong_predictions.png)

![First-layer feature maps](results/cnn_features.png)

## Installation and environment

Python 3.11.18; PyTorch 2.11.0+cu128; torchvision 0.26.0+cu128; Gradio 5.50.0; gradio-client 1.14.0; NumPy 2.4.6; Pillow 11.3.0; Matplotlib 3.11.2; scikit-learn 1.9.1; pytest 9.2.0.

```bash
python -m venv .venv
.venv\Scripts\activate.bat
# Windows CMD; then install:
python -m pip install --dry-run -r requirements-dev.txt
python -m pip install -r requirements-dev.txt
```

Run commands from the project root using the intended environment's Python. For an existing PyTorch/CUDA environment, inspect dependencies first rather than upgrading core packages. CUDA builds require the appropriate official PyTorch package source; CPU inference does not require a GPU. A clean-environment installation and GPU training have not been verified.

Prepare MNIST before evaluation (requires internet once):

```cmd
python -c "from torchvision.datasets import MNIST; MNIST('data', train=True, download=True); MNIST('data', train=False, download=True)"
```

The directory must contain `MNIST/raw/`. Existing datasets can be used with `--data-dir PATH` without copying or modifying them. For weights, see [model notes](models/README.md): use the supplied `models/mnist_cnn.pt` if available, copy your original compatible checkpoint there, or train your own. No public weight download is provided.

## CLI, web and Python API

```bash
python -m mnist_app.predict examples/images/sample_digit.png
python -m mnist_app.predict examples/images/sample_digit.png --no-enhance
python -m mnist_app.app --port 7860
# In another terminal, from the project root:
python examples/api_client.py examples/images/sample_digit.png --url http://127.0.0.1:7860
python examples/api_client.py examples/images/sample_digit.png --url http://127.0.0.1:7860 --no-enhance
```

The server listens on 127.0.0.1 only, with public sharing disabled. Choose a free port and use the same URL in the client. Stop with Ctrl+C. The sample image has **no confirmed ground-truth label**; its predicted class is not an annotation. Enhancement on/off produced matching CLI/API probabilities in the recorded validation.

## Training, evaluation and tests

```bash
python -m mnist_app.train --help
python -m mnist_app.train --save-model
python -m mnist_app.evaluate --data-dir data
python -m mnist_app.visualize --data-dir data --index 0
python -m pytest -q -p no:cacheprovider
```

Training downloads MNIST into the project data directory if necessary. Evaluation and visualization never download or modify dataset files; point --data-dir at an existing MNIST root. Both save figures without a GUI, support --weights/--output-dir, and evaluation writes metrics.json. Training uses shuffled training data and ordered test data, CPU or CUDA, Adadelta and StepLR. Defaults (14 epochs, batch size 64, lr 1.0, gamma 0.7, seed 1) are upstream defaults, **not verified historical settings of the supplied weights**. `--save-model` defaults to `models/mnist_cnn_trained.pt`. Existing destinations are refused unless `--overwrite` is explicit; parent directories are created before training. `--dry-run` executes one training batch and one validation batch, then exits without saving even with `--save-model`.

```cmd
python -m mnist_app.train --dry-run --save-model --data-dir data
python -m mnist_app.predict examples/images/sample_digit.png --weights models/mnist_cnn_trained.pt
python -m mnist_app.evaluate --data-dir data --weights models/mnist_cnn_trained.pt --output-dir results/trained
```

Evaluation records `weights_file` as a project-relative path with forward slashes, or an absolute path for external weights.

Unit tests use synthetic images without weights; integration tests deliberately require the bundled weight and sample image, run on CPU and make no network requests. A missing weight is an error, not a skipped test. A small real-data forward/backward training smoke check is separate from full training. GPU training and full retraining were not performed.

## Layout

```text
mnist_app/       model.py, train.py, inference.py, predict.py,
                 app.py, evaluate.py, visualize.py, common.py
examples/       api_client.py, images/sample_digit.png
models/         mnist_cnn.pt, mnist_cnn_trained.pt (after training), README.md
results/        metrics.json, api_validation.json, three PNG figures
tests/          test_preprocess.py, test_inference.py
data/           local MNIST data (ignored)
```

## Limitations

MNIST performance does not measure accuracy on arbitrary handwriting, photographs, multiple digits or inverted backgrounds. Stroke enhancement can change shapes. Probabilities are not calibrated guarantees. First-layer maps are illustrative activations, not a complete explanation. Restart the app after replacing weights because the loaded model is cached.

## Upstream and license

[PyTorch Examples MNIST](https://github.com/pytorch/examples/tree/main/mnist) supplies the Net architecture and baseline training logic. Project extensions include package organization, shared preprocessing/inference, CLI, Chinese Gradio UI, API example, evaluation metadata, plots and tests. The actual historical training configuration of the supplied weights is unknown. The complete upstream BSD 3-Clause copyright notice and terms are retained in [LICENSE](LICENSE).
