# Model weights

`mnist_cnn.pt` is the existing checkpoint copied unchanged from the original learning project. Architecture and baseline: [PyTorch Examples MNIST](https://github.com/pytorch/examples/tree/main/mnist), BSD 3-Clause; see [LICENSE](../LICENSE). The historical training configuration is unknown.

SHA256: `d111b02627359abc6648bcb13e642d29036ad2dca45d262086182be8d56c6f11`.

On 10,000 MNIST test images: 98.90% accuracy, 9,890 correct, 110 errors. See [metrics](../results/metrics.json).

If this file is absent, copy the compatible checkpoint from your original learning project into `models/mnist_cnn.pt` and verify the SHA256 above. No public download URL is supplied. Alternatively, prepare MNIST as described in the main README and run `python -m mnist_app.train --save-model`. This creates your own `models/mnist_cnn_trained.pt`; its accuracy must be evaluated separately.

Existing output files require explicit `--overwrite`. Dry-run never saves weights. Use a trained checkpoint with:

```cmd
python -m mnist_app.predict examples/images/sample_digit.png --weights models/mnist_cnn_trained.pt
python -m mnist_app.evaluate --data-dir data --weights models/mnist_cnn_trained.pt --output-dir results/trained
```

Checkpoints must match `mnist_app.model.Net`. Only load weights from a trusted source. Restart the web app after replacing its default checkpoint to refresh the model cache.
