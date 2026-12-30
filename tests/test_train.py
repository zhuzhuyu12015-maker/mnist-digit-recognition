"""Small synthetic training checks; no downloads or full training."""
import sys
from types import SimpleNamespace
import pytest
import torch
from mnist_app import train as module

@pytest.mark.parametrize("save", [False, True])
@pytest.mark.parametrize("existing", [False, True])
def test_dry_run_never_saves(monkeypatch, tmp_path, save, existing):
    images = torch.zeros(6, 1, 28, 28)
    labels = torch.zeros(6, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(images, labels)
    monkeypatch.setattr(module.datasets, "MNIST", lambda *a, **k: dataset)
    calls = []
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(784, 10)
        def forward(self, x):
            calls.append(self.training)
            return self.linear(x.flatten(1)).log_softmax(1)
    monkeypatch.setattr(module, "Net", Tiny)
    output = tmp_path / "nested" / "weights.pt"
    if existing:
        output.parent.mkdir()
        output.write_bytes(b"keep")
    args = ["train", "--dry-run", "--no-accel", "--epochs", "3",
            "--batch-size", "2", "--test-batch-size", "2", "--weights", str(output)]
    if save:
        args.append("--save-model")
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(module.torch, "save", lambda *a, **k: pytest.fail("dry-run saved weights"))
    module.main()
    assert calls == [True, False]
    assert output.read_bytes() == b"keep" if existing else not output.parent.exists()


def test_existing_output_refused_before_dataset(monkeypatch, tmp_path):
    output = tmp_path / "weights.pt"
    output.write_bytes(b"keep")
    monkeypatch.setattr(sys, "argv", ["train", "--save-model", "--weights", str(output)])
    monkeypatch.setattr(module.datasets, "MNIST", lambda *a, **k: pytest.fail("loaded data before output check"))
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert output.read_bytes() == b"keep"


@pytest.mark.parametrize("overwrite", [False, True])
def test_save_output(monkeypatch, tmp_path, overwrite):
    output = tmp_path / "nested" / "weights.pt"
    if overwrite:
        output.parent.mkdir()
        output.write_bytes(b"old")
    def dataset(*a, **k):
        assert output.parent.is_dir()
        return torch.utils.data.TensorDataset(torch.zeros(1, 1, 28, 28), torch.zeros(1, dtype=torch.long))
    monkeypatch.setattr(module.datasets, "MNIST", dataset)
    args = ["train", "--save-model", "--no-accel", "--epochs", "0", "--weights", str(output)]
    if overwrite:
        args.append("--overwrite")
    monkeypatch.setattr(sys, "argv", args)
    module.main()
    assert output.stat().st_size > 3
