"""项目路径与共享标准化。"""
from pathlib import Path
from torchvision import transforms
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "mnist_cnn.pt"
DEFAULT_DATA = ROOT / "data"
DEFAULT_RESULTS = ROOT / "results"
def mnist_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
