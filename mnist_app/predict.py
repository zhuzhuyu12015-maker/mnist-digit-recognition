"""命令行图片预测，不假定真实标签。"""
import argparse
from PIL import Image
from .inference import predict
from .common import DEFAULT_WEIGHTS

def main():
    parser = argparse.ArgumentParser(description="预测白底黑字图片")
    parser.add_argument("image")
    parser.add_argument("--enhance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args()
    try:
        with Image.open(args.image) as image:
            digit, probabilities, _ = predict(image, args.enhance, args.weights)
        print("预测数字:", digit)
        for label, probability in sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:3]:
            print(f"{label}: {probability:.6%}")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"预测失败: {exc}\n")

if __name__ == "__main__":
    main()
