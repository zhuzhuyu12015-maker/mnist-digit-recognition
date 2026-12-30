"""通过 Gradio API 识别图片。"""
import argparse
from pathlib import Path
from gradio_client import Client, handle_file

def call_api(image, url, enhance=True):
    path = Path(image)
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在: {path}")
    file = handle_file(str(path.resolve()))
    return Client(url, verbose=False).predict(
        {"background": file, "layers": [], "composite": file}, enhance, api_name="/recognize")

def main():
    parser = argparse.ArgumentParser(description="调用本地数字识别服务")
    parser.add_argument("image")
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--enhance", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        digit, probabilities, preview, message = call_api(args.image, args.url, args.enhance)
        if not digit:
            raise ValueError(message)
        print("预测数字:", digit)
        for item in probabilities["confidences"][:3]:
            print(f"{item['label']}: {item['confidence']:.6%}")
        print("预览:", preview)
        print("状态:", message)
    except Exception as exc:
        parser.exit(1, f"API 调用失败，请检查图片和服务状态: {exc}\n")

if __name__ == "__main__":
    main()
