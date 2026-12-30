"""MNIST CPU 推理；不依赖 Gradio，可单独测试。"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from .model import Net
from .common import DEFAULT_WEIGHTS, mnist_transform


def as_image(value):
    """接收 PIL、uint8 数组或编辑器字典；透明像素合成到白底。"""
    if value is None:
        raise ValueError("请先在画板上书写一个数字。")
    if isinstance(value, dict):
        composite = value.get("composite")
        if composite is not None:
            return as_image(composite)
        background = value.get("background")
        layers = value.get("layers", [])
        if not isinstance(layers, list):
            raise ValueError("画板图层格式无效。")
        if background is None:
            if not layers:
                raise ValueError("请先在画板上书写一个数字。")
            first = layers[0]
            if not isinstance(first, Image.Image):
                raise ValueError("缺少有效的画板合成图。")
            base = Image.new("RGBA", first.size, "white")
        else:
            base = as_image(background).convert("RGBA")
        for layer in layers:
            if not isinstance(layer, Image.Image) or layer.size != base.size:
                raise ValueError("画板图层尺寸或格式无效。")
            base = Image.alpha_composite(base, layer.convert("RGBA"))
        return as_image(base)
    if isinstance(value, np.ndarray):
        if value.dtype != np.uint8 or value.ndim not in (2, 3):
            raise ValueError("图片必须是 uint8 灰度、RGB 或 RGBA 数组。")
        if value.ndim == 3 and value.shape[2] not in (3, 4):
            raise ValueError("图片通道数无效。")
        if 0 in value.shape or max(value.shape[:2]) > 4096:
            raise ValueError("图片尺寸必须在 1 到 4096 像素之间。")
        value = Image.fromarray(value)
    if not isinstance(value, Image.Image):
        raise ValueError("图片格式无效，请重新书写。")
    if min(value.size) < 1 or max(value.size) > 4096:
        raise ValueError("图片尺寸必须在 1 到 4096 像素之间。")
    rgba = value.convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(white, rgba).convert("L")


def preprocess(value, enhance=True):
    image = ImageOps.invert(as_image(value))
    bbox = image.point(lambda p: 255 if p > 40 else 0).getbbox()
    if bbox is None:
        raise ValueError("画板为空，请先书写一个数字。")
    image = image.crop(bbox)
    # Match Pillow contain's rounding for ordinary inputs, clamping thin axes.
    width, height = image.size
    if width > height:
        size = (20, max(1, min(20, round(height / width * 20))))
    else:
        size = (max(1, min(20, round(width / height * 20))), 20)
    image = image.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    canvas = ImageOps.autocontrast(canvas)
    if enhance:
        canvas = canvas.filter(ImageFilter.MaxFilter(3))
    transform = mnist_transform()
    return transform(canvas).unsqueeze(0), canvas


@lru_cache(maxsize=1)
def load_model(weights=DEFAULT_WEIGHTS):
    model = Net()
    path = Path(weights)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model


def predict(value, enhance=True, weights=DEFAULT_WEIGHTS):
    tensor, preview = preprocess(value, enhance)
    with torch.inference_mode():
        probabilities = load_model(weights)(tensor).exp()[0].tolist()
    digit = max(range(10), key=probabilities.__getitem__)
    return str(digit), {str(i): p for i, p in enumerate(probabilities)}, preview
