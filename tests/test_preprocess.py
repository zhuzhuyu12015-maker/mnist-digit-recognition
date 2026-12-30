"""预处理单元测试不加载权重。"""
import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from mnist_app.inference import preprocess

def digit(mode="L"):
    image = Image.new("L", (80, 80), 255)
    ImageDraw.Draw(image).line([(20,20),(60,20),(35,65)], fill=0, width=2)
    return image.convert(mode)

@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_image_modes(mode):
    tensor, preview = preprocess(digit(mode))
    assert tensor.shape == (1,1,28,28)
    assert torch.isfinite(tensor).all()
    assert preview.size == (28,28)

@pytest.mark.parametrize("value", [None, Image.new("L",(28,28),255), Image.new("RGBA",(28,28),(0,0,0,0)),
    np.zeros((28,28),dtype=np.float32), np.zeros((28,),dtype=np.uint8),
    np.zeros((28,28,2),dtype=np.uint8), "invalid", Image.new("L",(4097,1))])
def test_invalid(value):
    with pytest.raises(ValueError):
        preprocess(value)

def test_enhancement():
    _, plain = preprocess(digit(), False)
    _, enhanced = preprocess(digit(), True)
    a, b = np.asarray(plain), np.asarray(enhanced)
    assert np.all(b >= a)
    assert np.any(b > a)

def test_transparent_background():
    image = Image.new("RGBA",(80,80),(0,0,0,0))
    ImageDraw.Draw(image).line([(20,20),(60,20),(35,65)],fill=(0,0,0,255),width=2)
    a, _ = preprocess(image)
    b, _ = preprocess(digit())
    assert torch.equal(a,b)

@pytest.mark.parametrize("channels", [None, 3, 4])
def test_valid_arrays(channels):
    image = digit("L" if channels is None else "RGB" if channels == 3 else "RGBA")
    expected, _ = preprocess(image)
    actual, _ = preprocess(np.asarray(image))
    assert torch.equal(actual, expected)

@pytest.mark.parametrize("shape", [(0,28), (28,0,3), (4097,1)])
def test_array_dimensions(shape):
    with pytest.raises(ValueError):
        preprocess(np.zeros(shape,dtype=np.uint8))

def test_editor_composite():
    expected, _ = preprocess(digit())
    actual, _ = preprocess({"composite": digit(), "layers": []})
    assert torch.equal(actual, expected)

def test_normalization():
    from mnist_app.common import mnist_transform
    image = Image.new("L",(28,28),0)
    assert torch.allclose(mnist_transform()(image),torch.full((1,28,28),-0.1307/0.3081))


@pytest.mark.parametrize("size", [(1, 4096), (4096, 1)])
@pytest.mark.parametrize("enhance", [False, True])
def test_extreme_aspect_ratio(size, enhance):
    image = Image.new("L", size, 0)
    tensor, preview = preprocess(image, enhance)
    assert torch.isfinite(tensor).all()
    assert np.asarray(preview).max() > 0
    bbox = preview.getbbox()
    assert bbox is not None
    if not enhance:
        assert 1 <= bbox[2] - bbox[0] <= 20
        assert 1 <= bbox[3] - bbox[1] <= 20


@pytest.mark.parametrize("enhance", [False, True])
def test_normal_input_unchanged(enhance):
    from PIL import ImageOps, ImageFilter
    image = ImageOps.invert(digit())
    bbox = image.point(lambda p: 255 if p > 40 else 0).getbbox()
    image = ImageOps.contain(image.crop(bbox), (20, 20), method=Image.Resampling.LANCZOS)
    expected = Image.new("L", (28, 28), 0)
    expected.paste(image, ((28-image.width)//2, (28-image.height)//2))
    expected = ImageOps.autocontrast(expected)
    if enhance:
        expected = expected.filter(ImageFilter.MaxFilter(3))
    _, actual = preprocess(digit(), enhance)
    assert actual.tobytes() == expected.tobytes()
