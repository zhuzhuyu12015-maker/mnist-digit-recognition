# MNIST Digit Recognition

[English](README.md)

基于 PyTorch Examples MNIST 的学习项目，提供统一推理、中文 Gradio 网页、API 客户端、评估成果与测试。本项目不宣称提出新的 CNN 架构。

![网页效果展示](docs/screenshots/demo.png)

## 功能与 Gradio 演示

- 训练、评估上游 CNN，查看第一层激活图。
- 通过 CLI 或网页识别白底黑字的单个数字。
- 展示十类概率及 28×28 预处理图，支持笔画增强和清空画板。
- Python 客户端调用 `/recognize`，四个输出为数字、概率、预览、状态。

已验证本地 HTTP 启动和 API 推理。鼠标绘制和浏览器按钮交互尚未验证。

## 模型与预处理

```text
[N,1,28,28] → Conv(1,32,3) → ReLU → Conv(32,64,3) → ReLU
→ MaxPool(2) → Dropout(0.25) → Flatten(9216)
→ Linear(9216,128) → ReLU → Dropout(0.5) → Linear(128,10)
→ LogSoftmax → [N,10]
```

输出为对数概率，推理使用 exp()。训练、评估和推理共用标准化 `(x - 0.1307) / 0.3081`。自定义图片先透明合成到白底、灰度化、反色、阈值40裁剪、等比例缩至20×20并居中到28×28，可选3×3最大值滤波加粗。拒绝空白、非法输入，尺寸限制为1–4096像素。CPU推理使用 eval()、inference_mode() 和模型缓存。

## 实际评估

未修改的现有权重在 **MNIST 标准测试集上的准确率为98.90%**：10,000张中正确9,890、错误110。[metrics.json](results/metrics.json) 包含逐类precision、recall、F1、环境和权重SHA256。

![Confusion matrix](results/confusion_matrix.png)

![Misclassified examples](results/wrong_predictions.png)

![First-layer feature maps](results/cnn_features.png)

## 安装与环境

Python 3.11.18; PyTorch 2.11.0+cu128; torchvision 0.26.0+cu128; Gradio 5.50.0; gradio-client 1.14.0; NumPy 2.4.6; Pillow 11.3.0; Matplotlib 3.11.2; scikit-learn 1.9.1; pytest 9.2.0.

```bash
python -m venv .venv
.venv\Scripts\activate.bat
# Windows CMD 激活后安装：
python -m pip install --dry-run -r requirements-dev.txt
python -m pip install -r requirements-dev.txt
```

从项目根目录使用目标环境中的Python运行。已有PyTorch/CUDA环境应先检查安装计划，避免升级核心库。CUDA构建应选择对应的PyTorch官方安装源；CPU推理不要求GPU。尚未验证全新环境安装和 GPU 训练。

新用户先准备 MNIST 数据（首次下载需要联网）：

```cmd
python -c "from torchvision.datasets import MNIST; MNIST('data', train=True, download=True); MNIST('data', train=False, download=True)"
```

数据目录应包含 `MNIST/raw/`。已有数据可通过 `--data-dir 路径` 只读使用，无需复制。权重获取方式见[模型说明](models/README.md)：使用随项目提供的 `models/mnist_cnn.pt`（如有），从原学习项目复制兼容权重，或自行训练。本项目未提供公开权重下载地址。

## 命令行、网页与Python API

```bash
python -m mnist_app.predict examples/images/sample_digit.png
python -m mnist_app.predict examples/images/sample_digit.png --no-enhance
python -m mnist_app.app --port 7860
# In another terminal, from the project root:
python examples/api_client.py examples/images/sample_digit.png --url http://127.0.0.1:7860
python examples/api_client.py examples/images/sample_digit.png --url http://127.0.0.1:7860 --no-enhance
```

默认仅监听127.0.0.1，关闭公网分享。选择空闲端口，客户端使用相同URL，Ctrl+C停止。示例图片真实标签未经确认，预测结果不是标签。已有记录表明，增强开/关时CLI和API的概率均一致。

## 训练、评估与测试

```bash
python -m mnist_app.train --help
python -m mnist_app.train --save-model
python -m mnist_app.evaluate --data-dir data
python -m mnist_app.visualize --data-dir data --index 0
python -m pytest -q -p no:cacheprovider
```

训练缺少数据时下载到项目data目录。评估和可视化不下载、不修改数据，--data-dir指定已有MNIST根目录。两者支持无界面保存图片及--weights/--output-dir，评估生成metrics.json。训练集打乱，测试集有序，支持CPU/CUDA，采用Adadelta与StepLR。默认14轮、batch size 64、lr 1.0、gamma 0.7、seed 1仅是上游默认值，**不是当前权重已经核实的历史训练配置**。`--save-model` 默认保存为 `models/mnist_cnn_trained.pt`，保留已有的 `models/mnist_cnn.pt`。输出已存在时必须显式传入 `--overwrite`，训练前会建立所需父目录。`--dry-run` 只运行一个训练批次及一个验证批次后退出，即使同时指定 `--save-model` 也不保存权重。

```cmd
python -m mnist_app.train --dry-run --save-model --data-dir data
python -m mnist_app.predict examples/images/sample_digit.png --weights models/mnist_cnn_trained.pt
python -m mnist_app.evaluate --data-dir data --weights models/mnist_cnn_trained.pt --output-dir results/trained
```

评估的 `weights_file` 使用正斜线分隔的项目相对路径；项目外的权重记录绝对路径。

单元测试使用合成图片、不加载权重；集成测试有意依赖项目权重和示例图片，在CPU运行且不访问网络。缺失权重会报错，不跳过测试。少量真实数据的前向/反向训练检查独立于完整训练，本次未执行完整重训或GPU训练。

## 目录

```text
mnist_app/       model.py, train.py, inference.py, predict.py,
                 app.py, evaluate.py, visualize.py, common.py
examples/       api_client.py, images/sample_digit.png
models/         mnist_cnn.pt, mnist_cnn_trained.pt (after training), README.md
results/        metrics.json, api_validation.json, three PNG figures
tests/          test_preprocess.py, test_inference.py
data/           local MNIST data (ignored)
```

## 局限性

MNIST指标不代表任意手写、照片、多数字或反色背景的效果。加粗可能改变形状，概率不是正确性保证，第一层激活不是完整解释。替换权重后需重启应用以刷新缓存。

## 来源与许可证

[PyTorch Examples MNIST](https://github.com/pytorch/examples/tree/main/mnist) 提供Net架构和基础训练逻辑。本项目扩展包结构、统一预处理/推理、CLI、中文网页、API示例、评估元数据、图片及测试。当前权重实际历史训练配置未知。完整上游BSD 3-Clause版权声明与条款保留在[LICENSE](LICENSE)。
