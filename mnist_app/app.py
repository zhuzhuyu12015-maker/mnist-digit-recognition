"""运行：python -m mnist_app.app（Gradio 5）。"""
import logging

import gradio as gr
from PIL import Image

from .inference import predict


def blank_canvas():
    image = Image.new("RGB", (280, 280), "white")
    return {"background": image, "layers": [], "composite": image.copy()}


def recognize(value, enhance):
    try:
        digit, probabilities, preview = predict(value, enhance)
        return digit, probabilities, preview, "识别完成。切换笔画增强后，请再次点击识别以比较结果。"
    except ValueError as exc:
        return "", None, None, str(exc)
    except Exception:
        logging.exception("数字识别失败")
        return "", None, None, "识别失败，请查看终端日志，检查模型文件和输入图片。"


def clear():
    return blank_canvas(), "", None, None, "已清空，请书写一个数字。"


def build_app():
    with gr.Blocks(title="手写数字识别") as app:
        gr.Markdown("# 手写数字识别\n请用鼠标书写一个 0—9 的数字，再点击“识别”。")
        with gr.Row():
            with gr.Column():
                board = gr.Sketchpad(
                    value=blank_canvas, label="手写画板（白底黑字）", type="pil",
                    image_mode="RGBA", canvas_size=(280, 280), height=360,
                    brush=gr.Brush(colors=["#000000"], color_mode="fixed", default_size=12),
                    layers=False, transforms=(), format="png",
                )
                enhance = gr.Checkbox(value=True, label="笔画增强（加粗笔画）")
                with gr.Row():
                    submit = gr.Button("识别", variant="primary")
                    reset = gr.Button("清空")
            with gr.Column():
                digit = gr.Textbox(label="预测数字", interactive=False)
                probabilities = gr.Label(label="0—9 全部类别概率", num_top_classes=10)
                preview = gr.Image(label="28×28 预处理预览", type="pil", interactive=False,
                                   height=200, format="png")
        status = gr.Textbox(value="请先书写一个数字。", label="提示", interactive=False)
        submit.click(recognize, [board, enhance], [digit, probabilities, preview, status], api_name="recognize")
        reset.click(clear, outputs=[board, digit, probabilities, preview, status])
    return app


def main():
    import argparse
    parser = argparse.ArgumentParser(description="本地手写数字识别")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app().launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=False)

if __name__ == "__main__":
    main()
