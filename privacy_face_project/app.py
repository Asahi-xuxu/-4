from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from privacy_face.core import (
    PROJECT_ROOT,
    analyze_image_pair,
    anonymize_image,
    compare_image_pair,
    evaluate_emotion_directory,
    evaluate_identity_directory,
    load_image,
    save_image,
)

from privacy_face.config import path as configured_path


DEFAULT_IMAGE = PROJECT_ROOT / "assets" / "smiling_sample.jpg"
OUTPUT_ROOT = configured_path("outputs", "outputs")
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
GAN_VENV = PROJECT_ROOT / ".venv-gan"
GAN_RUNTIME = (
    Path(tempfile.gettempdir()) / "privacy_face_gan_runtime"
)
GAN_CHECKPOINT = (
    PROJECT_ROOT / ".models" / "GANonymization" / "GANonymization_25.ckpt"
)


def _gan_python() -> Path:
    configured = os.environ.get("PRIVACY_FACE_GAN_PYTHON")
    if configured:
        executable = Path(configured).expanduser().resolve()
        executable.parent.mkdir(parents=True, exist_ok=True)
        try:
            str(executable).encode("ascii")
            return executable
        except UnicodeEncodeError:
            runtime_link = (
                Path(tempfile.gettempdir())
                / "privacy_face_gan_portable_runtime"
            )
            if not runtime_link.exists():
                subprocess.run(
                    [
                        "cmd.exe",
                        "/c",
                        "mklink",
                        "/J",
                        str(runtime_link),
                        str(executable.parent),
                    ],
                    capture_output=True,
                    check=True,
                )
            return runtime_link / executable.name

    if not GAN_RUNTIME.exists() and GAN_VENV.exists():
        subprocess.run(
            [
                "cmd.exe",
                "/c",
                "mklink",
                "/J",
                str(GAN_RUNTIME),
                str(GAN_VENV),
            ],
            capture_output=True,
            check=True,
        )
    return GAN_RUNTIME / "Scripts" / "python.exe"


def _comparison_canvas(original: np.ndarray, anonymized: np.ndarray) -> np.ndarray:
    original = load_image(original)
    anonymized = load_image(anonymized)
    if anonymized.shape != original.shape:
        anonymized = cv2.resize(
            anonymized,
            (original.shape[1], original.shape[0]),
        )
    target_width = max(original.shape[1], anonymized.shape[1])
    header_height = 42
    blank = np.full((original.shape[0], target_width, 3), 255, np.uint8)
    left = blank.copy()
    right = blank.copy()
    left[:, : original.shape[1]] = original
    right[:, : anonymized.shape[1]] = anonymized
    canvas = np.hstack([left, right])
    titled = np.full(
        (canvas.shape[0] + header_height, canvas.shape[1], 3),
        255,
        np.uint8,
    )
    titled[header_height:] = canvas
    cv2.putText(
        titled,
        "Original",
        (18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (32, 32, 32),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        titled,
        "Anonymized",
        (target_width + 18, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (32, 32, 32),
        2,
        cv2.LINE_AA,
    )
    return titled


def run_demo(
    image: np.ndarray | None,
    method: str,
    strength: int,
    include_models: bool,
):
    if image is None:
        raise gr.Error("请先上传一张包含清晰正脸的照片。")
    try:
        result = analyze_image_pair(
            image=image,
            method=method,
            strength=int(strength),
            identity_model="ArcFace",
            include_models=bool(include_models),
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    original = load_image(image)
    anonymized = result["anonymized_image"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = OUTPUT_ROOT / f"{stamp}_{method}.jpg"
    save_image(anonymized, output_path)

    public_result = {
        key: value
        for key, value in result.items()
        if key != "anonymized_image"
    }
    public_result["output_path"] = str(output_path)
    if include_models:
        public_result["summary"] = (
            f"身份相似度 {result['identity']['similarity']:.3f}；"
            f"原图表情 {result['emotion']['original']['label']}，"
            f"匿名图表情 {result['emotion']['anonymized']['label']}；"
            f"预测{'一致' if result['emotion']['consistent'] else '不一致'}。"
        )
    else:
        public_result["summary"] = (
            f"检测到 {len(result['faces'])} 张人脸，匿名化结果已保存。"
        )
    return (
        anonymized,
        _comparison_canvas(original, anonymized),
        public_result,
        public_result["summary"],
    )


def run_anonymize_only(
    image: np.ndarray | None,
    method: str,
    strength: int,
):
    if image is None:
        raise gr.Error("请先上传图片。")
    try:
        anonymized, boxes = anonymize_image(image, method, int(strength))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return anonymized, {
        "faces": [
            {
                "x": box.x,
                "y": box.y,
                "width": box.width,
                "height": box.height,
            }
            for box in boxes
        ],
        "method": method,
        "strength": int(strength),
    }


def run_gan_demo(image: np.ndarray | None, include_models: bool):
    if image is None:
        raise gr.Error("请先上传图片。")
    gan_python = _gan_python()
    if not gan_python.exists():
        raise gr.Error("GAN 专用 Python 环境尚未安装。")
    if not GAN_CHECKPOINT.exists():
        raise gr.Error("GANonymization 预训练模型尚未下载。")
    size_mb = GAN_CHECKPOINT.stat().st_size / 1024**2
    if size_mb < 600:
        raise gr.Error(
            f"预训练模型尚未下载完整，当前 {size_mb:.1f} MB / 约 687 MB。"
        )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    input_path = save_image(image, OUTPUT_ROOT / f"gan_input_{stamp}.jpg")
    output_path = OUTPUT_ROOT / f"gan_{stamp}.jpg"
    command = [
        str(gan_python),
        str(PROJECT_ROOT / "gan_backend.py"),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--model",
        str(GAN_CHECKPOINT),
        "--device",
        "cpu",
    ]
    environment = {
        **os.environ,
        "MPLCONFIGDIR": str(PROJECT_ROOT / ".models" / "matplotlib"),
        "PYTHONIOENCODING": "utf-8",
    }
    try:
        process = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise gr.Error("GAN 推理超过 10 分钟，已停止等待。") from exc
    if process.returncode != 0 or not output_path.exists():
        detail = (process.stderr or process.stdout)[-2000:]
        raise gr.Error(f"GAN 推理失败：\n{detail}")

    anonymized = load_image(output_path)
    original = load_image(image)
    public_result: dict = {
        "backend": "GANonymization",
        "output_path": str(output_path),
    }
    json_start = process.stdout.rfind("{")
    if json_start >= 0:
        try:
            public_result.update(json.loads(process.stdout[json_start:]))
        except json.JSONDecodeError:
            pass
    if include_models:
        try:
            public_result.update(compare_image_pair(original, anonymized))
        except Exception as exc:
            public_result["metric_error"] = str(exc)
    summary = "GANonymization 匿名图已生成。"
    if "identity" in public_result:
        summary += (
            f" 身份相似度 {public_result['identity']['similarity']:.3f}；"
            f"原图表情 {public_result['emotion']['original']['label']}，"
            f"匿名图表情 {public_result['emotion']['anonymized']['label']}。"
        )
    return (
        anonymized,
        _comparison_canvas(original, anonymized),
        public_result,
        summary,
    )


def run_identity_evaluation(
    reference_root: str,
    original_test_root: str,
    anonymized_test_root: str,
    method: str,
    strength: int,
    limit: int,
):
    if not reference_root or not original_test_root:
        raise gr.Error("请填写参考集和原始测试集目录。")
    if not anonymized_test_root:
        anonymized_test_root = original_test_root
    try:
        result = evaluate_identity_directory(
            reference_root=reference_root,
            original_test_root=original_test_root,
            anonymized_test_root=anonymized_test_root,
            method=method,
            strength=int(strength),
            limit=int(limit),
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    report_path = OUTPUT_ROOT / "identity_metrics.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["report_path"] = str(report_path)
    return result


def run_emotion_evaluation(
    original_root: str,
    anonymized_root: str,
    method: str,
    strength: int,
    limit: int,
):
    if not original_root:
        raise gr.Error("请填写原始表情图片目录。")
    if not anonymized_root:
        anonymized_root = original_root
    try:
        result = evaluate_emotion_directory(
            original_root=original_root,
            anonymized_root=anonymized_root,
            method=method,
            strength=int(strength),
            limit=int(limit),
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    report_path = OUTPUT_ROOT / "emotion_metrics.json"
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["report_path"] = str(report_path)
    return result


with gr.Blocks(title="隐私保护人脸表情识别") as demo:
    gr.Markdown(
        """
        # 隐私保护人脸表情识别

        本地运行的身份匿名化与表情保留联合演示。上传图片后，系统会检测人脸、
        生成匿名图，并比较匿名化前后的身份嵌入相似度和表情预测。

        **隐私评价**：身份相似度越低越好。  
        **效用评价**：表情预测越一致、置信度变化越小越好。
        """
    )

    with gr.Tab("单图演示"):
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    value=str(DEFAULT_IMAGE),
                    type="numpy",
                    label="原始图片",
                )
                method = gr.Radio(
                    choices=["mosaic", "blur", "solid", "bilateral"],
                    value="mosaic",
                    label="匿名化方法",
                    info="bilateral 保留细节更多，但隐私保护更弱。",
                )
                strength = gr.Slider(
                    minimum=3,
                    maximum=40,
                    value=18,
                    step=1,
                    label="匿名化强度",
                )
                include_models = gr.Checkbox(
                    value=True,
                    label="加载深度模型并计算身份/表情指标（首次较慢）",
                )
                run_button = gr.Button(
                    "生成匿名图并评价",
                    variant="primary",
                )
            with gr.Column(scale=2):
                output_image = gr.Image(
                    type="numpy",
                    label="匿名化结果",
                )
                comparison = gr.Image(
                    type="numpy",
                    label="匿名化前后对比",
                )
        summary = gr.Markdown("等待分析。")
        metrics = gr.JSON(label="评价指标")
        run_button.click(
            fn=run_demo,
            inputs=[input_image, method, strength, include_models],
            outputs=[output_image, comparison, metrics, summary],
        )

    with gr.Tab("仅匿名化"):
        with gr.Row():
            anonymous_input = gr.Image(
                value=str(DEFAULT_IMAGE),
                type="numpy",
                label="输入图片",
            )
            anonymous_output = gr.Image(
                type="numpy",
                label="匿名化图片",
            )
        anonymous_method = gr.Radio(
            choices=["mosaic", "blur", "solid", "bilateral"],
            value="mosaic",
            label="匿名化方法",
        )
        anonymous_strength = gr.Slider(
            minimum=3,
            maximum=40,
            value=18,
            step=1,
            label="匿名化强度",
        )
        anonymize_button = gr.Button("生成匿名图", variant="primary")
        face_metadata = gr.JSON(label="检测结果")
        anonymize_button.click(
            fn=run_anonymize_only,
            inputs=[anonymous_input, anonymous_method, anonymous_strength],
            outputs=[anonymous_output, face_metadata],
        )

    with gr.Tab("GAN 高保真匿名化"):
        gr.Markdown(
            """
            使用 GANonymization 官方预训练模型，根据 478 个面部关键点生成
            新的匿名人脸。该后端需要完整下载约 687 MB 模型，并在专用的
            `.venv-gan` 环境中运行，首次生成会明显慢于马赛克基线。
            """
        )
        with gr.Row():
            gan_input = gr.Image(
                value=str(DEFAULT_IMAGE),
                type="numpy",
                label="原始人脸",
            )
            gan_output = gr.Image(
                type="numpy",
                label="GAN 匿名化结果",
            )
        gan_include_metrics = gr.Checkbox(
            value=True,
            label="同时计算身份相似度和表情一致性",
        )
        gan_button = gr.Button("使用 GAN 生成匿名人脸", variant="primary")
        gan_comparison = gr.Image(
            type="numpy",
            label="匿名化前后对比",
        )
        gan_summary = gr.Markdown("等待 GAN 推理。")
        gan_metrics = gr.JSON(label="GAN 评价指标")
        gan_button.click(
            fn=run_gan_demo,
            inputs=[gan_input, gan_include_metrics],
            outputs=[gan_output, gan_comparison, gan_metrics, gan_summary],
        )

    with gr.Tab("批量身份评价"):
        gr.Markdown(
            """
            目录格式：`参考集/<人物ID>/*.jpg` 与
            `测试集/<人物ID>/*.jpg`。测试目录必须按人物划分。
            如果匿名图目录没有对应文件，系统会自动对测试图执行匿名化。
            """
        )
        reference_root = gr.Textbox(
            label="参考集目录",
            placeholder=r"E:\data\pins\train",
        )
        original_test_root = gr.Textbox(
            label="原始测试集目录",
            placeholder=r"E:\data\pins\test",
        )
        anonymized_test_root = gr.Textbox(
            label="匿名图测试目录（可留空）",
            placeholder=r"E:\data\pins_anonymized\test",
        )
        with gr.Row():
            identity_method = gr.Dropdown(
                choices=["mosaic", "blur", "solid", "bilateral"],
                value="mosaic",
                label="自动匿名化方法",
            )
            identity_strength = gr.Slider(
                minimum=3,
                maximum=40,
                value=18,
                step=1,
                label="匿名化强度",
            )
            identity_limit = gr.Number(
                value=20,
                precision=0,
                label="最多处理张数",
            )
        identity_button = gr.Button("开始身份评价", variant="primary")
        identity_result = gr.JSON(label="身份评价结果")
        identity_button.click(
            fn=run_identity_evaluation,
            inputs=[
                reference_root,
                original_test_root,
                anonymized_test_root,
                identity_method,
                identity_strength,
                identity_limit,
            ],
            outputs=identity_result,
        )

    with gr.Tab("批量表情评价"):
        gr.Markdown(
            """
            原始目录和匿名目录使用相同的相对文件名。系统会对同一人脸区域
            分别预测表情，并计算一致率和概率差。目录名可同时作为标签使用。
            """
        )
        emotion_original_root = gr.Textbox(
            label="原始表情图片目录",
            placeholder=r"E:\data\fer2013\test",
        )
        emotion_anonymized_root = gr.Textbox(
            label="匿名表情图片目录（可留空）",
            placeholder=r"E:\data\fer2013_anonymized\test",
        )
        with gr.Row():
            emotion_method = gr.Dropdown(
                choices=["mosaic", "blur", "solid", "bilateral"],
                value="mosaic",
                label="自动匿名化方法",
            )
            emotion_strength = gr.Slider(
                minimum=3,
                maximum=40,
                value=18,
                step=1,
                label="匿名化强度",
            )
            emotion_limit = gr.Number(
                value=50,
                precision=0,
                label="最多处理张数",
            )
        emotion_button = gr.Button("开始表情评价", variant="primary")
        emotion_result = gr.JSON(label="表情评价结果")
        emotion_button.click(
            fn=run_emotion_evaluation,
            inputs=[
                emotion_original_root,
                emotion_anonymized_root,
                emotion_method,
                emotion_strength,
                emotion_limit,
            ],
            outputs=emotion_result,
        )

    with gr.Tab("部署说明"):
        gr.Markdown(
            f"""
            ### 当前部署

            - 项目目录：`{PROJECT_ROOT}`
            - 模型缓存：`{PROJECT_ROOT / ".models" / "deepface"}`
            - 输出目录：`{OUTPUT_ROOT}`
            - 匿名化基线：OpenCV 马赛克、高斯模糊、遮挡与双边纹理抑制
            - 身份模型：DeepFace ArcFace
            - 表情模型：FER2013 八分支融合（配置见 config.json 的 emotion）
            - 高保真模型源码：`{PROJECT_ROOT / "vendor" / "GANonymization"}`

            当前页面完全在本地运行，不上传图片。首次使用 ArcFace 可能联网下载；
            八分支表情权重随仓库通过 Git LFS 获取，运行时不自动下载。

            **研究限制**：马赛克和模糊是隐私基线，不是最终的高保真匿名化方法。
            GANonymization 需要独立的 Python 3.8 环境和预训练模型，待基础流程
            验证后再启用。
            """
        )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        show_error=True,
        theme=gr.themes.Soft(),
    )
