# ControlNet 匿名化与 LivePortrait 表情修复

本目录交付从原始人像到逐图外评的可运行流程。输入原图依次经过 FAN 68 点、二值人脸遮罩、A2 控制图、SD 1.5 Inpainting 与 OpenPose ControlNet，并在生成后应用 LivePortrait 表情修复和眼唇局部覆盖。评价接口同时评分初始匿名图 E0 与最终结果。

主流程采用本项目 full negative 的固定提示词、单组 seed 42、每批 12 个计划样本、DDIM 20 步、CFG 7.5 和 ControlNet 0.8。最终结果保留原图的人脸遮罩外像素。LivePortrait 用原图提取表情，用匿名图提取外观。它在 E0 上计算 R3 与 R1 的全强度残差，并在旧、新眼唇与眉部轮廓的并集内用 R3 局部覆盖，外围羽化。关键点不可靠时回退到 E0，并记录原因。

## 环境与资产

从仓库根目录操作。实跑时用 Python 3.10、PyTorch 2.11.0+cu128 运行生成与 CPU R50，用 Python 3.11、PyTorch 2.13.0+cu130 运行 LivePortrait 与 FER。按设备先安装相应 CUDA 版 PyTorch 和 torchvision，再安装 [生成与身份接口依赖](requirements-generation.txt) 和 [修复与表情接口依赖](requirements-portrait-fer.txt)。不同环境可以分别填入 `config.local.json` 的 `python.generation`、`python.portrait`、`python.identity` 和 `python.expression`，由 `all` 顺序调用。

`config.example.json` 的相对路径以配置文件所在目录为起点。复制该文件为 `config.local.json`，补上本机模型目录和 Python 路径。如果有依赖单独安装在额外目录，可通过 `pythonpath` 按运行环境填写目录列表。

- `inpaint_model` 和 `controlnet_model` 分别使用 SD 1.5 Inpainting 的 `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` 及 OpenPose ControlNet 的 `9ae9f970358db89e211b87c915f9535c6686d5ba`。本地目录需要 FP16 safetensors、配置、scheduler 和 tokenizer。 [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb) · [OpenPose ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/tree/9ae9f970358db89e211b87c915f9535c6686d5ba)
- `liveportrait_source` 指向固定提交的上游源码目录。Git 检出请保留原始文件换行，例如 `git -c core.autocrlf=false clone ...`。 `liveportrait_weights` 指向固定权重树的 `liveportrait/` 目录，保留 `base_models/` 与 `retargeting_models/` 布局。只需 [资产清单](model_assets.json) 列出的 5 个 checkpoint。 [LivePortrait 固定源码](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) · [固定权重树](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait)
- `identity_models` 指向 `buffalo_l` 中的 `det_10g.onnx` 和 `w600k_r50.onnx`，`fer_weights` 指向包含八个固定 FER checkpoint 的目录。示例配置指向本分支已有的 Git LFS 位置，使用时需取回真实权重对象。资产校验也支持改用本地同哈希权重。
- 从原图实时检测 FAN 时，Torch Hub 的 `checkpoints/` 需有 `2DFAN4-11f355bf06.pth.tar` 和 `s3fd-619a316812.pth`。也可在输入清单里提供原尺度 `geometry` 的 NPZ 路径，其中 `raw` 为 `(68, 2)` 的坐标阵列。可用 `source_sha256` 和 `geometry_sha256` 锁定自己的输入。 [face-alignment 上游](https://github.com/1adrianb/face-alignment)

资产均由使用者本地配置。清单记录本次所用 SHA-256。输入图、实验输出与本机配置存放在各自工作目录。

## 从原图运行

```powershell
$dir = 'pipelines/controlnet_liveportrait'
$cfg = "$dir/config.local.json"
$run = "$dir/runs/my-run"
Copy-Item "$dir/config.example.json" $cfg
# 编辑本地配置，并用自己的输入清单替换 input.local.json。
python -m pipelines.controlnet_liveportrait --config $cfg check-assets all
python -m pipelines.controlnet_liveportrait --config $cfg --run $run all --manifest "$dir/input.local.json"
```

输入清单可参考 [manifest.example.json](manifest.example.json)。其中样本 ID 唯一，图像和几何路径可相对于输入清单。可另加 `identity` 字段以备审计。运行也支持按顺序单独执行 `prepare --manifest ...`、`generate`、`repair`、`identity`、`expression` 和 `summarize`，使用同一个 `--run`。重新发出同一条命令会核验已有的结果检查点并续跑。

`prepared/` 保存 512 像素原图、遮罩和控制图，`batches/` 保存 E0，`repaired/` 保存最终图。 `paired_results.csv` 包含所有计划项，`summary.json` 给出两组分母、通过数和配对增减。生成被过滤、预处理失败和评价不可用的样本保留在全计划分母中。

## 评价接口

R50 采用遮罩关联 SCRFD 目标脸、五点 112 对齐、CPU ONNX 与 L2 归一化余弦，认回阈值为 `0.2369057685136795`。FER 使用公开分支现有的固定八分支网络定义和本实验的固定权重。原图的 SCRFD 框四边各扩 10% 后，原图和匿名图都用同一坐标裁剪。FER 的类别一致是两侧 top-1 一致，联合通过同时要求类别一致且 R50 未认回。

对独立的一对 512×512 对齐图，可以在一个可导入两套评价依赖的环境直接执行：

```powershell
python -m pipelines.controlnet_liveportrait --config $cfg evaluate-pair --source source.png --output repaired.png --mask mask.png
```

Python 调用见 [evaluation.py](evaluation.py) 的 `R50Evaluator`、`EightBranchEvaluator` 和 `evaluate_pair`。调用时可用 `from pipelines.controlnet_liveportrait.__main__ import load_config` 读取本地配置。接口返回 R50 余弦、认回判定、匹配目标、FER 七类概率、类别一致和联合通过标记。评价进程独立时，批量用 `identity` 和 `expression` 两个入口。

## 已完成的 30,000 计划项实验

29,678 张实际可修复，32 张回退 E0。初始匿名图与局部覆盖版均有 29,673 张可评价。FER 一致率从 73.22% 升至 76.36%，R50 认回率从 3.22% 升至 4.29%，全计划联合通过率从 70.01% 升至 72.22%。这组统计使用相同的原图固定框和八分支 FER，表情一致由模型预测衡量，身份认回指原图与生成图的同图配对。浮点精度、CUDA 版本与批布局会影响重放像素。

## 发布验证

- 4 张样本以原图和已保存 FAN 坐标走通全部入口，生成了新图、局部覆盖图和两套评价结果。另用单张原图验证了实时 FAN 检测入口。
- 复现了 1 批固定顺序的 12 张 ControlNet 生成图，解码像素与历史结果全部一致。
- 用 4 张历史样本复核了预处理和修复像素，并用修复前后共 8 个结果核对 R50、八分支 FER。12 份预处理产物与 4 张修复图逐像素一致，两种评价分数与历史记录误差在 `1e-5` 内。

以上检查使用本机已有环境和校验通过的权重。30,000 项的数字来自此前的完整运行。
