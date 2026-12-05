# 表情识别模块技术交接

## 交接模型

ResNet-18 七分类，使用冻结内部划分训练的余弦学习率候选，随机种子 42，第 6 轮。内部验证准确率 64.43%，宏平均 F1 60.72%，加权 F1 64.29%。选择依据是两个余弦候选中宏平均 F1 较高。种子 43 的准确率略高（64.60%），宏平均 F1 为 59.97%。这些成绩均来自同一内部验证集。

best.pt 是可直接加载的权重，best.pt.sha256 可用于交付校验。config.json、validation_metrics.json 和 validation_class_metrics.csv 分别记录训练配置、验证指标和七类明细。推理代码从原项目的配对入口移植，运行时无需训练数据、原项目或 ImageNet 权重下载。

## Windows PowerShell 运行

从本目录运行。建议使用 Python 3.13。在新虚拟环境中安装依赖；已有匹配环境时可直接运行脚本。以下为 CPU 安装方式。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install Pillow==13.0.0
.\.venv\Scripts\python.exe evaluate_pairs.py --csv smoke_fixture/pairs.csv --out local_smoke --device cpu
```

如需 CUDA，安装 PyTorch 时改用官方 cu128 索引 `https://download.pytorch.org/whl/cu128`，并将运行参数改为 `--device cuda`。本机也可使用原项目虚拟环境的 Python。每次运行用一个新的输出目录，脚本会拒绝覆盖旧结果。

正式数据请将命令中的 CSV 路径替换为联合提交的 pairs.csv。需要从统一根目录解析相对路径时加 `--image-root <目录>`。默认权重为本目录 best.pt，可用 `--checkpoint <文件>` 指定。正式联合评价应锁定同一权重与相同的人脸裁剪协议。

## 输入规格

- CSV 为 UTF-8（可带 BOM），必须包含 `pair_id,original_path,anonymized_path`。每条记录一一对应，pair_id 非空且唯一，作为文本保留前导零。
- 支持绝对路径。相对路径默认以 CSV 所在目录解析，指定 --image-root 后以该目录解析。
- 两侧应由上游提供已裁剪的单张人脸，保持尺度和裁剪方式一致。模块会灰度化、缩放到 112×112、复制三通道并按 ImageNet 参数归一化。没有自动检测或对齐人脸。建议事先校验图片方向，避免使用依靠 EXIF 方向才能正确显示的人脸图。
- 缺失列、空表、重复 ID、空路径和不可读图片会导致报错。一致率按完整输入批次计算。

## 输出规格

- expression_pairs.csv 每对一行，包含 pair_id、original_expression、anonymized_expression、original_confidence、anonymized_confidence、expression_consistent。置信度为相应预测的最大 Softmax 值，范围 0 至 1。一致标记为 0 或 1。可按原始文本 pair_id 与身份组输出合并。
- expression_summary.json 提供 pairs、consistent、expression_consistency_rate。一致率等于预测标签相同的对数除以全部对数。
- 类别顺序为 angry、disgust、fear、happy、sad、surprise、neutral。两侧同时预测错误也会计入一致，正式汇报须结合样例和识别可靠性解读。

## 合成冒烟样例

smoke_fixture 是程序绘制的合成图。0001 复用同一张图，0002 使用同图的亮度变体。它们没有经过匿名化算法处理。smoke_result 是随包附带的实跑样例，不用于模型性能或隐私保护评价。

来源与披露。本模块沿用 FER-2013 课程实验和 torchvision 的 ImageNet 预训练 ResNet-18。交付推理程序复用既有项目实现，由 OpenAI Codex 协助整理、验证和编写说明。
