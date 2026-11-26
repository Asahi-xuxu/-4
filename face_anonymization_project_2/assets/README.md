# 外部资源与复跑准备

`RESOURCE_MANIFEST.csv` 记录原实验中已有的模型/几何资源及应恢复的路径和字节大小。它不是下载脚本，也不包含训练得到的 runs 检查点。所有路径相对于项目根目录。

## 数据

`methods/CelebA-HQ/` 已保留 `manifest.csv`、`dataset_info.json`、`identity_split.csv` 和 `identity_split.json`，不含 `images/` 与 `downloads/`。可从原实验复制 `images/`，或在授权使用数据的前提下按方法二原运行说明重新准备数据；保留现有身份划分。

## 权重和几何资产

| 资源 | 恢复位置/依据 |
|---|---|
| GANonymization 第 25 轮模型 | `methods/GANonymization/checkpoints/GANonymization_25.ckpt`；下载来源与 SHA-256 见方法二原运行说明 |
| 头部分割权重 | `methods/GANonymization/checkpoints/head_segmentation.ckpt`；同上 |
| RetinaFace | `methods/GANonymization/checkpoints/.deepface/weights/retinaface.h5`；同上 |
| SCRFD、ArcFace、AdaFace、POSTER | `methods/GANonymization/evaluation/models/`；来源、路径与校验值见方法二 evaluation/README.md |
| 3DDFA_V2 权重及 BFM 等几何文件 | 按清单放回 `methods/GANonymization-1/assets/3DDFA_V2/`；参考该源码快照 readme.md 和原实验，不包含编译产生的扩展 |
| 本地训练检查点和完整配对图 | 从原实验的 `GANonymization-1/runs/`、基线 `delivery/` 及 `head_segmentation_run/delivery/` 恢复，或按原脚本重新生成 |

不凭空补写缺失的网盘链接。上游来源沿用原实验记录，整理时未联网验证这些资源的可下载状态。EMOCA/FLAME 官方资源仍未具备；方法三报告的是 3DDFA_V2 实验。

## Python 环境

原实验主要使用 Python 3.11，并复用了本机 PyTorch/CUDA 环境。新电脑应重新建立 `methods/GANonymization/.venv/`，参考两份 requirements、`outputs/environment-lock.txt` 和原文档安装依赖。原 requirements 为实验记录，不是经过新电脑安装验证的完整锁定环境。

评估脚本还会引用 `evaluation/vendor` 和 `evaluation/vendor_cuda`。这些第三方安装目录未打包；依赖需重新安装。GPU 评估原文档使用 `onnxruntime-gpu==1.23.2`；方法三另需 `onnx2torch==1.5.15`。头部分割依赖见原运行说明。3DDFA_V2 的本地 NumPy 兼容修改已随源码保留；本地编译二进制不跨电脑复制。

补齐资源后，从各方法目录按其原 README 执行。本次整理没有执行这些高成本实验。
