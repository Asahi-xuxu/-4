# 隐私人脸匿名化模型

更新日期：2026-12-13

## 1. 模型说明

本项目交付的是隐私人脸匿名化流程，不是单一生成器 checkpoint。最终流程由：

```text
RetinaFace 检测
→ 对齐与必要扩边
→ GANonymization 清晰匿名生成
→ PSFRGAN 二次增强
→ 多候选生成
→ 表情感知候选重排
→ 身份安全门控
→ EOT 身份 cloak
```

组员的 FER 和身份模型保持冻结，只用于匿名化候选筛选和最终评价。

## GitHub Release 下载

完整的匿名化模型文件夹已上传为 Release 资源：

<https://github.com/Asahi-xuxu/-4/releases/download/anonymization-model-v1.0.0/anonymization_model_bundle_20261213.zip>

| 项目 | 内容 |
|---|---|
| 文件名 | `anonymization_model_bundle_20261213.zip` |
| 大小 | 761,797,617 B |
| SHA-256 | `737435A8D38455FE8CD8A3C4DCBDC51B076AE1FDFFCDB29D0DDC49BA29B3382F` |

下载并解压后，可得到 `anonymization_model_bundle_20261213/` 文件夹。

## 2. 匿名化核心模型

| 模型 | 文件 | 大小 | 作用 |
|---|---|---:|---|
| GANonymization 25轮 | `GANonymization_25.ckpt` | 687,127,579 B | 清晰匿名人脸生成 |
| PSFRGAN | `psfrgan_nchw_fp32.onnx` | 26,298,729 B | 人脸结构增强 |
| RetinaFace | `retinaface.pth` | 118,129,936 B | 人脸检测与预处理 |

模型总大小约 832.6 MB。

模型文件建议通过 GitHub Release 或 Git LFS 分发，不建议直接提交到普通 Git。

## 3. 交付内容

匿名化模型文件夹：

```text
anonymization_model_bundle_20261213/
├── README.md
├── SHA256SUMS.txt
├── models/
│   ├── GANonymization_25.ckpt
│   ├── psfrgan_nchw_fp32.onnx
│   └── retinaface.pth
├── code/
│   ├── privacy_face_project/
│   └── final_pipeline/
├── configs/
│   └── config.json
└── docs/
    ├── MODEL_MANIFEST.csv
    └── THIRD_PARTY_NOTICES.md
```

## 4. 匿名化代码

最终匿名化侧代码包括：

- `generate_clear_variants.py`：扩边、旋转和 dropout 候选生成；
- `select_clear_variants.py`：清晰度和隐私候选选择；
- `rerank_fer_candidates.py`：冻结 FER 的表情感知重排；
- `optimize_identity_cloak.py`：EOT 身份 cloak；
- `apply_psfrgan.py`：PSFRGAN 增强；
- `run_privacy_face_latest_batch.py`：批量匿名化；
- `make_final_clear_samples.py`：样图生成。

## 5. 最终 Pins 评价

测试集：Pins，105 类，1,049 张。

| 指标 | 结果 |
|---|---:|
| 输出覆盖 | 1,049/1,049 |
| 平均清晰度比 | 3.705 |
| 中位清晰度比 | 2.647 |
| Pins 105类身份判回 | 0/1,049 |
| DeepFace 同身份接受 | 0/1,049 |
| DeepFace Rank-1 | 1.53% |
| 旧 4+4 使用量 | 0 |

在 PNG、JPEG95/90/75/50、缩放75/50、±2°旋转和模糊下：

```text
Pins 身份判回 = 0
DeepFace 相同身份接受 = 0
SFace 相同身份接受 = 0
```

38 张 cloak 目标的八分支 FER：

| 指标 | cloak 前 | cloak 后 |
|---|---:|---:|
| 相对原图一致率 | 63.16% | 63.16% |
| 非高兴类别一致率 | 38.89% | 38.89% |
| 概率 L1 | 0.5067 | 0.4875 |
| cloak 前后彼此一致率 | — | 97.37% |

## 6. CelebA-HQ 评价

测试集：固定 1,000 张 CelebA-HQ。

| 指标 | 原最终版 | FER 感知终版 |
|---|---:|---:|
| 八分支总体 ECR | 75.30% | 86.20% |
| 非高兴 ECR | 54.15% | 74.67% |
| Macro ECR | 35.19% | 55.22% |
| 平均清晰度比 | 1.780 | 2.060 |
| 中位清晰度比 | 1.126 | 1.339 |
| DeepFace 同身份接受 | 3/1,000 | 1/1,000 |
| SFace 同身份接受 | 0 | 0 |

分类别 ECR：

| 类别 | ECR |
|---|---:|
| angry | 31.58% |
| fear | 18.18% |
| happy | 95.94% |
| sad | 49.15% |
| surprise | 50.00% |
| neutral | 86.47% |

## 7. 外部模型依赖

“只交付匿名化部分”的模型包不包含组员的评价权重：

- FER2013 八分支；
- ResNet-18 FER；
- Pins 身份模型 `model.joblib`；
- ArcFace buffalo_l；
- DeepFace ArcFace；
- SFace。

因此：

- GAN 生成、PSFRGAN 增强和 RetinaFace 预处理可独立使用；
- 完整候选门控和身份 cloak 需要另外提供组员模型；
- 论文中的最终身份和表情结果不能只依赖匿名化权重复现。

## 8. 下载与放置

建议在 GitHub Releases 上传：

```text
anonymization-models-v1.zip
```

下载后放置：

```text
anonymization_model_bundle_20261213/
└── models/
    ├── GANonymization_25.ckpt
    ├── psfrgan_nchw_fp32.onnx
    └── retinaface.pth
```

完整文件校验值见：

```text
anonymization_model_bundle_20261213/SHA256SUMS.txt
```

## 9. 运行环境

建议：

- Windows 10/11；
- Python 3.12；
- 与本机 CUDA 匹配的 PyTorch；
- 建议显存不少于 8 GB。

安装：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r code\privacy_face_project\requirements-gan.txt
```

## 10. 限制

- 最终系统是分阶段研究代码，不是单命令生产应用；
- 当前没有由本组完全从零训练的单一匿名化权重；
- 身份 cloak 是白盒模型下的受限扰动，不保证对未知识别器、重拍或主动反匿名化系统有效；
- 数据集和生成图片可能受原始许可与隐私要求限制，不应随公开仓库直接分发；
- 最新八分支 FER 与 ResNet-18 FER 存在明显跨模型差异，报告必须同时披露。
