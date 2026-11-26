# 人脸匿名化：三种方法整理

本目录是用于代码仓库交付的精简版本，包含方案、源码、配置和已有实验报告。原始数据集、虚拟环境、模型权重、训练缓存和全量生成图片另行保存。

| 方法 | 位置 | 当前状态 |
|---|---|---|
| 身份去相关表情几何 + ControlNet / Stable Diffusion | [方法一](methods/Face%20Anonymization-ControlNet+StableDiffusion/README.md) | 仅方案设计，尚未运行，无实验结果 |
| GANonymization 预训练基线 | [方法二](methods/GANonymization/README.md) | 已有推理与评估记录，包含 B0/B1 对照 |
| 三维点图 + 身份条件 GAN | [方法三](methods/GANonymization-1/README.md) | 已有 M1–M4 实验；实际采用 3DDFA_V2，EMOCA/FLAME 官方版未完成 |

## 目录

```text
face_anonymization_project_2/
├── README.md
├── GITHUB_UPLOAD.md             # 如何加入同学的仓库
├── SOURCES.md                   # 上游代码及版本
├── .gitignore
├── assets/                      # 外部资源清单及恢复说明
└── methods/
    ├── Face Anonymization-ControlNet+StableDiffusion/  # 方案文档
    ├── GANonymization/          # 基线源码、配置、评估和上游源码
    ├── GANonymization-1/        # 三维几何、训练、生成、评估和结果
    └── CelebA-HQ/               # 数据清单及身份划分，不含原图
```

保留三个方法的原目录名，并将它们一起放在 `methods/` 下，使已有代码中 `../GANonymization` 和 `../CelebA-HQ` 等相对路径仍然成立。上游源码沿用代码要求的位置，来源与许可见 [SOURCES.md](SOURCES.md)。没有为对齐截图而增加空壳 app.py 或虚构测试。

## 阅读顺序

1. 方法一查看方案及“尚未运行”说明。
2. 方法二查看基线入口、原运行说明与评估说明。
3. 方法三查看 [实验结果](methods/GANonymization-1/实验结果.md) 和 [两种子摘要](methods/GANonymization-1/runs/comparison-two-seeds/summary.json)。
4. 复跑前查看 [资源恢复说明](assets/README.md)，补齐数据、权重、几何资产和 Python 环境。

结果表来自原有实验文件；本次仅整理文件与检查源码语法、复制完整性，未重新训练、推理或验证指标。精简版本不能在缺少外部资源时直接运行。原报告中的本机路径、环境记录和历史运行状态仅供追溯。
