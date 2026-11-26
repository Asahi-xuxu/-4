# 3D 点图与固定身份条件 GAN 实验

本次实验采用作者公开发布的 [3DDFA_V2](https://github.com/cleardusk/3DDFA_V2)，提交为 `1b6c67601abffc1e9f248b291708aef0e43b55ae`。原计划的 EMOCA/FLAME 官方权重和几何模型需要使用者注册并确认许可，本次尚无这些资源。3DDFA_V2 的 3D 参数实验单独记录。

训练集、验证集和测试集沿用相邻 CelebA-HQ 目录的身份互斥划分。固定种子从三组分别选 2,000、400、600 张。3DDFA_V2 对每张图拟合相机、40 维形状和 10 维表情参数。原始条件保留全部参数，平均脸条件只将 40 维形状归零。两组均使用相同的 68 点语义、相机参数、裁剪和绘图协议。

| 版本 | 条件 | 损失或训练方式 |
|---|---|---|
| M1 | 原始 68 点 | PatchGAN + 原图重建 |
| M2 | 平均脸 68 点 | 与 M1 相同 |
| ID | 平均脸 68 点 + 各自 ArcFace 向量 | 从 M2 初始化，再训练带身份向量的重建模型 |
| M3 | 平均脸 68 点 + 固定虚拟身份 | 从 ID 初始化，训练对抗、目标身份接近和原身份排斥 |
| M4 | 与 M3 相同 | 从同一 ID 初始化，在相同微调预算内增加 3DDFA_V2 表情系数一致性 |

各模型采用本机 8 GB GPU 可运行的精简 U-Net 和 PatchGAN，原生生成 512×512 裁剪图。M1/M2 从头训练，M3/M4 不使用原图像素重建损失。训练期使用可微 ArcFace 和冻结的 3DDFA_V2 表情头，评估期用独立 AdaFace 和 POSTER。固定参考人脸从训练侧 B0 合成图中选定，以训练和验证原脸的最大 ArcFace 相似度筛选。

## 本机复跑

从 `GANonymization-1` 目录执行。评估依赖见相邻 `GANonymization/evaluation`。该目录另外需要 `onnx2torch==1.5.15`；正式评估需要 `onnxruntime-gpu==1.23.2`，分别安装至已建立的 `evaluation/vendor` 和 `evaluation/vendor_cuda`。3DDFA_V2 本地将旧版的 `np.long` 类型改为 `np.int64` 以兼容 NumPy 1.26。

```powershell
../GANonymization/.venv/Scripts/python.exe -u geometry.py --out runs/geometry
../GANonymization/.venv/Scripts/python.exe geometry_review.py runs/geometry runs/review
./run_experiment.ps1
./run_experiment.ps1 -RunDir runs/seed2 -Seed 20261109
./evaluate_experiment.ps1 -IncludeReplicate
```

训练以 epoch 为单位原子保存最近检查点，复跑会从最近完成的 epoch 开始。输出配对表直接引用共享原图。正式联合评估使用 600 张预先抽出的测试图，Rank-1 的参考图库仍由全部测试身份构成。方法间指标使用同一批成功且可评估的查询；生成覆盖率和评估覆盖率另计。
