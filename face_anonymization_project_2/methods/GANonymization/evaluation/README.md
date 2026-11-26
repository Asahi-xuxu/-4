# GANonymization 基线评估

从 `GANonymization` 目录运行以下 PowerShell 命令。默认在两套配对表的交集中用固定种子抽取 50 张原图，每张原图分别评估 B0 和 B1。每张原图的 SHA-256 都与 CelebA-HQ 清单及另一套基线交叉核对。

```powershell
.\.venv\Scripts\python.exe -u evaluation/evaluate.py `
  --pairs B0 head_segmentation_run/delivery/pairs.csv `
  --pairs B1 delivery/pairs.csv `
  --manifest ../CelebA-HQ/manifest.csv `
  --output-dir evaluation/results/baseline-smoke
```

后续方法可以通过 `--pairs 方法名 配对表路径` 使用同一评估入口。配对表应含 `pair_id,original_path,anonymized_path`，相对图片路径以配对表所在目录为基准。默认用 CPU 运行 SCRFD 和 ArcFace，用 CUDA 运行 AdaFace 和 POSTER。可通过 `--device cpu` 运行后两者。

- `pair_results.csv` 逐对记录身份余弦相似度、表情类别、表情是否一致、检测分数、补边重试和失败原因。
- `summary.json` 的平均相似度和 ECR 以各方法均可评估的共同样本为分母。生成覆盖率以完整输入清单为分母。
- 试跑用于核验流程和分母。正式同身份接受率需要在验证集标定阈值，Rank-1 需要在测试集用其他照片建立身份图库。ECR 衡量匿名前后分类结果一致的比例。

## 评估器

评估使用身份组交接包中的 SCRFD 和 ArcFace。人脸检测复用交接实现的 640×640 检测输入、0.5 阈值、无有效脸时按原尺寸白边补齐重试，以及按人脸框面积取最大脸。AdaFace 和 ArcFace 使用 112×112 五点对齐，POSTER 使用同一五点模板生成 224×224 对齐图，再按官方 RAF-DB 加载代码用 BGR 顺序归一化。

| 文件 | 来源 | SHA-256 |
|---|---|---|
| `det_10g.onnx` | 身份组交接包内的 InsightFace buffalo_l | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| `w600k_r50.onnx` | 身份组交接包内的 InsightFace buffalo_l | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| `adaface_ir18_webface4m.ckpt` | [AdaFace 官方 IR-18 WebFace4M](https://github.com/mk-minchul/AdaFace#pretrained-models) | `7a789f6696e5abb7ac7013a8a3e272abd9bffed84e7a2ebd8145b42c9382d828` |
| `rafdb_best.pth` | [POSTER 官方 RAF-DB 检查点](https://github.com/zczcwh/POSTER#testing) | `43fe35864e9b2ad876d8be793cd8ecb47b3318122825108b42da3adbd9b8ba23` |

POSTER 源码为提交 `ba2e3e9868fc8a4023e947ab0d2875269d55b5e0`。本地构造器新增可选的 `load_backbones` 参数。评估时关闭预加载，再严格加载包含两个骨干网络的完整检查点。AdaFace 使用官方网络定义 `adaface_net.py`，SHA-256 为 `b4db4eb0174a385fd29e5f616391b50d443f455990c8b88dcab1f8021af8ba4c`。当前机器的附加依赖位于 `evaluation/vendor`，基线虚拟环境仍用于已有的 PyTorch、OpenCV 和 NumPy。

## 共享数据划分

```powershell
.\.venv\Scripts\python.exe evaluation/prepare_identity_split.py `
  --manifest ../CelebA-HQ/manifest.csv `
  --hq-map evaluation/models/celeba_hq_mapping.txt `
  --identities evaluation/models/identity_CelebA.txt `
  --output ../CelebA-HQ/identity_split.csv
```

划分脚本先将本地清单的全部 30,000 个源文件名与 [CelebA-HQ 原始文件名清单的公开副本](https://github.com/nperraud/download-celebA-HQ/blob/master/image_list.txt) 比对，再按 [CelebA 身份标注](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) 连接。身份标注文件的 MD5 与 [torchvision 的发布记录](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/datasets/celeba.py) 一致。身份列表以固定种子随机划分，训练、验证、测试身份比例约为 80%、10%、10%。随附 JSON 记录来源文件校验值和每个集合的样本数。基线作者的预训练数据与该数据集可能重叠，正式结果应将 B0/B1 标为公开预训练参考。

## 正式基线

```powershell
.\.venv\Scripts\python.exe -u evaluation/formal.py --dataset ../CelebA-HQ --pairs B0 head_segmentation_run/delivery/pairs.csv --pairs B1 delivery/pairs.csv --output-dir evaluation/results/baseline-formal --cache evaluation/results/heldout_cuda.sqlite
```

正式评估从验证原图的异身份相似度分布选阈值，默认控制经验误接受率在 1% 以内。Rank-1 图库中每个测试身份使用第一张可用原图作为参考，参考原图本身不作为查询。ECR 按原图的 POSTER 类别分组。原图与输出均有效且共同可评估的样本用于方法间比较。

SQLite 每 50 张提交一次评估缓存。正式评估沿用前述模型和对齐协议，SCRFD 默认走 CUDA，需要在 `evaluation/vendor_cuda` 安装 `onnxruntime-gpu==1.23.2`。若改用 `--detector-device cpu`，应指定独立缓存文件，避免混用检测后端。基线文件位置和来源哈希均保留。
