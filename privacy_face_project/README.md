# 隐私保护人脸表情识别

本项目将课程作业的三个模块组织成一个可运行的本地系统：

1. 人脸匿名化：检测人脸并生成马赛克、模糊、遮挡或保边纹理抑制结果。
2. 人脸表情识别：使用 FER2013 八分支融合，对比原始图与匿名图。
3. 人脸身份识别：使用 ArcFace 嵌入与余弦距离评价匿名化前后的身份相似度。
4. 联合评价：提供单图比较、批量身份准确率、批量表情一致率。
5. 高保真匿名化：可调用 GANonymization 官方预训练权重生成新的匿名人脸。

全部推理默认运行在本机，图片不会主动上传到网络。八分支表情权重通过 Git LFS
随仓库获取，其他自动下载缓存和运行输出不提交。接口与研究限制见
[八分支接入说明](docs/fer2013/README.md)。

克隆后先在仓库根目录运行 git lfs install 和 git lfs pull。表情权重约504MB；
不完整的LFS下载会明确报错，不会悄悄退回DeepFace。

## 环境安装

要求 Windows 10/11 64 位和 Python 3.12：

```powershell
.\start.ps1
```

脚本会创建 `.venv`、安装基础依赖并启动网页。首次使用身份模块的 DeepFace
时可能下载 ArcFace、RetinaFace；默认八分支表情推理不自动下载权重。

浏览器打开：

```text
http://127.0.0.1:7860
```

也可以直接运行：

```powershell
$env:DEEPFACE_HOME = Join-Path $PWD '.models\deepface'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
.\.venv\Scripts\python.exe app.py
```

## 单图命令行

```powershell
.\.venv\Scripts\python.exe cli.py `
  --input .\assets\grace_hopper.jpg `
  --method mosaic `
  --strength 18
```

只生成匿名图、不加载深度模型：

```powershell
.\.venv\Scripts\python.exe cli.py `
  --input .\assets\grace_hopper.jpg `
  --method blur `
  --strength 20 `
  --no-models
```

## GANonymization 高保真后端

官方源码位于 `vendor/GANonymization`。GAN 使用独立的 `.venv-gan` 环境，
预训练模型不提交到 GitHub：

```text
.models/GANonymization/GANonymization_25.ckpt
```

运行以下脚本创建 GAN 环境并下载约 687 MB 的官方模型：

```powershell
.\setup_gan.ps1
```

命令行测试：

```powershell
$env:DEEPFACE_HOME = Join-Path $PWD '.models\deepface'
$env:MPLCONFIGDIR = Join-Path $PWD '.models\matplotlib'
& "$env:TEMP\privacy_face_gan_runtime\Scripts\python.exe" gan_backend.py `
  --input .\assets\smiling_sample.jpg `
  --output .\outputs\gan_result.jpg `
  --device cpu
```

路径映射是必要的：MediaPipe 的原生动态库不能读取包含中文字符的安装路径，
因此程序通过 ASCII 临时目录链接专用虚拟环境。

本机实测一次 512×512 CPU 推理约 20 秒。示例笑脸的 ArcFace 原图/匿名图
身份相似度约为 0.02-0.06，表情预测均保持为 `happy`，说明匿名化和表情保留
联合流程已跑通。不同图片、模型版本和预处理参数会改变具体数值。

## 批量身份评价

数据目录按人物 ID 分文件夹：

```text
pins/
  train/
    person_001/
    person_002/
  test/
    person_001/
    person_002/
```

执行：

```powershell
.\.venv\Scripts\python.exe evaluate.py identity `
  --reference-root E:\data\pins\train `
  --original-test-root E:\data\pins\test `
  --anonymized-test-root E:\data\pins_anonymized\test `
  --method mosaic `
  --strength 18 `
  --limit 50
```

匿名测试目录可以留空，系统会即时对每一张测试图做匿名化。测试集必须按
人物身份划分，不能把同一人物的图片同时随机分到训练集和测试集。

## 批量表情评价

```powershell
.\.venv\Scripts\python.exe evaluate.py emotion `
  --original-root E:\data\fer2013\test `
  --anonymized-root E:\data\fer2013_anonymized\test `
  --method mosaic `
  --strength 18 `
  --limit 100
```

原始目录和匿名目录应保持相同的相对路径和文件名。系统会报告：

- `consistency_rate`：匿名化前后预测表情一致的比例。
- `mean_probability_l1_difference`：七类表情概率分布的平均 L1 距离。
- `original_label_accuracy`：当原始目录按标签分子文件夹时报告准确率。

## 目录结构

```text
privacy_face_project/
  app.py                         # Gradio 本地网页
  cli.py                         # 单图命令行
  evaluate.py                    # 批量评价命令行
  privacy_face/core.py           # 检测、匿名化、嵌入、指标
  assets/grace_hopper.jpg        # Matplotlib 示例图片
  outputs/                       # 匿名图和评价报告
  .models/deepface/              # 自动下载的模型权重
  vendor/GANonymization/         # 官方高保真匿名化源码
  .venv-gan/                     # 本地生成，不提交 Git
  gan_backend.py                 # GAN 推理适配器
  setup_gan.ps1                  # GAN 环境安装
  build_portable.ps1             # Windows 便携版构建
  portable_start.cs              # 一键启动器源码
  portable_stop.cs               # 后台停止器源码
```

## 当前实现边界

马赛克、模糊和遮挡适合作为课程实验的低成本基线，不能称为高保真匿名化。
`vendor/GANonymization` 是更贴题的 GAN 匿名化方法，但其官方说明仅测试过
Python 3.8，依赖较多。当前主环境使用 Python 3.12，先保证完整评价流程稳定；
GAN 后端需要单独环境，不能直接放入当前虚拟环境。

如果最终使用 GANonymization、DeepFace、Facenet 或其他开源代码与预训练
权重，最终报告必须注明仓库地址、许可证、模型来源、版本与生成式 AI 使用
情况。

模型权重、虚拟环境、便携版和运行输出均已忽略。不要使用 GitHub 普通文件
上传超过 100 MB 的模型；需要公开权重时应使用 Releases、Git LFS 或外部
模型托管服务。
