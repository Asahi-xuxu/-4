# GitHub 上传说明

本目录是适合提交到 GitHub 的源码版本，不包含虚拟环境、模型权重、运行输出
或 2.43 GB 的便携版。

## 应提交内容

- Python 源码和 `privacy_face/` 包；
- GANonymization 官方源码及许可证；
- PowerShell 安装、构建脚本；
- C# 启动器和停止器源码；
- 测试、示例图片、README 和来源说明。

## 不提交内容

以下内容由 `.gitignore` 排除：

```text
.venv/
.venv-gan/
.models/
outputs/
logs/
__pycache__/
*.ckpt
*.onnx
*.pth
*.h5
*.zip
```

## 上传后首次运行

```powershell
.\start.ps1
```

如需 GAN 高保真匿名化：

```powershell
.\setup_gan.ps1
```

便携版应在依赖和模型准备完成后通过以下命令构建：

```powershell
.\build_portable.ps1
```
