# 方法二：GANonymization 预训练基线

本方法使用公开预训练模型进行人脸匿名化推理；不等同于自行从头训练。B0 为加入头部分割的基线，B1 为不加入头部分割的基线，命名沿用现有评估记录。

- `src/pipeline.py`：数据准备、单进程推理与环境检查。
- `src/run_full.py`：并行推理与合并核验。
- `configs/`：原实验配置记录。
- `upstream/`、`upstream-head-segmentation/`：运行所引用的上游源码，保留许可。
- `evaluation/`：身份、表情及正式评估脚本。
- [原运行说明](outputs/运行说明.md)：下载地址、版本、推理命令及实验边界。
- [评估说明](evaluation/README.md)：评估模型、共享数据划分及正式评估命令。
- [全测试集评估摘要](evaluation/results/baseline-formal/summary.json)。

代码保持原样。复跑前按 [资源说明](../../assets/README.md) 恢复环境、权重和原图；完整 B0/B1 配对图片未打包，需要从原实验恢复或重新生成。原运行说明属于历史记录，其中提及的全量输出或日志不一定随精简包提供。
