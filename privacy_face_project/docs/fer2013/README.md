# 八分支表情模型与应用接口

本次接入已保留的八分支：YOLO28.5%、旧DDAMFN++47.5%、ResNet34 3.8%、CNN无类别权重7.6%、CNN有类别权重3.8%、EfficientNet-B0 3.8%、新ResNet18-40/60各2.5%。DDAM固定旧第9轮best，退步的新模型未接入。正式研究基线与原实验目录不改动。

## 获取权重

从仓库根目录执行：

~~~powershell
git lfs install
git lfs pull --include="privacy_face_project/.models/emotion/weights/*"
~~~

八份权重约504MB（481MiB），保存于本项目.models/emotion/weights。FILES.sha256及privacy_face/fer2013/eight_branch.json固定原文件哈希。缺少权重、下载到LFS指针或文件哈希不符会报错，不静默使用其他分支。这里只接入实际融合的八个选定检查点；诊断新DDAM和训练last归档仍保留在本机完整交接包。

## 调用

在privacy_face_project目录使用已有或独立应用环境安装requirements.txt；仅调用表情API可安装requirements-emotion.txt。与GPU驱动匹配的PyTorch构建需自行选择，当前验证环境见integration_verification.json。此次没有改动原训练环境。

~~~python
from privacy_face import analyze_emotion, analyze_emotions
result = analyze_emotion("face_crop.png")
pair = analyze_emotions(["original_crop.png", "anonymous_crop.png"])
~~~

~~~powershell
python emotion_cli.py --input .\face_crop.png --output .\outputs\emotion.json
~~~

输入是已裁剪的人脸路径或RGB uint8 ndarray，不再次做人脸检测。旧字段label、confidence、scores保持兼容；confidence/scores为0–100百分比，新增probabilities为0–1，backend为fer2013_eight，score_scale为percent。网页、CLI和配对分析沿用旧字段；原图/匿名图一起计算，使用相同模型与预处理。原批量概率L1除以100的逻辑继续成立。

config.json中emotion.backend默认fer2013_eight，emotion.device默认cpu；需GPU时明确改为cuda或cuda:0，并确认资源。显式设置backend=deepface可调用旧后端；权重/依赖缺失不会自动回退。身份和GAN模型未更换。

## 固定计算

类序angry,disgust,fear,happy,sad,surprise,neutral。旧四模型和两份ResNet18：48灰度、Normalize(.5,.5)、5位移×翻转共10视图，平均logits后softmax。YOLO：224RGB、ToTensor，原始logits/T=2。DDAM：112RGB、ImageNet归一化，作者列重排[6,5,4,1,2,3,0]，T=1.4684521640006252。所有输入先转48灰度，各分支再确定性处理；不能误用EmotiEffLib类序或平均概率TTA。

## 成绩与问题

当前向量PublicTest选权重后回代Accuracy74.896%、Macro-F1 73.681%；历史权重五折拼接74.143%/72.684%，各折不同向量。PublicTest参与上游选点及历史方案选择，均不是新盲测。

悲伤回代recall63.553%，低于正式融合64.778%，主要收益来自减少FP，仍未通过全部保护门槛。八支未被证明优于六支；历史六支PrivateTest76.121%不是八支成绩。新DDAM同时改变数据覆盖、解冻、BN、优化器等条件而退步，不能把损失单独归因于某一项。

这是用户授权的代码与权重接入，不代表达到研究验收门槛。没有启动网页服务、训练、重新选参或PrivateTest比较。实际接口检查仅用固定两个PublicTest样本与既有缓存对照，不是全部3589张重评或真实匿名化质量验证。

## 来源和复核

- DDAM_upstream_README.md保留作者来源，DDAM源码仅改包内相对导入。
- integration_verification.json记录回归测试及真实接口检查。
- fullPublic_reference_NOT_OOF.json、PublicTest_overall.csv、*_gates.json保留原结果及失败门槛。
- 交接报告_来源快照.md为历史本机报告，绝对路径仅作来源追溯；运行以本说明和相对配置为准。

不提供训练/校准入口，调用不更新模型。外部分发须遵守各源项目许可和数据使用条件，此接入不另行授予第三方授权。
