"""Write a compact Markdown report and a stratified output contact sheet."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from PIL import Image, ImageDraw, ImageOps

from geometry import ROOT

RUNS = ROOT / "runs"
BASE = ROOT.parent / "GANonymization"
DATA = ROOT.parent / "CelebA-HQ"
KEYS = ("same_identity_acceptance", "rank1", "expression_consistency",
        "macro_expression_consistency", "evaluation_coverage")
MODELS = ("M1", "M2", "M3", "M4")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_pairs(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["pair_id"]: path.parent / row["anonymized_path"] for row in csv.DictReader(handle)}


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def average(values):
    if any(value is None for value in values):
        return "—"
    return f"{mean(values):.2%}" + (f" ± {100 * stdev(values):.2f} pp" if len(values) > 1 else "")


def model_mean(summary, name, metric):
    return mean(summary["methods"][key][metric] for key in (name, f"{name}-seed2"))


def contact_sheet(comparison):
    with (comparison / "pair_results.csv").open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    labels = defaultdict(list)
    for row in records:
        if row["method"] == "B0":
            labels[row["original_expression"]].append(row["pair_id"])
    chosen = [(label, values[len(values) // 2]) for label, values in sorted(labels.items())]
    maps = [
        read_pairs(BASE / "head_segmentation_run/delivery/pairs.csv"),
        read_pairs(BASE / "delivery/pairs.csv"),
        *(read_pairs(RUNS / model / "delivery/pairs.csv") for model in MODELS),
    ]
    edge, height = 144, 170
    canvas = Image.new("RGB", (edge * 7, len(chosen) * height + 27), "#f1f3f5")
    draw = ImageDraw.Draw(canvas)
    for column, label in enumerate(("ORIGINAL", "B0", "B1", *MODELS)):
        draw.text((column * edge + 4, 7), label, fill="#202124")
    for row, (label, key) in enumerate(chosen):
        paths = [DATA / "images" / f"{key}.jpg", *(item[key] for item in maps)]
        for column, path in enumerate(paths):
            with Image.open(path) as source:
                image = ImageOps.pad(source.convert("RGB"), (edge, edge), color="black")
            canvas.paste(image, (edge * column, height * row + 27))
        draw.text((4, height * row + 27 + edge + 6), f"{key}  {label}", fill="#202124")
    canvas.save(RUNS / "review" / "model_samples.png")


def main():
    baseline_dir = BASE / "evaluation/results/baseline-formal"
    baseline = load(baseline_dir / "summary.json")
    comparison = RUNS / "comparison-two-seeds"
    full = load(comparison / "summary.json")
    target = load(RUNS / "reference/reference.json")
    geom = load(RUNS / "review/geometry.json")
    shared = full["methods"]["B0"]["common_valid"]
    probes = full["methods"]["B0"]["rank1_probes"]
    lines = [
        "# 人脸匿名化三阶段实验结果", "",
        "第二、三阶段采用 3DDFA_V2 替代 3D 拟合。EMOCA/FLAME 官方版仍待权重和几何资产。"
        "新增实验为本机受限训练预算下的验证，共两个训练种子。", "",
        "## 第一阶段 · 全测试集基线", "",
        f"固定测试集 {baseline['methods']['B0']['test_inputs']} 张，"
        f"共同可评估 {baseline['methods']['B0']['common_valid']} 张。"
        f"AdaFace 阈值 {baseline['calibration']['threshold']:.5f}，"
        f"验证集误接受率 {pct(baseline['calibration']['measured_far'])}。", "",
        "| 方法 | 同身份接受率 ↓ | Rank-1 ↓ | ECR ↑ | 评估覆盖率 ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("B0", "B1"):
        method = baseline["methods"][name]
        coverage = method["valid"] / method["test_inputs"]
        values = [pct(method[key]) for key in KEYS[:3]] + [pct(coverage)]
        lines.append("| " + " | ".join([name, *values]) + " |")
    lines += [
        "", "试跑的 17 个失配样本已逐一并排。个别案例可见嘴角上扬，也有原图与匿名图"
        "均近中性的样本被 POSTER 判为开心。正式 ECR 报告分表情的分母。", "",
        "## 第二、三阶段 · 共同子集对照", "",
        f"测试子集 600 张，共同可评估 {shared} 张，其中 {probes} 张作为 Rank-1 查询。"
        "M1–M4 的数值为两种子均值 ± 样本标准差，覆盖率为各方法独立的评估分母。"
        "宏平均 ECR 对有样本的原始预测类别等权平均。", "",
        "| 方法 | 同身份接受率 ↓ | Rank-1 ↓ | ECR ↑ | 宏平均 ECR ↑ | 评估覆盖率 ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("B0", "B1", *MODELS):
        results = [full["methods"][name]]
        if name in MODELS:
            results.append(full["methods"][f"{name}-seed2"])
        lines.append("| " + " | ".join([name, *(average([row[key] for row in results]) for key in KEYS)]) + " |")
    lines += [
        "",
        f"测试点图平均移动 {geom['test']['mean_landmark_displacement_px']:.2f} 像素，"
        f"替换脸型前后嘴部开合相关系数 {geom['test']['mouth_aperture_pearson']:.4f}。"
        "该量只比较拟合点图。",
        "",
        f"固定身份参考来自训练侧 B0 合成图，在 {target['candidates']} 个候选中选择。"
        f"ArcFace 在训练/验证参考库中的最高相似度为 {target['closest_cosine']:.3f}，"
        f"验证集配对阈值为 {target['arcface_validation_threshold_far_1pct']:.3f}。",
        "",
        "| 方法 | 输出对固定参考的平均 AdaFace 相似度 |",
        "|---|---:|",
    ]
    for name in MODELS:
        lines.append(f"| {name} | {model_mean(full, name, 'mean_target_cosine'):.4f} |")
    ecr = {name: model_mean(full, name, "expression_consistency") for name in MODELS}
    acceptance = {name: model_mean(full, name, "same_identity_acceptance") for name in MODELS}
    base_ecr = max(full["methods"][name]["expression_consistency"] for name in ("B0", "B1"))
    check = full["target_gallery_check"]
    lines += [
        "", "## 结果解读", "",
        f"- M2 相对 M1 的同身份接受率变化 {100 * (acceptance['M2'] - acceptance['M1']):+.2f} 个百分点，"
        f"ECR 变化 {100 * (ecr['M2'] - ecr['M1']):+.2f} 个百分点。",
        f"- M4 相对 M3 的 ECR 变化 {100 * (ecr['M4'] - ecr['M3']):+.2f} 个百分点，"
        f"相对同批输入上 ECR 较高的基线变化 {100 * (ecr['M4'] - base_ecr):+.2f} 个百分点。",
        f"- 固定参考与 {check['gallery_above_pair_threshold']} 个图库参考的 AdaFace 相似度超过"
        f"单对验证阈值，图库最高相似度 {check['gallery_max_cosine']:.3f}。",
        "- 生成样例有模糊和网格纹理。低重识别率可能部分来自画质下降，"
        "需与表情和图像质量一起解释。测试没有人工表情标注，ECR 记录 POSTER 的预测一致性。",
        "- 对照只验证了 3DDFA_V2、这组数据预算和这两个训练种子。"
        "公开预训练基线与本地模型的训练数据和预算不同。",
    ]
    lines += [
        "", "## 结果文件", "",
        "- [全测试集基线摘要](../GANonymization/evaluation/results/baseline-formal/summary.json)",
        "- [两种子共同子集摘要](runs/comparison-two-seeds/summary.json)",
        "- [逐对预测与身份结果](runs/comparison-two-seeds/pair_results.csv)",
        "- [原始与平均脸点图](runs/review/geometry_samples.png)",
        "- [模型输出对照图](runs/review/model_samples.png)",
        "- [配置与复跑方法](README.md)",
    ]
    contact_sheet(comparison)
    (ROOT / "实验结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
