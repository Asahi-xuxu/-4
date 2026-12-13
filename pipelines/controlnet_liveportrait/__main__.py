"""Run the reproducible ControlNet and LivePortrait workflow."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .common import PACKAGE, REPO, read, resolve


STAGES = ("prepare", "generate", "repair", "identity", "expression", "summarize")
STAGE_ENV = {"prepare": "generation", "generate": "generation", "repair": "portrait",
             "identity": "identity", "expression": "expression", "summarize": "identity"}


def load_config(path):
    config = read(path)
    config["_root"] = path.resolve().parent
    config["_assets"] = PACKAGE/"model_assets.json"
    return config


def offline(run):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_HUB_DISABLE_TELEMETRY="1", YOLO_OFFLINE="true",
                      YOLO_CONFIG_DIR=str(run/"runtime/ultralytics"), MPLCONFIGDIR=str(run/"runtime/matplotlib"))


def run_stage(stage, config, run, manifest):
    if stage == "prepare":
        from .prepare import prepare
        return prepare(config, run, manifest)
    if stage == "generate":
        from .generate import generate
        return generate(config, run)
    if stage == "repair":
        from .repair import repair
        return repair(config, run)
    from . import workflow

    if stage == "identity":
        return workflow.identity(config, run)
    if stage == "expression":
        return workflow.expression(config, run)
    return workflow.summarize(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", default=PACKAGE/"runs/default", type=Path)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in (*STAGES, "all"):
        entry = commands.add_parser(stage)
        if stage in ("prepare", "all"):
            entry.add_argument("--manifest", required=True, type=Path)
    entry = commands.add_parser("check-assets")
    entry.add_argument("asset_group", choices=("generate", "repair", "identity", "expression", "all"))
    entry = commands.add_parser("evaluate-pair")
    for name in ("source", "output", "mask"):
        entry.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    config = load_config(args.config)
    offline(run)
    if args.stage == "check-assets":
        from .assets import check_assets
        groups = ("generate", "repair", "identity", "expression") if args.asset_group == "all" else (args.asset_group,)
        for name in groups:
            check_assets(config, name)
            print(f"{name}: assets verified")
        return
    if args.stage == "all":
        for stage in STAGES:
            role = STAGE_ENV[stage]
            selected = config.get("python", {}).get(role)
            executable = str(resolve(config["_root"], selected)) if selected else sys.executable
            command = [executable, "-B", "-m", "pipelines.controlnet_liveportrait",
                       "--config", str(args.config.resolve()), "--run", str(run), stage]
            if stage == "prepare":
                command.extend(("--manifest", str(args.manifest.resolve())))
            env = os.environ.copy()
            pythonpath = config.get("pythonpath", {}).get(role)
            if pythonpath is not None:
                env["PYTHONPATH"] = os.pathsep.join(str(resolve(config["_root"], path)) for path in pythonpath)
            subprocess.run(command, cwd=REPO, env=env, check=True)
        return
    if args.stage == "evaluate-pair":
        from .evaluation import EightBranchEvaluator, R50Evaluator, evaluate_pair
        result = evaluate_pair(args.source, args.output, args.mask,
                               identity=R50Evaluator(config), expression=EightBranchEvaluator(config))
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    from filelock import FileLock

    run.mkdir(exist_ok=True, parents=True)
    with FileLock(str(run/".pipeline.lock"), timeout=0):
        result = run_stage(args.stage, config, run, getattr(args, "manifest", None))
    if args.stage == "summarize":
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
