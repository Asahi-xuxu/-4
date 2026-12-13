"""Fixed negative arm using SD 1.5 inpainting, OpenPose ControlNet and DDIM."""

from contextlib import nullcontext

from .common import BATCH, NEGATIVE, PHOTO, SEED, SIZE, config_path, open_png, read, save_png, sha, verified, write


def load_pipeline(config):
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline

    if not torch.cuda.is_available():
        raise RuntimeError("The frozen FP16 generation path requires CUDA")
    options = {"torch_dtype": torch.float16, "variant": "fp16", "use_safetensors": True, "local_files_only": True}
    control = ControlNetModel.from_pretrained(str(config_path(config, "controlnet_model")), **options)
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        str(config_path(config, "inpaint_model")), controlnet=control, **options)
    if control.config.in_channels != 4 or pipe.unet.config.in_channels != 9:
        raise ValueError("Expected a 4-channel ControlNet and a 9-channel inpainting U-Net")
    if type(pipe.scheduler).__name__ != "DDIMScheduler" or pipe.safety_checker is None:
        raise ValueError("Expected the frozen DDIM scheduler and enabled safety checker")
    pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def predict(pipe, sources, masks, controls, cache_conditions):
    import torch
    from .condition_cache import ConditionEmbeddingCache

    steps = []

    def callback(_, _step, timestep, inputs):
        if not torch.isfinite(inputs["latents"]).all():
            raise RuntimeError("Nonfinite diffusion latents")
        steps.append(int(timestep))
        return {}

    cache = (ConditionEmbeddingCache(pipe.controlnet.controlnet_cond_embedding)
             if cache_conditions and len(sources) == BATCH else nullcontext())
    with torch.inference_mode(), cache:
        results = pipe(prompt=[PHOTO]*len(sources), negative_prompt=[NEGATIVE]*len(sources),
                       image=sources, mask_image=masks, control_image=controls, height=SIZE, width=SIZE,
                       num_inference_steps=20, strength=1., guidance_scale=7.5,
                       controlnet_conditioning_scale=.8, num_images_per_prompt=1,
                       generator=[torch.Generator(device="cpu").manual_seed(SEED) for _ in sources],
                       callback_on_step_end=callback, callback_on_step_end_tensor_inputs=["latents"])
    if steps != list(range(951, 0, -50)) or len(results.images) != len(sources):
        raise RuntimeError("Diffusion did not use the expected step schedule or batch size")
    if results.nsfw_content_detected is None or len(results.nsfw_content_detected) != len(sources):
        raise RuntimeError("Safety-check results missing")
    return results


def generate(config, run):
    import numpy as np
    from PIL import Image
    from .assets import check_assets

    prepared = read(run / "prepared.json")
    contract = {"prepared_sha256": sha(run/"prepared.json"), "seed": SEED, "batch": BATCH,
                "condition_cache": bool(config.get("condition_cache", True))}
    for key in ("inpaint_model", "controlnet_model"):
        contract[key] = str(config_path(config, key))
    previous = run/"generation_contract.json"
    if previous.exists() and read(previous) != contract:
        raise ValueError("Generation inputs or options changed; use a fresh run directory")
    write(previous, contract)
    check_assets(config, "generate")
    records, pipe = [], None
    for start in range(0, len(prepared), BATCH):
        members = prepared[start:start+BATCH]
        folder = run/"batches"/f"{start//BATCH+1:05d}"
        ledger = folder/"result.json"
        if ledger.is_file():
            done = read(ledger)
            if [r["sample"] for r in done] != [r["sample"] for r in members]:
                raise ValueError(f"Generation checkpoint mismatch at {ledger}")
            for row in done:
                if row["status"] == "generated":
                    verified(run/row["image"], row["sha256"])
            records.extend(done)
            continue

        ready = [r for r in members if r["status"] == "ready"]
        produced = {}
        if ready:
            if pipe is None:
                pipe = load_pipeline(config)
            source, mask, control = (
                [open_png(verified(run/r["paths"][key], r["hashes"][key]), mode) for r in ready]
                for key, mode in (("source", "RGB"), ("mask", "L"), ("control", "RGB"))
            )
            result = predict(pipe, source, mask, control, contract["condition_cache"])
            for i, member in enumerate(ready):
                sample = member["sample"]
                row = {"sample": sample, "status": "filtered", "image": None}
                if not result.nsfw_content_detected[i]:
                    final = Image.composite(result.images[i], source[i], mask[i])
                    outside = np.asarray(mask[i]) == 0
                    if not np.array_equal(np.asarray(final)[outside], np.asarray(source[i])[outside]):
                        raise RuntimeError(f"Changed pixels outside the face mask for {sample}")
                    name = folder/f"{sample}.png"
                    save_png(name, final)
                    row.update(status="generated", image=name.relative_to(run).as_posix(), sha256=sha(name))
                produced[sample] = row
        batch = [produced.get(r["sample"], {"sample": r["sample"], "status": "prepare_failed", "image": None})
                 for r in members]
        write(ledger, batch)
        records.extend(batch)
        print(f"Generation {len(records)}/{len(prepared)}", flush=True)
    write(run/"generation.json", records)
    return records
