"""LivePortrait R1/R3 residual reconstruction and the retained local-coverage variant."""

import sys

import cv2
import numpy as np
from PIL import Image

from .assets import check_assets
from .common import SIZE, config_path, join_slots, open_png, read, save_png, sha, verified, write
from .coverage import face_points, feature_weights, rounded_rgb


class LocalPortrait:
    def __init__(self, config):
        import mediapipe as mp
        import torch

        check_assets(config, "repair")
        source = config_path(config, "liveportrait_source")
        root = config_path(config, "liveportrait_weights")
        if not hasattr(mp, "solutions"):
            raise RuntimeError("Install MediaPipe 0.10.21 with the Face Mesh solutions API")
        sys.path.insert(0, str(source))
        from src.config.inference_config import InferenceConfig
        from src.live_portrait_wrapper import LivePortraitWrapper

        device = config.get("repair_device", "cuda")
        if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Select an available repair device, cpu or cuda")
        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        self.device = device
        self.model = LivePortraitWrapper(InferenceConfig(
            flag_normalize_lip=False, flag_force_cpu=device=="cpu", flag_use_half_precision=device=="cuda",
            models_config=str(source/"src/config/models.yaml"), mask_crop=None,
            checkpoint_F=str(root/"base_models/appearance_feature_extractor.pth"),
            checkpoint_M=str(root/"base_models/motion_extractor.pth"),
            checkpoint_G=str(root/"base_models/spade_generator.pth"),
            checkpoint_W=str(root/"base_models/warping_module.pth"),
            checkpoint_S=str(root/"retargeting_models/stitching_retargeting_module.pth"),
        ))

    def render_pair(self, source, anonymous, mask):
        model = self.model
        y, x = np.where(mask)
        side = 1.35 * max(np.ptp(x)+1, np.ptp(y)+1)
        cx, cy = (x.max()+x.min())/2, (y.max()+y.min())/2
        scale = 256/side
        matrix = np.float32([[scale, 0, 127.5-scale*cx], [0, scale, 127.5-scale*cy]])

        def crop(image):
            return model.prepare_source(cv2.warpAffine(image, matrix, (256, 256), borderMode=cv2.BORDER_REPLICATE))

        anonymous_crop = crop(anonymous)
        a, o = model.get_kp_info(anonymous_crop), model.get_kp_info(crop(source))
        points = model.transform_keypoint(a)
        features = model.extract_feature_3d(anonymous_crop)
        expression = a["exp"].clone()
        full = [1, 2, 6, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
        expression[:, full] = o["exp"][:, full]
        expression[:, 3:5, 1] = o["exp"][:, 3:5, 1]
        expression[:, 5, 2] = o["exp"][:, 5, 2]
        expression[:, 8, 2] = o["exp"][:, 8, 2]
        expression[:, 9, 1:] = o["exp"][:, 9, 1:]
        weight = np.minimum(cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, 5)/12, 1)[..., None]

        def decode(exp):
            target = points + a["scale"][..., None] * (exp-a["exp"])
            target = model.stitching(points, target)
            face = model.parse_output(model.warp_decode(features, points, target)["out"])[0]
            inverse = cv2.invertAffineTransform(matrix*(face.shape[0]/256))
            full_face = cv2.warpAffine(face, inverse, mask.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            return rounded_rgb(weight*full_face+(1-weight)*anonymous)

        return decode(a["exp"]), decode(expression)

    def apply(self, source, anonymous, mask_image, mesh):
        import torch

        if source.shape != (SIZE, SIZE, 3) or anonymous.shape != source.shape:
            raise ValueError("Expected RGB source and anonymous canvases at the same scale")
        if mask_image.shape != (SIZE, SIZE) or set(np.unique(mask_image)) != {0, 255}:
            raise ValueError("Expected a binary target mask with foreground and background")
        mask = mask_image > 0
        with torch.inference_mode():
            r1, r3 = self.render_pair(source, anonymous, mask)
        e3 = rounded_rgb(anonymous.astype(np.int16) + (r3.astype(np.int16)-r1.astype(np.int16)))
        old, new = face_points(mesh, anonymous), face_points(mesh, r3)
        if old is None or new is None or not np.isfinite([old, new]).all():
            return anonymous, "landmark_detection_failed"
        centers = np.rint(np.stack([old[1], new[1]])).astype(int)
        if np.any((centers < 0) | (centers >= SIZE)) or not mask[centers[:, 1], centers[:, 0]].all():
            return anonymous, "landmarks_outside_target"
        alpha, status = feature_weights(old, new)
        if alpha is None:
            return anonymous, status
        fixed = rounded_rgb(e3 + alpha[..., None]*(r3.astype(np.int16)-e3))
        if not (np.array_equal(fixed[alpha==0], e3[alpha==0]) and
                np.array_equal(fixed[alpha==1], r3[alpha==1]) and
                np.array_equal(fixed[~mask], anonymous[~mask])):
            raise RuntimeError("Local replacement exceeded its composition bounds")
        return fixed, "replaced"


def repair(config, run):
    import mediapipe as mp

    prepared = read(run/"prepared.json")
    by_sample = join_slots(prepared, read(run/"generation.json"), "generation")
    contract = {"prepared_sha256": sha(run/"prepared.json"), "generation_sha256": sha(run/"generation.json"),
                "device": config.get("repair_device", "cuda"), "assets_sha256": sha(config["_assets"])}
    previous = run/"repair_contract.json"
    if previous.exists() and read(previous) != contract:
        raise ValueError("Repair inputs or options changed; use a fresh run directory")
    write(previous, contract)
    engine, rows = None, []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, refine_landmarks=True,
                                         max_num_faces=1, min_detection_confidence=.5) as mesh:
        for i, member in enumerate(prepared, 1):
            sample = member["sample"]
            base = by_sample[sample]
            available = base["status"] == "generated"
            dest = run/"repair_records"/f"{sample}.json"
            if not available:
                row = {"sample": sample, "status": base["status"], "image": None}
            elif dest.is_file():
                row = read(dest)
                verified(run/row["image"], row["sha256"])
            else:
                if engine is None:
                    engine = LocalPortrait(config)
                source, mask = (np.array(open_png(verified(run/member["paths"][key], member["hashes"][key]), mode))
                                for key, mode in (("source", "RGB"), ("mask", "L")))
                base_path = verified(run/base["image"], base["sha256"])
                anonymous = np.array(open_png(base_path, "RGB"))
                pixels, coverage = engine.apply(source, anonymous, mask, mesh)
                image = run/"repaired"/f"{sample}.png"
                save_png(image, Image.fromarray(pixels))
                row = {"sample": sample, "status": "generated", "coverage": coverage,
                       "image": image.relative_to(run).as_posix(), "sha256": sha(image)}
                write(dest, row)
            rows.append(row)
            if i % 100 == 0 or i == len(prepared):
                print(f"LivePortrait {i}/{len(prepared)}", flush=True)
    write(run/"repair.json", rows)
    return rows
