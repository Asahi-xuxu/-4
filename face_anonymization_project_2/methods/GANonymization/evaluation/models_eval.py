"""Shared face detection and evaluator-specific preprocessing."""

import importlib.util
from pathlib import Path
import sys

import cv2
import numpy as np


class FaceError(ValueError):
    pass


class Evaluators:
    def __init__(self, assets, names, device, detector_device="cpu"):
        from insightface.model_zoo.arcface_onnx import ArcFaceONNX
        from insightface.model_zoo.scrfd import SCRFD
        from insightface.utils.face_align import norm_crop
        import onnxruntime as ort
        import torch

        self.torch = torch
        self.norm_crop = norm_crop
        self.device = device
        self.names = names
        # Use the same detector and padding retry as the identity handoff.
        buffalo = assets / "buffalo_l"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if detector_device == "cuda":
            ort.preload_dlls(directory=str(Path(torch.__file__).parent / "lib"))
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.InferenceSession(
            str(buffalo / "det_10g.onnx"), sess_options=options, providers=providers
        )
        if detector_device == "cuda" and session.get_providers()[0] != providers[0]:
            raise RuntimeError("ONNX CUDA detector was requested but could not be initialized")
        self.detector = SCRFD(session=session)
        self.detector.prepare(0, input_size=(640, 640), det_thresh=0.5)
        if "arcface" in names:
            arcface_path = str(buffalo / "w600k_r50.onnx")
            self.arcface = ArcFaceONNX(model_file=arcface_path, session=ort.InferenceSession(
                arcface_path, sess_options=options, providers=["CPUExecutionProvider"]
            ))
        if "adaface" in names:
            spec = importlib.util.spec_from_file_location("adaface_net", assets / "adaface_net.py")
            net = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(net)
            model = net.build_model("ir_18")
            checkpoint = torch.load(
                assets / "adaface_ir18_webface4m.ckpt", map_location="cpu", weights_only=True
            )
            state = {
                key.removeprefix("model."): value
                for key, value in checkpoint["state_dict"].items()
                if key.startswith("model.")
            }
            model.load_state_dict(state, strict=True)
            self.adaface = model.eval().to(device)
        if "poster" in names:
            from torchvision import transforms

            sys.path.insert(0, str(assets / "POSTER"))
            from models.emotion_hyp import pyramid_trans_expr

            model = pyramid_trans_expr(img_size=224, num_classes=7, load_backbones=False)
            checkpoint = torch.load(assets / "rafdb_best.pth", map_location="cpu", weights_only=True)
            state = {
                key.removeprefix("module."): value
                for key, value in checkpoint["model_state_dict"].items()
            }
            model.load_state_dict(state, strict=True)
            self.poster = model.eval().to(device)
            # The original RAF-DB loader passes OpenCV BGR to these transforms.
            self.poster_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])

    def detect(self, path: Path):
        try:
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise FaceError("image decode failed") from exc
        if image is None:
            raise FaceError("image decode failed")
        boxes, landmarks = self.detector.detect(image)
        padded = len(boxes) == 0
        if padded:
            pad_y, pad_x = (max(1, round(size * 0.5)) for size in image.shape[:2])
            image = cv2.copyMakeBorder(
                image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )
            boxes, landmarks = self.detector.detect(image)
        if len(boxes) == 0:
            raise FaceError("no face detected after white-padding retry")
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        selected = int(area.argmax())
        return image, landmarks[selected], float(boxes[selected, 4]), padded

    def score(self, path: Path):
        image, landmarks, detection_score, padded = self.detect(path)
        result = {"detection_score": detection_score, "padding_retry": padded}
        if "arcface" in self.names or "adaface" in self.names:
            aligned = self.norm_crop(image, landmarks, image_size=112)
            if "arcface" in self.names:
                embedding = self.arcface.get_feat(aligned).reshape(-1)
                result["arcface"] = embedding / np.linalg.norm(embedding)
            if "adaface" in self.names:
                # AdaFace's official inference script uses BGR and (pixel/255 - .5)/.5.
                tensor = self.torch.from_numpy(aligned.transpose(2, 0, 1)).float() / 127.5 - 1
                with self.torch.inference_mode():
                    embedding, _ = self.adaface(tensor.unsqueeze(0).to(self.device))
                result["adaface"] = embedding[0].cpu().numpy()
        if "poster" in self.names:
            aligned = self.norm_crop(image, landmarks, image_size=224)
            tensor = self.poster_transform(aligned).unsqueeze(0).to(self.device)
            with self.torch.inference_mode():
                logits, _ = self.poster(tensor)
            result["poster"] = int(logits.argmax(dim=1).item())
        return result
