"""Reusable target-aware R50 and frozen eight-branch FER interfaces."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .assets import check_assets, contract
from .common import SIZE, THRESHOLD, config_path, open_png


class R50Evaluator:
    def __init__(self, config):
        import onnxruntime as ort
        from insightface import model_zoo

        check_assets(config, "identity")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        paths = config_path(config, "identity_models")
        provider = {"providers": ["CPUExecutionProvider"], "sess_options": options}
        cv2.setNumThreads(1)
        self.detector = model_zoo.get_model(str(paths/"det_10g.onnx"), **provider)
        self.detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=.5)
        self.recognizer = model_zoo.get_model(str(paths/"w600k_r50.onnx"), **provider)
        self.recognizer.prepare(ctx_id=-1)

    @staticmethod
    def load(path):
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (SIZE, SIZE, 3):
            raise ValueError(f"Expected a {SIZE}×{SIZE} image at {path}")
        return image

    def target(self, image, mask):
        h, w = image.shape[:2]
        if mask.shape != (h, w) or not mask.any():
            raise ValueError("Target mask must match the canvas and include white pixels")
        all_candidates = []
        for padded in (False, True):
            px, py = (w//2, h//2) if padded else (0, 0)
            frame = cv2.copyMakeBorder(image, py, py, px, px, cv2.BORDER_CONSTANT,
                                       value=(255, 255, 255)) if padded else image
            boxes, points = self.detector.detect(frame, max_num=0)
            accepted = []
            for b, k in zip(boxes, points if points is not None else []):
                if float(b[4]) < .5:
                    continue
                box = b[:4].copy() - np.array([px, py, px, py])
                kps = k.copy() - np.array([px, py])
                x1, y1 = np.maximum(0, np.floor(box[:2])).astype(int)
                x2, y2 = np.minimum([w, h], np.ceil(box[2:])).astype(int)
                area = int(max(0, x2-x1)*max(0, y2-y1))
                if not area:
                    continue
                white = int(mask[y1:y2, x1:x2].sum())
                coverage, fraction = white/area, white/int(mask.sum())
                eligible = coverage >= .2 and fraction >= .25
                item = dict(bbox=box.tolist(), kps=kps.tolist(), score=float(b[4]), padded=padded,
                            mask_coverage=coverage, target_mask_fraction=fraction, white_pixels=white,
                            eligible=eligible, area=area)
                all_candidates.append(item)
                if eligible:
                    accepted.append(item)
            if accepted:
                return max(accepted, key=lambda item: (item["white_pixels"], item["score"])), all_candidates
        return None, all_candidates

    def vector(self, image, face):
        from insightface.utils import face_align

        aligned = face_align.norm_crop(image, np.array(face["kps"], np.float32), image_size=112)
        vector = self.recognizer.get_feat(aligned).reshape(-1)
        return vector / np.linalg.norm(vector)

    def source_face(self, source_path, mask):
        source = self.load(source_path)
        face, candidates = self.target(source, mask)
        return face, candidates, (self.vector(source, face) if face is not None else None)

    def score(self, path, mask, reference):
        if reference is None:
            return {"status": "source_target_detection_failed", "similarity": None, "recognized": None}
        image = self.load(path)
        face, candidates = self.target(image, mask)
        if face is None:
            return {"status": "output_target_detection_failed", "similarity": None, "recognized": None,
                    "target": None, "candidates": candidates}
        similarity = float(self.vector(image, face) @ reference)
        if not np.isfinite(similarity):
            raise RuntimeError("R50 returned a nonfinite cosine")
        return {"status": "ok", "similarity": similarity, "recognized": similarity >= THRESHOLD,
                "target": face, "candidates": candidates}


def target_mask(path):
    pixels = np.array(open_png(path, "L"))
    if set(np.unique(pixels)) != {0, 255}:
        raise ValueError("Expected an original binary face mask")
    return pixels == 255


def source_crop(target):
    x1, y1, x2, y2 = target["bbox"]
    width, height = x2-x1, y2-y1
    return (max(0, int(np.floor(x1-.1*width))), max(0, int(np.floor(y1-.1*height))),
            min(SIZE, int(np.ceil(x2+.1*width))), min(SIZE, int(np.ceil(y2+.1*height))))


class EightBranchEvaluator:
    """Resident FP32 implementation of the fixed single-crop fused probability API."""

    def __init__(self, config):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from torchvision import transforms as T
        from ultralytics import YOLO
        from privacy_face_project.privacy_face.fer2013 import fusion_fer2013
        from privacy_face_project.privacy_face.fer2013.common import build_trained, transform
        from privacy_face_project.privacy_face.fer2013.ddam.networks.DDAM import DDAMNet

        check_assets(config, "expression")
        self.torch = torch
        self.core = fusion_fer2013
        shape = contract()["fer"]
        self.classes, self.weights = shape["classes"], shape["weights_eight"]
        self.temperature = shape["ddam_temperature"]
        self.device = torch.device(config.get("fer_device", "cuda"))
        self.graph = None
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for FER")
        root = config_path(config, "fer_weights")
        self.models = {}
        for name, entry in shape["members"].items():
            checkpoint = root/entry["file"]
            if name == "yolo":
                model = YOLO(str(checkpoint)).model.float().to(self.device).eval()
            elif name == "ddamfnpp":
                model = DDAMNet(num_class=7, num_head=2, pretrained=False)
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                model.load_state_dict(state["model_state_dict"], strict=True)
                model = model.float().to(self.device).eval()
            elif name.startswith("resnet18_"):
                model = build_trained(checkpoint).to(self.device).eval()
            else:
                model = self.core.build_legacy(name, device=self.device, checkpoint=checkpoint)
            self.models[name] = model
        self.gray_tf = transform(False)
        self.rgb_tf = T.Compose([T.Resize((224,224), interpolation=T.InterpolationMode.BILINEAR), T.ToTensor()])
        self.ddam_tf = T.Compose([T.Resize((112,112), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                                  T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.gray = torch.zeros(1, 1, 48, 48, device=self.device)
        self.yolo = torch.zeros(1, 3, 224, 224, device=self.device)
        self.ddam = torch.zeros(1, 3, 112, 112, device=self.device)
        self.ddam_index = torch.tensor([6, 5, 4, 1, 2, 3, 0], device=self.device)
        if config.get("fer_graph", True) and self.device.type == "cuda":
            with torch.inference_mode(), torch.cuda.device(self.device):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._branches()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.parts = self._branches()

    def _branches(self):
        probabilities = {}
        for name, model in self.models.items():
            if name == "yolo":
                logits = model(self.yolo)[1].double()/2
            elif name == "ddamfnpp":
                logits = model(self.ddam)[0].index_select(1, self.ddam_index).double()/self.temperature
            else:
                logits = self.torch.stack([model(view) for view in self.core.views(self.gray)]).mean(0)
            probabilities[name] = logits.double().softmax(1)
        return probabilities

    def predict(self, face):
        with self.torch.inference_mode():
            gray = face.convert("L").resize((48,48), Image.Resampling.BILINEAR)
            rgb = gray.convert("RGB")
            self.gray.copy_(self.gray_tf(gray)[None])
            self.yolo.copy_(self.rgb_tf(rgb)[None])
            self.ddam.copy_(self.ddam_tf(rgb)[None])
            if self.graph is not None:
                self.graph.replay()
                probabilities = self.parts
            else:
                probabilities = self._branches()
            pieces = {name: value.cpu() for name,value in probabilities.items()}
            result = sum(self.weights[name]*pieces[name] for name in self.weights)[0].tolist()
        if not np.isfinite(result).all():
            raise RuntimeError("FER produced a nonfinite distribution")
        return dict(zip(self.classes, result))


def score_expression(fer, reference, path, box):
    observed = fer.predict(open_png(path, "RGB").crop(box))
    label = max(observed, key=observed.get)
    source_label = max(reference, key=reference.get)
    p, q = (np.array([values[c] for c in fer.classes]) for values in (reference, observed))
    return {"status": "ok", "source": source_label, "label": label, "consistent": label==source_label,
            "probabilities": observed, "cosine7": float((p@q)/(np.linalg.norm(p)*np.linalg.norm(q)))}


def evaluate_pair(source, image, mask, *, identity, expression):
    """Score two prepared 512 canvases using the original binary target mask."""
    pixels = target_mask(Path(mask))
    face, _, reference = identity.source_face(Path(source), pixels)
    identified = identity.score(Path(image), pixels, reference)
    if face is None:
        emotion = {"status": "no_source_crop", "consistent": None}
    else:
        box = source_crop(face)
        target = expression.predict(open_png(source, "RGB").crop(box))
        emotion = score_expression(expression, target, Path(image), box)
    return {"r50": identified, "fer": emotion,
            "joint": identified["recognized"] is False and emotion["consistent"] is True}
