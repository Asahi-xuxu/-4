from pathlib import Path
import sys,torch
import torch.nn.functional as F
from torchvision import models
ROOT=Path(__file__).resolve().parents[2]/'.models/emotion'
from . import legacy_model as legacy_module
CLASSES=['angry','disgust','fear','happy','sad','surprise','neutral']
def build_legacy(tag, device="cuda", *, checkpoint=None):
    checkpoint = Path(checkpoint) if checkpoint is not None else ROOT / "weights" / f"{tag}.pt"
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    name = ck["model"]
    if name == "cnn":
        model = legacy_module.BaselineCNN()
    elif name == "resnet34":
        model = models.resnet34(weights=None)
        model.conv1 = torch.nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        model.fc = torch.nn.Linear(512, 7)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.features[0][0] = torch.nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 7)
    else:
        raise RuntimeError(f"Unexpected architecture: {name}")
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.float().to(device).eval()

def views(x):
    padded = F.pad(x, (2, 2, 2, 2))
    for dx, dy in [(0, 0), (0, 2), (0, -2), (2, 0), (-2, 0)]:
        shifted = padded[..., 2-dy:50-dy, 2-dx:50-dx]
        yield shifted
        yield torch.flip(shifted, dims=[3])
