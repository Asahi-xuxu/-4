"""Differentiable ArcFace using the exact buffalo_l recognition weights."""

import sys

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from geometry import EVAL, SIZE


def normalized_affine(matrix):
    to_input = np.array([[2 / SIZE, 0, 1 / SIZE - 1],
                         [0, 2 / SIZE, 1 / SIZE - 1], [0, 0, 1]])
    from_output = np.array([[56, 0, 55.5], [0, 56, 55.5], [0, 0, 1]])
    inverse = np.vstack((cv2.invertAffineTransform(matrix), [0, 0, 1]))
    return (to_input @ inverse @ from_output)[:2].astype(np.float32)


class ArcFace(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(EVAL / "vendor"))
        import onnx
        from onnx2torch import convert

        graph = onnx.load(EVAL / "models/buffalo_l/w600k_r50.onnx")
        self.model = convert(graph).eval().requires_grad_(False)

    def forward(self, images, theta=None):
        images = images.float()
        if theta is not None:
            grid = F.affine_grid(theta, (len(images), 3, 112, 112), align_corners=False)
            images = F.grid_sample((images + 1) * 0.5, grid, align_corners=False) * 2 - 1
        # Generator and 3DDFA tensors are BGR. The ArcFace graph consumes RGB.
        return F.normalize(self.model(images[:, [2, 1, 0]]).float(), dim=1)
