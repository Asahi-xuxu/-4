"""Landmark-union coverage and smooth blending used in the full run."""

import cv2
import mediapipe as mp
import numpy as np

from .common import SIZE


def rounded_rgb(value):
    return np.rint(np.clip(value, 0, 255)).astype(np.uint8)


def face_points(mesh, image):
    detection = mesh.process(image)
    if not detection.multi_face_landmarks:
        return None
    return SIZE * np.array([(p.x, p.y) for p in detection.multi_face_landmarks[0].landmark])


def landmark_indices(connections):
    return sorted({index for pair in connections for index in pair})


def feature_weights(old_points, repaired_points):
    features = mp.solutions.face_mesh
    groups = (
        features.FACEMESH_LIPS,
        features.FACEMESH_LEFT_EYE, features.FACEMESH_RIGHT_EYE,
        features.FACEMESH_LEFT_EYEBROW, features.FACEMESH_RIGHT_EYEBROW,
    )
    eye_span = np.linalg.norm(repaired_points[33] - repaired_points[263])
    if eye_span < 36:
        return None, "face_too_small"
    if np.median(np.linalg.norm(old_points - repaired_points, axis=1)) > 0.18 * eye_span:
        return None, "face_alignment_uncertain"

    weight = np.zeros((SIZE, SIZE), dtype=np.float32)
    for index, group in enumerate(groups):
        ids = landmark_indices(group)
        contour = cv2.convexHull(np.rint(np.vstack((old_points[ids], repaired_points[ids]))).astype(np.int32))
        hull = np.zeros((SIZE, SIZE), dtype=np.uint8)
        cv2.fillConvexPoly(hull, contour, 1)
        distance = cv2.distanceTransform(1 - hull, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        pad_fraction = 0.04 if index == 0 else 0.023
        pad = max(2.0, pad_fraction * eye_span)
        feather = max(4.0, 0.065 * eye_span)
        t = np.clip(1 - (distance - pad) / feather, 0, 1)
        np.maximum(weight, t * t * (3 - 2 * t), out=weight)
    return weight, "replaced"
