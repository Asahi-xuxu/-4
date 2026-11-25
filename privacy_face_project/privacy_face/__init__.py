"""Local privacy-preserving facial expression recognition prototype."""

from .core import (
    analyze_image_pair,
    anonymize_image,
    compare_image_pair,
    detect_faces,
    evaluate_emotion_directory,
    evaluate_identity_directory,
    load_image,
    save_image,
)

__all__ = [
    "analyze_image_pair",
    "anonymize_image",
    "compare_image_pair",
    "detect_faces",
    "evaluate_emotion_directory",
    "evaluate_identity_directory",
    "load_image",
    "save_image",
]
