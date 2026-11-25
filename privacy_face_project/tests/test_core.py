from __future__ import annotations

import unittest
from pathlib import Path

from privacy_face.core import (
    PROJECT_ROOT,
    anonymize_image,
    detect_faces,
    load_image,
)


class CoreSmokeTest(unittest.TestCase):
    def test_detection_and_anonymization(self) -> None:
        image_path = PROJECT_ROOT / "assets" / "grace_hopper.jpg"
        image = load_image(image_path)
        boxes = detect_faces(image)
        self.assertGreaterEqual(len(boxes), 1)

        anonymized, used_boxes = anonymize_image(
            image,
            method="mosaic",
            strength=18,
        )
        self.assertEqual(image.shape, anonymized.shape)
        self.assertEqual(len(boxes), len(used_boxes))
        self.assertFalse((image == anonymized).all())


if __name__ == "__main__":
    unittest.main()
