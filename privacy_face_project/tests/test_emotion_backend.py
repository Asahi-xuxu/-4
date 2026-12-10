import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from privacy_face import core, emotion


class EmotionContractTests(unittest.TestCase):
    def test_batch_percent_contract_and_class_order(self):
        values = np.zeros((2, 7), dtype=np.float64)
        values[0, 2] = .7
        values[0, 4] = .3
        values[1, 4] = 1.
        model = Mock()
        model.predict_proba.return_value = SimpleNamespace(numpy=lambda: values)
        images = [np.zeros((48, 48, 3), np.uint8)] * 2
        with patch.object(emotion.config, "section", return_value={}), patch.object(
            emotion, "_get_model", return_value=model
        ):
            results = core.analyze_emotions(images)
        self.assertEqual([r["label"] for r in results], ["fear", "sad"])
        self.assertEqual(results[0]["confidence"], 70.)
        self.assertEqual(results[0]["scores"]["sad"], 30.)
        self.assertEqual(results[0]["probabilities"]["fear"], .7)
        self.assertEqual(list(results[0]["scores"]), list(emotion.CLASSES))
        model.predict_proba.assert_called_once()
        self.assertEqual(model.predict_proba.call_args.kwargs["mode"], "eight")

    def test_invalid_backend_does_not_fall_back(self):
        with patch.object(emotion.config, "section", return_value={"backend": "typo"}):
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                core.analyze_emotion(np.zeros((48, 48), np.uint8))

    def test_explicit_legacy_setting_only(self):
        result = {"label": "happy", "confidence": 90., "scores": {"happy": 90.}}
        with patch.object(emotion.config, "section", return_value={"backend": "deepface"}):
            with patch.object(core, "_analyze_emotion_deepface", return_value=result) as legacy:
                self.assertEqual(core.analyze_emotion(np.zeros((48, 48), np.uint8)), result)
        legacy.assert_called_once()

    def test_lfs_pointer_errors_without_loading_another_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "weights.pt").write_text("version https://git-lfs.github.com/spec/v1\n")
            cfg = root / "eight_branch.json"
            cfg.write_text(json.dumps({"members": [{"name": "test", "checkpoint": "weights.pt"}]}))
            with patch.object(emotion, "MODEL_CONFIG", cfg), patch.object(
                emotion, "_CACHED_KEY", None
            ), patch.object(emotion, "_CACHED_MODEL", None):
                with self.assertRaisesRegex(RuntimeError, "Git LFS pointer"):
                    emotion._get_model("cpu")

    def test_invalid_probabilities_fail(self):
        model = Mock()
        model.predict_proba.return_value = SimpleNamespace(
            numpy=lambda: np.full((1, 7), np.nan)
        )
        with patch.object(emotion.config, "section", return_value={}), patch.object(
            emotion, "_get_model", return_value=model
        ):
            with self.assertRaisesRegex(RuntimeError, "Invalid"):
                core.analyze_emotion(np.zeros((48, 48), np.uint8))

    def test_pair_uses_one_batch_and_preserves_existing_report_fields(self):
        image = np.zeros((48, 48, 3), np.uint8)
        results = [
            {"label": "sad", "confidence": 60., "scores": {"sad": 60.}},
            {"label": "sad", "confidence": 65., "scores": {"sad": 65.}},
        ]
        with patch.object(core, "detect_faces", return_value=[core.FaceBox(0, 0, 48, 48)]), \
             patch.object(core, "_largest_face_crop", return_value=image), \
             patch.object(core, "analyze_emotions", return_value=results) as batch, \
             patch.object(core, "extract_identity_embedding", return_value=np.array([1., 0.])):
            report = core.compare_image_pair(image, image)
        batch.assert_called_once()
        self.assertEqual(len(batch.call_args.args[0]), 2)
        self.assertTrue(report["emotion"]["consistent"])
        self.assertEqual(report["emotion"]["confidence_change"], 5.)


if __name__ == "__main__":
    unittest.main()
