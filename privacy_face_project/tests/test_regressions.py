import ast
import importlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from privacy_face import config


class OutputPathTests(unittest.TestCase):
    def test_cli_and_reports_follow_config(self):
        for configured in ('custom-results', 'absolute'):
            with self.subTest(configured=configured), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                output = root / configured
                cfg = root / 'config.json'
                cfg.write_text(json.dumps({'paths': {'outputs': str(output) if configured == 'absolute' else configured}}))
                with patch.object(config, 'PROJECT_ROOT', root), patch.object(config, 'CONFIG_FILE', cfg):
                    cli = importlib.import_module('cli')
                    args = Namespace(input='sample.jpg', output='', method='mosaic', strength=18, no_models=True)
                    image = np.zeros((8, 8, 3), np.uint8)
                    with patch.object(cli, 'parse_args', return_value=args), patch.object(cli, 'analyze_image_pair', return_value={'anonymized_image': image}), redirect_stdout(io.StringIO()):
                        cli.main()
                    self.assertEqual(len(list(output.glob('*.jpg'))), 1)
                    evaluate = importlib.import_module('evaluate')
                    for task in ('identity', 'emotion'):
                        args = Namespace(task=task, reference_root='ref', original_test_root='test', anonymized_test_root='', identity_model='TrainedIdentity', original_root='test', anonymized_root='', method='mosaic', strength=18, limit=1, output='')
                        with patch.object(evaluate, 'parse_args', return_value=args), patch.object(evaluate, 'evaluate_identity_directory', return_value={'task': task}), patch.object(evaluate, 'evaluate_emotion_directory', return_value={'task': task}), redirect_stdout(io.StringIO()):
                            evaluate.main()
                        self.assertEqual(len(list(output.glob(task + '_*.json'))), 1)

    def test_explicit_output_overrides_config(self):
        cli = importlib.import_module('cli')
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'explicit.png'
            args = Namespace(input='sample.jpg', output=str(output), method='solid', strength=18, no_models=True)
            with patch.object(cli, 'parse_args', return_value=args), patch.object(cli, 'analyze_image_pair', return_value={'anonymized_image': np.zeros((8, 8, 3), np.uint8)}), redirect_stdout(io.StringIO()):
                cli.main()
            self.assertTrue(output.is_file())


class GanDeviceTests(unittest.TestCase):
    def test_inference_uses_requested_device_for_model_and_tensor(self):
        # Execute the real inference function with lightweight model doubles.
        # This validates device handling without downloading weights or using a GPU.
        tree = ast.parse(Path('gan_backend.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'anonymize')
        module = ast.Module(body=[function], type_ignores=[])
        for device in ('cpu', 'cuda:0'):
            with self.subTest(device=device):
                torch = MagicMock()
                torch.device.side_effect = lambda name: name
                model = MagicMock()
                tensor = MagicMock()
                moved_tensor = tensor.to.return_value
                def forward(value):
                    model.to.assert_called_once_with(device)
                    self.assertIs(value, moved_tensor)
                    return MagicMock()
                model.side_effect = forward
                pix2pix = MagicMock()
                pix2pix.load_from_checkpoint.return_value = model
                transforms = MagicMock()
                transforms.Compose.return_value.return_value.unsqueeze.return_value = tensor
                checkpoint = MagicMock()
                checkpoint.exists.return_value = True
                checkpoint.stat.return_value.st_size = 700 * 1024**2
                path_type = MagicMock(return_value=checkpoint)
                checkpoint.expanduser.return_value.resolve.return_value = checkpoint
                rgb = np.zeros((8, 8, 3), np.uint8)
                scope = dict(Path=path_type, DEFAULT_CHECKPOINT='unused', np=np, torch=torch, os=importlib.import_module('os'), Pix2Pix=pix2pix, transforms=transforms, load_image=lambda _: rgb, _face_crop_bgr=lambda _: (rgb, 'test'), ZeroPaddingResize=lambda _: lambda x: x, FacialLandmarks478=lambda: lambda _: np.ones_like(rgb), save_image=lambda _, path: Path(path))
                exec(compile(module, 'gan_backend.py', 'exec'), scope)
                scope['anonymize']('input.jpg', 'output.jpg', device=device)
                tensor.to.assert_called_once_with(device)
                model.eval.assert_called_once()


if __name__ == '__main__':
    unittest.main()
