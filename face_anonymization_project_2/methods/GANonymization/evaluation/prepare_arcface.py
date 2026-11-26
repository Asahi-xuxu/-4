import io
import shutil
from pathlib import Path
from zipfile import ZipFile

evaluation_dir = Path(__file__).resolve().parent
out = evaluation_dir / 'models' / 'buffalo_l'
out.mkdir(parents=True, exist_ok=True)
bundle = evaluation_dir.parents[2] / '人脸身份识别' / 'identity_handoff_full.zip'
with ZipFile(bundle) as handoff, ZipFile(io.BytesIO(handoff.read('models/buffalo_l.zip'))) as models:
    for name in ('det_10g.onnx', 'w600k_r50.onnx'):
        with models.open(name) as source, (out / name).open('wb') as dest:
            shutil.copyfileobj(source, dest)
        print(name, (out / name).stat().st_size)
