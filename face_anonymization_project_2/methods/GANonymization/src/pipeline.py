"""Full CelebA-HQ inference, with upstream architecture and RetinaFace/FaceMesh preprocessing."""
import argparse
import ast
import csv
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / 'CelebA-HQ'
OUT = ROOT / 'outputs'
REVISION = '7ecc6a45edfb5483ccf2f7df1035d298ffe7c76b'
UPSTREAM = '7dbe45e3b172670ff59be982c662749165ab5ced'


def run_root(head_segmentation):
    return ROOT / 'head_segmentation_run' if head_segmentation else ROOT


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(4*1024*1024): digest.update(chunk)
    return digest.hexdigest()


def prepare(args):
    from download_file import download
    from PIL import Image
    import pyarrow.parquet as pq
    meta = json.loads((ROOT/'hf_dataset_info.json').read_text(encoding='utf-8'))
    assert meta['sha'] == REVISION
    shards = [f for f in meta['siblings'] if f['rfilename'].endswith('.parquet')]
    assert len(shards) == 7
    (DATA/'images').mkdir(parents=True, exist_ok=True)
    manifest = DATA/'manifest.csv'
    temp = manifest.with_suffix('.csv.tmp')
    index = 0
    dimensions = {}
    with temp.open('w', newline='', encoding='utf-8-sig') as f:
        fields=['pair_id','original_path','width','height','sha256','source_shard','source_row','source_image_path']
        writer=csv.DictWriter(f, fieldnames=fields);writer.writeheader()
        for info in shards:
            name=Path(info['rfilename']).name
            path=DATA/'downloads'/name
            url=f'https://hf-mirror.com/datasets/jxie/celeba-hq/resolve/{REVISION}/{info["rfilename"]}?download=true'
            download(url,path,info['size'],info['lfs']['sha256'],args.workers)
            parquet=pq.ParquetFile(path)
            shard_row=0
            for batch in parquet.iter_batches(batch_size=32, columns=['image']):
                for item in batch.column(0).to_pylist():
                    payload=item['bytes']
                    with Image.open(io.BytesIO(payload)) as image:
                        image.load()
                        width,height=image.size
                        if width != height or width < 512:
                            raise RuntimeError(f'Mirror does not meet requested resolution: {width}x{height}; stop before accepting it')
                        ext={'JPEG':'.jpg','PNG':'.png'}.get(image.format)
                        if not ext: raise ValueError('Unexpected source encoding')
                    pair_id=f'chq_{index:05d}'
                    target=DATA/'images'/(pair_id+ext)
                    digest=hashlib.sha256(payload).hexdigest()
                    if not target.exists() or sha(target)!=digest: target.write_bytes(payload)
                    writer.writerow(dict(pair_id=pair_id,original_path=target.relative_to(DATA).as_posix(),
                        width=width,height=height,sha256=digest,source_shard=name,source_row=shard_row,
                        source_image_path=item.get('path') or ''))
                    dimensions[f'{width}x{height}']=dimensions.get(f'{width}x{height}',0)+1
                    index+=1;shard_row+=1
            f.flush()
            dump(OUT/'data_progress.json',dict(extracted=index,last_shard=name,dimensions=dimensions))
            print('EXTRACTED',index,dimensions,flush=True)
    if index!=30000: raise RuntimeError(f'Expected 30000, found {index}')
    temp.replace(manifest)
    dump(DATA/'dataset_info.json',dict(source='https://huggingface.co/datasets/jxie/celeba-hq',
        mirror='https://hf-mirror.com/datasets/jxie/celeba-hq',revision=REVISION,count=index,
        dimensions=dimensions,manifest_sha256=sha(manifest),
        note='Public third-party CelebA-HQ mirror; original encoded image bytes preserved. Mirror train/validation labels are not a new experimental split. Source shard/row retained.'))


def generator():
    import torch
    from torch import nn
    # Compile ONLY the three original architecture classes; avoid importing the
    # unrelated training/evaluation dependencies in upstream's module.
    source=ROOT/'upstream/lib/models/pix2pix.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    names={'UNetDown','UNetUp','GeneratorUNet'}
    selected=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in names]
    assert len(selected)==3
    namespace={'torch':torch,'nn':nn}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(source),'exec'),namespace)
    return namespace['GeneratorUNet']()


def read_image(path):
    import cv2
    import numpy as np
    image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None: raise ValueError('Unreadable input image')
    return image


def resize_pad(pic):
    import numpy as np
    from PIL import Image
    image=Image.fromarray(pic)
    if image.size!=(512,512):
        ratio=min(512/image.width,512/image.height)
        resized=image.resize((int(ratio*image.width),int(ratio*image.height)),Image.Resampling.LANCZOS)
        image=Image.new('RGB',(512,512));image.paste(resized,((512-resized.width)//2,(512-resized.height)//2))
    return np.array(image)


def mediapipe_resources(mp):
    # MediaPipe 0.10's native Windows file reader cannot open Chinese paths.
    # Keep code/data in the project; copy only immutable graph/model resources
    # into the user's ASCII temp directory and point SolutionBase at that root.
    import mediapipe.python.solution_base as solution_base
    if os.name=='nt' and not str(Path(mp.__file__).parent).isascii():
        resource_root=Path(tempfile.gettempdir())/f'ganonymization_mediapipe_{mp.__version__}_{os.getpid()}'
        if not str(resource_root).isascii():raise RuntimeError('An ASCII TEMP directory is needed by MediaPipe')
        shutil.copytree(Path(mp.__file__).parent/'modules',resource_root/'mediapipe/modules',
                        dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        solution_base.__file__=str(resource_root/'mediapipe/python/solution_base.py')
        print('MediaPipe resource compatibility cache:',resource_root,flush=True)


def run(args):
    # TensorFlow RetinaFace runs on CPU on native Windows. Limit its threads so
    # it does not compete excessively with the CUDA generator.
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    os.environ.setdefault('OMP_NUM_THREADS',str(args.threads))
    os.environ.setdefault('TF_NUM_INTRAOP_THREADS',str(args.threads))
    os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
    os.environ.setdefault('DEEPFACE_HOME',str(ROOT/'checkpoints'))
    import cv2
    import mediapipe as mp
    import numpy as np
    from PIL import Image
    import torch
    from retinaface import RetinaFace
    run_dir = run_root(args.head_segmentation)
    out = run_dir / 'outputs'
    segmenter = None
    mediapipe_resources(mp)
    torch.set_num_threads(args.threads)
    # Detect missing/corrupt detector weights once, before processing samples.
    detector_weights=ROOT/'checkpoints/.deepface/weights/retinaface.h5'
    if not detector_weights.exists() or detector_weights.stat().st_size!=118667368:
        raise RuntimeError('RetinaFace weights are not completely downloaded')
    RetinaFace.build_model()
    if not torch.cuda.is_available() and args.device.startswith('cuda'):
        raise RuntimeError('CUDA is not available')
    if args.head_segmentation:
        segmentation_repo = ROOT / 'upstream-head-segmentation'
        segmentation_checkpoint = ROOT / 'checkpoints/head_segmentation.ckpt'
        if not segmentation_checkpoint.is_file():
            raise FileNotFoundError(segmentation_checkpoint)
        sys.path.insert(0, str(segmentation_repo))
        from head_segmentation import HumanHeadSegmentationPipeline
        segmenter = HumanHeadSegmentationPipeline(
            model_path=str(segmentation_checkpoint), device=torch.device(args.device)
        )
    checkpoint=ROOT/'checkpoints/GANonymization_25.ckpt'
    if checkpoint.stat().st_size!=687127579:raise ValueError('Incomplete official checkpoint')
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    state={k[len('generator.'):]:v for k,v in weights['state_dict'].items() if k.startswith('generator.')}
    model=generator();model.load_state_dict(state,strict=True);model.to(args.device).eval()
    del weights,state
    manifest=DATA/'manifest.csv'
    if args.limit and not manifest.exists():manifest=DATA/'manifest.csv.tmp'
    with manifest.open(encoding='utf-8-sig') as stream:
        reader=csv.DictReader(stream)
        records=list(itertools.islice(reader,args.limit)) if args.limit else list(reader)
    if not args.limit and len(records)!=30000: raise ValueError('Full dataset manifest must contain 30000 images')
    if args.limit and len(records)!=args.limit:raise ValueError('Not enough prepared samples for smoke check')
    if not 0<=args.shard_index<args.shards:raise ValueError('Invalid shard index')
    records=[row for i,row in enumerate(records) if i%args.shards==args.shard_index]
    suffix=f'_shard{args.shard_index:02d}of{args.shards:02d}' if args.shards>1 else ''
    prefix='smoke_' if args.limit else ''
    delivery=run_dir/('delivery' if not args.limit else 'outputs/smoke_delivery'+suffix)
    for folder in ['original','anonymized']: (delivery/folder).mkdir(parents=True,exist_ok=True)
    done_path=out/(prefix+'results'+suffix+'.jsonl')
    config=dict(upstream_commit=UPSTREAM,checkpoint_sha256=sha(checkpoint),device=args.device,
        input_size=512,preprocessing='official RetinaFace.extract_faces(align=True), zero-padding/LANCZOS, FaceMesh478 white single pixels',
        multiple_faces='reject ambiguous multiple detections',no_landmarks='failure, do not substitute average face',
        output='RGB PNG 512x512',generator='unmodified upstream GeneratorUNet, eval(), float32',
        threads=args.threads,shard_index=args.shard_index,shards=args.shards,
        selected_records_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode('utf-8')).hexdigest())
    if segmenter is not None:
        config['preprocessing'] = (
            'RetinaFace crop/align, zero-padding/LANCZOS, head U-Net black background, FaceMesh478 white single pixels'
        )
        config['head_segmentation_sha256'] = sha(segmentation_checkpoint)
        config['head_segmentation_source'] = {
            name: sha(segmentation_repo / 'head_segmentation' / name)
            for name in ('segmentation_pipeline.py', 'model.py', 'image_processing.py')
        }
    config_path=run_dir/'configs'/(('smoke_run' if args.limit else 'full_run')+suffix+'.json')
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8'))!=config:
        raise ValueError('Run configuration changed; use a separate run directory')
    dump(config_path,config)
    completed={}
    if done_path.exists():
        saved=done_path.read_text(encoding='utf-8',errors='replace')
        for line in saved.splitlines():
            try:r=json.loads(line);completed[r['pair_id']]=r
            except json.JSONDecodeError:continue
        if saved and not saved.endswith('\n'):
            with done_path.open('a',encoding='utf-8') as log:log.write('\n')
    start=time.monotonic()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,refine_landmarks=True,
            min_detection_confidence=.5) as mesh, torch.inference_mode(), done_path.open('a',encoding='utf-8') as log:
        for i,row in enumerate(records):
            pid=row['pair_id'];source=DATA/row['original_path']
            prior=completed.get(pid)
            if prior and (prior['status']!='ok' or (delivery/prior['anonymized_path']).exists()):continue
            tick=time.monotonic()
            result=dict(pair_id=pid,status='error',error='',original_path='',anonymized_path='')
            try:
                bgr=read_image(source)
                faces=RetinaFace.extract_faces(bgr,align=True)
                if len(faces)!=1:raise ValueError(f'Expected one face, detected {len(faces)}')
                aligned=resize_pad(faces[0][:,:,::-1])
                face=aligned
                if segmenter is not None:
                    face = aligned * segmenter.predict(aligned)[:, :, None]
                detection=mesh.process(cv2.cvtColor(face,cv2.COLOR_BGR2RGB))
                if not detection.multi_face_landmarks:raise ValueError('No facial landmarks detected')
                points=np.zeros_like(face)
                mp.solutions.drawing_utils.draw_landmarks(points,detection.multi_face_landmarks[0],
                    landmark_drawing_spec=mp.solutions.drawing_utils.DrawingSpec(color=(255,255,255),thickness=1,circle_radius=0))
                tensor=torch.from_numpy(points.copy()).permute(2,0,1).float().div(127.5).sub(1).unsqueeze(0).to(args.device)
                predicted=model(tensor)[0].cpu().clamp(-1,1).add(1).div(2)
                # Match torchvision ToPILImage's uint8 conversion.
                rgb=(predicted.permute(1,2,0).numpy()*255).astype(np.uint8)
                dest=delivery/'anonymized'/(pid+'.png')
                temporary=dest.with_suffix('.tmp.png');Image.fromarray(rgb).save(temporary);temporary.replace(dest)
                original=delivery/'original'/(pid+source.suffix)
                if not original.exists():
                    shutil.copyfile(source,original)
                result.update(status='ok',original_path=original.relative_to(delivery).as_posix(),
                    anonymized_path=dest.relative_to(delivery).as_posix())
                if i<12:
                    panels = [cv2.cvtColor(face, cv2.COLOR_BGR2RGB), points, rgb]
                    if segmenter is not None:
                        panels.insert(0, cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
                    panel = Image.new('RGB', (512 * len(panels), 512))
                    for j, img in enumerate(panels):
                        panel.paste(Image.fromarray(img), (j * 512, 0))
                    comparisons = out / ('smoke_comparisons' if args.limit and segmenter is not None else 'comparisons')
                    comparisons.mkdir(exist_ok=True)
                    panel.save(comparisons / (pid + '.png'))
            except (ValueError,OSError,RuntimeError) as exc:
                result['error']=f'{type(exc).__name__}: {exc}'
            result['seconds']=round(time.monotonic()-tick,4)
            completed[pid]=result;log.write(json.dumps(result,ensure_ascii=False)+'\n');log.flush()
            if (i+1)%25==0 or i==len(records)-1:
                dump(out/(prefix+'progress'+suffix+'.json'),
                    dict(attempted=len(completed),total=len(records),successful=sum(r['status']=='ok' for r in completed.values()),
                    last_pair=pid,elapsed_session_seconds=round(time.monotonic()-start,1)))
                print('PROGRESS',i+1,'/',len(records),'ok=',sum(r['status']=='ok' for r in completed.values()),flush=True)
    rows=[completed[r['pair_id']] for r in records]
    successful=[r for r in rows if r['status']=='ok']
    pairs_target=out/(prefix+'pairs'+suffix+'.csv') if args.shards>1 else delivery/'pairs.csv'
    temp=pairs_target.with_suffix('.csv.tmp')
    with temp.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['pair_id','original_path','anonymized_path']);writer.writeheader()
        for r in successful:writer.writerow({k:r[k] for k in writer.fieldnames})
    temp.replace(pairs_target)
    with (out/(prefix+'failures'+suffix+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['pair_id','error']);writer.writeheader()
        for r in rows:
            if r['status']!='ok':writer.writerow({k:r[k] for k in writer.fieldnames})
    summary=dict(attempted=len(rows),successful=len(successful),failed=len(rows)-len(successful),
        pairs_sha256=sha(pairs_target),finished=True,delivery=str(delivery))
    dump(out/(prefix+'summary'+suffix+'.json'),summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def doctor(args):
    import torch,mediapipe,cv2,pyarrow,tensorflow
    print(sys.executable,sys.version)
    print('torch',torch.__version__,'CUDA',torch.cuda.is_available())
    print('MediaPipe',mediapipe.__version__,'OpenCV',cv2.__version__,'PyArrow',pyarrow.__version__,'TensorFlow',tensorflow.__version__)
    if torch.cuda.is_available():print(torch.cuda.get_device_name(0),(torch.ones(1,device='cuda')+1).item())
    assert hasattr(mediapipe,'solutions')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True)
    a=sub.add_parser('prepare');a.add_argument('--workers',type=int,default=4);a.set_defaults(func=prepare)
    a=sub.add_parser('run');a.add_argument('--limit',type=int,default=0);a.add_argument('--device',default='cuda:0')
    a.add_argument('--shards',type=int,default=1);a.add_argument('--shard-index',type=int,default=0)
    a.add_argument('--threads',type=int,default=4);a.set_defaults(func=run)
    a.add_argument('--head-segmentation', action='store_true')
    a=sub.add_parser('doctor');a.set_defaults(func=doctor)
    args=p.parse_args();args.func(args)
