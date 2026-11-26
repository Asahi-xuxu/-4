"""Run disjoint inference shards, then verify and merge the entire delivery."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone,timedelta
from pipeline import ROOT, DATA, dump, run_root, sha


def merge(workers, limit, run_dir=ROOT):
    from PIL import Image
    out = run_dir / 'outputs'
    prefix='smoke_' if limit else ''
    expected=list(csv.DictReader((DATA/'manifest.csv').open(encoding='utf-8-sig')))
    if len(expected)!=30000:raise ValueError('Dataset manifest is not complete')
    if limit:expected=expected[:limit]
    results={}
    for i in range(workers):
        suffix=f'_shard{i:02d}of{workers:02d}'
        summary=json.loads((out/(prefix+'summary'+suffix+'.json')).read_text(encoding='utf-8'))
        if not summary['finished']:raise ValueError('Unfinished inference shard')
        delivery=Path(summary['delivery'])
        shard_results={}
        for line in (out/(prefix+'results'+suffix+'.jsonl')).read_text(encoding='utf-8',errors='replace').splitlines():
            if not line:continue
            try:item=json.loads(line)
            except json.JSONDecodeError:continue
            item['_delivery']=delivery;shard_results[item['pair_id']]=item
        if set(shard_results)&set(results):raise ValueError('Duplicate pair_id across workers')
        results.update(shard_results)
    if set(results)!={r['pair_id'] for r in expected}:raise ValueError('Missing/unexpected inference records')
    successful=[];failures=[]
    for n,source in enumerate(expected):
        item=results[source['pair_id']]
        if item['status']!='ok':failures.append(item);continue
        delivery=item['_delivery']
        original=delivery/item['original_path'];generated=delivery/item['anonymized_path']
        if sha(original)!=source['sha256']:raise ValueError(f'Original image mismatch: {source["pair_id"]}')
        with Image.open(generated) as image:
            if image.size!=(512,512) or image.mode!='RGB' or image.format!='PNG':raise ValueError('Invalid generated image format')
            image.verify()
        if limit:
            reference=out/'smoke_delivery'/item['anonymized_path']
            if reference.exists() and sha(reference)!=sha(generated):
                # Float round-off between different CPU thread counts is possible.
                import numpy as np
                with Image.open(reference) as a,Image.open(generated) as b:
                    delta=np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float))
                item['pixel_mean_absolute_difference']=float(delta.mean())
                if delta.mean()>1:raise ValueError('Parallel inference differs materially from serial smoke result')
        successful.append(item)
        if (n+1)%1000==0:print('AUDIT',n+1,'/',len(expected),flush=True)
    if not limit:
        target=run_dir/'delivery/pairs.csv';temp=target.with_suffix('.csv.tmp')
        with temp.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=['pair_id','original_path','anonymized_path']);w.writeheader()
            for row in successful:w.writerow({k:row[k] for k in w.fieldnames})
        temp.replace(target)
        with (out/'failures.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=['pair_id','error']);w.writeheader()
            for row in failures:w.writerow({k:row[k] for k in w.fieldnames})
    summary=dict(finished=True,attempted=len(expected),successful=len(successful),failed=len(failures),
        audit='all IDs covered exactly once; source SHA256 and output PNG CRC/size/mode verified',
        workers=workers,parallel_vs_serial_max_mean_difference=max([r.get('pixel_mean_absolute_difference',0) for r in successful],default=0))
    if not limit:summary['pairs_sha256']=sha(run_dir/'delivery/pairs.csv')
    dump(out/('parallel_smoke_summary.json' if limit else 'summary.json'),summary)
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--merge-only',action='store_true')
    parser.add_argument('--head-segmentation', action='store_true')
    args=parser.parse_args()
    if args.workers<2:raise ValueError('Use pipeline.py for a serial run')
    run_dir = run_root(args.head_segmentation)
    out = run_dir / 'outputs'
    if args.merge_only:return merge(args.workers,args.limit,run_dir)
    out.mkdir(parents=True, exist_ok=True)
    handles=[];processes=[]
    prefix='parallel_smoke' if args.limit else 'full'
    # OS-managed exclusive lock is released even if the parent is interrupted.
    import msvcrt
    lock=(out/(prefix+'.lock')).open('a+b')
    lock.seek(0,2)
    if lock.tell()==0:lock.write(b'0');lock.flush()
    lock.seek(0)
    try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    except OSError:raise RuntimeError('Another run supervisor is already active')
    start=time.monotonic()
    try:
        for i in range(args.workers):
            handle=(out/f'{prefix}_worker{i:02d}.log').open('w',encoding='utf-8');handles.append(handle)
            command=[sys.executable,str(ROOT/'src/pipeline.py'),'run','--shards',str(args.workers),
                '--shard-index',str(i),'--threads','2']
            if args.limit:command.extend(['--limit',str(args.limit)])
            if args.head_segmentation:command.append('--head-segmentation')
            process=subprocess.Popen(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            processes.append(process)
        job=dict(parent_pid=__import__('os').getpid(),pids=[p.pid for p in processes],started=True,finished=False,
            workers=args.workers,total=args.limit or 30000,
            started_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
        dump(out/(prefix+'_job.json'),job)
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in (None,0) for p in processes):raise RuntimeError('Inference worker failed; inspect worker logs')
            attempted=successful=0
            for i in range(args.workers):
                progress=out/(('smoke_' if args.limit else '')+f'progress_shard{i:02d}of{args.workers:02d}.json')
                if progress.exists():
                    try:
                        r=json.loads(progress.read_text(encoding='utf-8'));attempted+=r['attempted'];successful+=r['successful']
                    except (OSError,json.JSONDecodeError):pass
            elapsed=time.monotonic()-start
            dump(out/(prefix+'_status.json'),dict(finished=False,attempted=attempted,successful=successful,
                failed=attempted-successful,total=args.limit or 30000,elapsed_seconds=round(elapsed,1),
                estimated_remaining_seconds=round(elapsed/attempted*((args.limit or 30000)-attempted)) if attempted else None))
            time.sleep(5)
        if any(p.returncode for p in processes):raise RuntimeError('Inference worker failed')
        merge(args.workers,args.limit,run_dir)
        job['finished']=True;dump(out/(prefix+'_job.json'),job)
        final=json.loads((out/('parallel_smoke_summary.json' if args.limit else 'summary.json')).read_text(encoding='utf-8'))
        final['elapsed_seconds']=round(time.monotonic()-start,1)
        dump(out/(prefix+'_status.json'),final)
        print('FINISHED; wall seconds',time.monotonic()-start,flush=True)
    except BaseException:
        for p in processes:
            if p.poll() is None:
                # Windows venv launchers have a second Python process; stop
                # only this owned worker's entire process tree on errors.
                subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
        dump(out/(prefix+'_error.json'),dict(error=str(sys.exc_info()[1]),finished=False))
        raise
    finally:
        for handle in handles:handle.close()


if __name__=='__main__':main()
