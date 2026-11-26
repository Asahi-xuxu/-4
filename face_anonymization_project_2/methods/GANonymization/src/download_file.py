"""Resumable range downloader using Windows curl certificate validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import time


def download(url, destination, size, sha256=None, workers=4, connection='direct'):
    dest = Path(destination).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        if not sha256 or hashlib.sha256(dest.read_bytes()).hexdigest() == sha256:
            return
    parts = dest.parent / (dest.name + '.parts')
    parts.mkdir(exist_ok=True)
    block = 16 * 1024 * 1024
    count = (size + block - 1) // block

    def fetch(i):
        start, end = i * block, min(size, (i + 1) * block) - 1
        target = parts / f'{i:05d}.part'
        tail=target.with_suffix('.tail')
        headers=target.with_suffix('.headers')
        # Salvage an interrupted curl response before starting another request.
        have=target.stat().st_size if target.exists() else 0
        response=headers.read_text(errors='replace').lower() if headers.exists() else ''
        if tail.exists() and f'content-range: bytes {start+have}-' in response and tail.stat().st_size<=end-start+1-have:
            with target.open('ab') as out,tail.open('rb') as inp:
                while chunk:=inp.read(1024*1024):out.write(chunk)
            tail.unlink()
        if target.exists() and target.stat().st_size == end - start + 1:
            return i
        for attempt in range(12):
            have=target.stat().st_size if target.exists() else 0
            if have==end-start+1:return i
            if have>end-start+1:raise RuntimeError('Oversized range file')
            tail=target.with_suffix('.tail')
            headers=target.with_suffix('.headers')
            proxy_args=['--noproxy','*'] if connection=='direct' else []
            result = subprocess.run(['curl.exe', *proxy_args, '--ssl-revoke-best-effort',
                '-sS', '-L', '--fail', '--connect-timeout', '25', '--max-time', '240',
                '--range', f'{start+have}-{end}', '-D',str(headers),'-o', str(tail), url], capture_output=True)
            response=headers.read_text(errors='replace').lower() if headers.exists() else ''
            if tail.exists() and f'content-range: bytes {start+have}-' in response and tail.stat().st_size<=end-start+1-have:
                with target.open('ab') as out,tail.open('rb') as inp:
                    while chunk:=inp.read(1024*1024):out.write(chunk)
                tail.unlink()
            if target.exists() and target.stat().st_size == end-start+1:
                return i
            print(f'retry part={i} attempt={attempt+1}: {result.stderr.decode(errors="replace")[-250:]}', flush=True)
            time.sleep(2)
        raise RuntimeError(f'Failed range {start}-{end}: {url}')

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, i) for i in range(count)]
        for n, future in enumerate(as_completed(futures), 1):
            future.result()
            print(f'{dest.name}: {n}/{count} ranges complete', flush=True)
    temporary = dest.with_name(dest.name + '.assembling')
    digest = hashlib.sha256()
    with temporary.open('wb') as out:
        for i in range(count):
            with (parts / f'{i:05d}.part').open('rb') as source:
                while chunk := source.read(1024*1024):
                    digest.update(chunk)
                    out.write(chunk)
    if temporary.stat().st_size != size or (sha256 and digest.hexdigest() != sha256):
        raise RuntimeError('Size/SHA256 verification failed')
    temporary.replace(dest)
    dest.with_name(dest.name+'.sha256').write_text(digest.hexdigest()+'\n', encoding='ascii')
    print('VERIFIED', dest, digest.hexdigest(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('url'); p.add_argument('destination'); p.add_argument('--size', required=True, type=int)
    p.add_argument('--sha256'); p.add_argument('--workers', type=int, default=4)
    p.add_argument('--connection',choices=['direct','default'],default='direct')
    a=p.parse_args()
    download(a.url, a.destination, a.size, a.sha256, a.workers,a.connection)
