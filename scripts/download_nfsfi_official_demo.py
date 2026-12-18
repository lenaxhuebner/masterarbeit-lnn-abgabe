"""Fetch only official processed domains1–5, with resumable ZIP-entry downloads."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import time
import urllib.request
import zlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/nfs_fi/official_demo'
DATA=ROOT/'data/raw/nfs_fi/official_processed_demo'
REPO='MadFrogL/NFS-Fi_A_Wi-Fi_Near-Field_Sensing_Dataset_for_Multi-Person_Activity_Recognition'


def save(name,value):
    p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)


def read_range(url,start,length):
    for attempt in range(6):
        try:
            u=url+f'?download=true&block={start}_{length}&attempt={attempt}'
            req=urllib.request.Request(u,headers={'Range':f'bytes={start}-{start+length-1}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=90) as r:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{start+length-1}/'):
                    raise RuntimeError(f'Range mismatch: HTTP{r.status}')
                b=r.read(length+1)
            if len(b)!=length:raise RuntimeError('Truncated range')
            return b
        except Exception:
            if attempt==5:raise
            time.sleep(min(30,2**attempt))


def main():
    OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    revision_file=OUT/'dataset_revision.json'
    if revision_file.exists():revision=json.loads(revision_file.read_text())['sha']
    else:
        with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{REPO}',timeout=30) as r:d=json.load(r)
        revision=d['sha'];save('dataset_revision.json',dict(repository=REPO,sha=revision))
    url=f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/Proc_Data0-15.zip'
    entries=json.loads((OUT/'zip_entries.json').read_text())
    manifest=[]
    for domain in [1,2,3,4,5]:
        name=f'Domain{domain}_for_py_dataset.mat'
        entry=next(e for e in entries if e['name']==f'Proc_Data0-15/{name}')
        target=DATA/name
        if target.exists():
            crc=0
            with target.open('rb') as f:
                for chunk in iter(lambda:f.read(4*1024**2),b''):crc=zlib.crc32(chunk,crc)
            assert target.stat().st_size==entry['size'] and crc==entry['crc']
        else:
            part=target.with_suffix('.deflate.part')
            received=part.stat().st_size if part.exists() else 0
            assert received<=entry['compressed']
            if shutil.disk_usage(DATA).free < entry['size']+entry['compressed']-received+1024**3:
                raise RuntimeError('Not enough disk for current domain plus 1GiB reserve')
            header=struct.unpack('<4s5H3L2H',read_range(url,entry['offset'],30))
            assert header[0]==b'PK\x03\x04' and header[3]==entry['method']==8
            start=entry['offset']+30+header[-2]+header[-1]
            last=0
            with part.open('ab') as f:
                while received<entry['compressed']:
                    length=min(4*1024**2,entry['compressed']-received)
                    b=read_range(url,start+received,length);f.write(b);f.flush();received+=length
                    save('download_status.json',dict(stage='downloading',domain=domain,received=received,total=entry['compressed'],completed_domains=len(manifest)))
                    if time.monotonic()-last>15:print('DOWNLOAD',name,received,'/',entry['compressed'],flush=True);last=time.monotonic()
            decoder=zlib.decompressobj(-15);crc=0;written=0;digest=hashlib.sha256()
            temporary=target.with_suffix('.mat.part')
            with part.open('rb') as source,temporary.open('wb') as dest:
                for chunk in iter(lambda:source.read(4*1024**2),b''):
                    b=decoder.decompress(chunk);dest.write(b);crc=zlib.crc32(b,crc);digest.update(b);written+=len(b)
                b=decoder.flush();dest.write(b);crc=zlib.crc32(b,crc);digest.update(b);written+=len(b)
            assert decoder.eof and written==entry['size'] and crc==entry['crc']
            temporary.replace(target);part.unlink()
        manifest.append(dict(domain=domain,file=str(target.relative_to(ROOT)),bytes=target.stat().st_size,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),zip_crc32=entry['crc'],archive_entry=entry['name']))
        save('data_manifest.json',dict(dataset_revision=revision,files=manifest))
        print('DOMAIN_READY',domain,flush=True)
    save('download_status.json',dict(stage='completed',domains=[1,2,3,4,5]))


if __name__=='__main__':
    try:main()
    except Exception as e:
        import traceback
        OUT.mkdir(parents=True,exist_ok=True);save('download_status.json',dict(stage='failed',error=repr(e)));traceback.print_exc();raise
