"""Single-stream, resumable acquisition of the frozen official CATH archive."""
import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from native_assets import HERE, OFFICIAL, shabytes, shafile
from repair_cath_archive import CONTENT_RANGE, inspect, ledger, read_range, span, validate_members

def retry_seconds(value, now):
    if not value:return 0
    try:return max(0,int(value))
    except ValueError:
        try:return max(0,parsedate_to_datetime(value).timestamp()-now)
        except (ValueError,TypeError,OverflowError):return 0

def get_window(response,start,stop,total):
    if response.headers.get('Content-Encoding','identity').lower()!='identity':
        raise ValueError('server changed content encoding')
    if response.status==200:
        if response.headers.get('Content-Length')!=str(total):
            raise ValueError('non-range response did not identify the full pinned object')
        return 0,total
    match=CONTENT_RANGE.fullmatch(response.headers.get('Content-Range',''))
    if response.status!=206 or not match:raise ValueError('missing byte range on response')
    lo,hi,size=map(int,match.groups())
    if lo!=start or hi<lo or hi>=stop or size!=total:
        raise ValueError(f'server returned {match.group()} for requested {start}-{stop-1}/{total}')
    return lo,hi+1

class ChunkMismatch(ValueError):
    pass

def check_end(stage,m,position):
    i=(position-1)//m['chunk_bytes'];lo,hi=span(m,i)
    if position==hi and shabytes(read_range(stage,lo,hi-lo))!=m['chunks_sha256'][i]:
        # Roll back only this job's own unverified bytes. All historical inputs are read-only.
        with stage.open('r+b') as f:f.truncate(lo)
        raise ChunkMismatch(f'checksum failed at chunk {i}; discarded unverified staging suffix')

def receive(m,stage,start,stop,opener,speed,clock,sleep):
    req=urllib.request.Request(OFFICIAL+f'?stage6_serial={start}-{stop-1}',
          headers={'Range':f'bytes={start}-{stop-1}','Accept-Encoding':'identity','User-Agent':'batoken-CATH-archive/1'})
    with opener(req,timeout=120) as reply,stage.open('ab') as out:
        cur,end=get_window(reply,start,stop,m['byte_length']);began=clock();nread=0
        # A server is allowed to ignore Range. This path checks length, discards the
        # already-verified prefix and validates downloaded chunks against the local release.
        target=min(end,stop)
        while cur<target:
            step=m['chunk_bytes']-(cur%m['chunk_bytes'])
            if cur<start:step=min(step,start-cur)
            data=reply.read(min(1<<20,step,target-cur))
            if not data:raise OSError(f'premature EOF at byte {cur}')
            if cur>=start:
                out.write(data);out.flush()
                check_end(stage,m,cur+len(data))
            cur+=len(data);nread+=len(data)
            if speed:
                remaining=nread/speed-(clock()-began)
                if remaining>0:sleep(remaining)

def acquire(m,candidates,parts,work,dest,*,opener=urllib.request.urlopen,speed=8<<20,
            gap=3,retries=8,sleep=time.sleep,clock=time.monotonic,wall=time.time):
    work.mkdir(parents=True,exist_ok=True)
    stage=work/'verified-prefix.partial'
    if dest.is_file():
        if shafile(dest)!=m['sha256']:raise ValueError('an existing archive has different contents; preserved')
        return dict(sources={str(dest):{'bytes':dest.stat().st_size,'verified_chunks':m['chunk_count']}},
                    reused_chunks=m['chunk_count'],downloaded_chunks=0,bytes=m['byte_length'],sha256=m['sha256'])
    if not stage.exists():stage.touch(exist_ok=False)
    valid,sources=inspect(m,[stage,*candidates],parts)
    n=stage.stat().st_size
    invalid=next((i for i in range(m['chunk_count']) if n>=span(m,i)[1]
                  and shabytes(read_range(stage,span(m,i)[0],span(m,i)[1]-span(m,i)[0]))!=m['chunks_sha256'][i]),None)
    if invalid is not None or n>m['byte_length']:
        with stage.open('r+b') as f:f.truncate(span(m,invalid)[0] if invalid is not None else m['byte_length'])
        valid,sources=inspect(m,[stage,*candidates],parts)
    received=set();requested=0;failures=0;seeded=set()
    state=work/'not_before.json'
    def cool_until(timestamp):
        tmp=work/'not_before.tmp';tmp.write_text(json.dumps({'timestamp':timestamp}));os.replace(tmp,state)
    while stage.stat().st_size<m['byte_length']:
        pos=stage.stat().st_size;i=pos//m['chunk_bytes'];lo,hi=span(m,i)
        if i in valid:
            src,off=valid[i];data=read_range(src,off,hi-lo)
            if shabytes(data)!=m['chunks_sha256'][i]:raise ValueError('source file changed during repair')
            with stage.open('r+b') as f:f.seek(lo);f.write(data)
            continue
        if pos==lo and i not in seeded:
            seeded.add(i)
            # Previous downloader may have stopped mid-block. Its suffix remains
            # provisional until its entire 8 MiB block matches the frozen ledger.
            partial=[p for p in candidates if p.is_file() and lo<p.stat().st_size<hi]
            if partial:
                src=max(partial,key=lambda p:p.stat().st_size)
                with stage.open('ab') as f:f.write(read_range(src,lo,src.stat().st_size-lo))
                pos=stage.stat().st_size
        end=next((span(m,k)[0] for k in range(i+1,m['chunk_count']) if k in valid),m['byte_length'])
        if state.exists():
            cooldown=json.loads(state.read_text())['timestamp']-wall()
            if cooldown>0:
                print(f'waiting {cooldown:.1f}s before contacting CATH',flush=True);sleep(cooldown)
        requested+=1;cool_until(wall()+gap)
        print(f'GET {pos}–{end-1} of {m["byte_length"]} (single stream)',flush=True)
        try:
            receive(m,stage,pos,end,opener,speed,clock,sleep)
        except (urllib.error.HTTPError,urllib.error.URLError,OSError,http.client.HTTPException,ChunkMismatch) as exc:
            if isinstance(exc,urllib.error.HTTPError):
                status=exc.code;header=(exc.headers or {}).get('Retry-After')
                exc.close()
                if status not in (408,425,429,500,502,503,504):raise
                delay=max(retry_seconds(header,wall()),60 if status==429 else 4)
            else:delay=4
            if stage.stat().st_size//m['chunk_bytes']>pos//m['chunk_bytes']:failures=0
            failures+=1
            delay=max(delay,min(900,8*(2**min(failures-1,7))))
            cool_until(wall()+delay)
            print(f'{type(exc).__name__} {exc}; resume in {delay:.1f}s',flush=True)
            if failures>=retries:raise
        else:failures=0
        after=stage.stat().st_size
        received.update(k for k in range(i,m['chunk_count']) if span(m,k)[1]<=after and k not in valid)
    if stage.stat().st_size!=m['byte_length'] or shafile(stage)!=m['sha256']:
        raise ValueError('final archive length or SHA-256 mismatch')
    # Hard link is atomic and cannot replace any existing destination.
    try:os.link(stage,dest)
    except FileExistsError:
        if shafile(dest)!=m['sha256']:raise
    return dict(sources=sources,reused_chunks=m['chunk_count']-len(received),downloaded_chunks=len(received),
                bytes=m['byte_length'],sha256=m['sha256'],http_requests=requested)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mib-per-second',type=float,default=8)
    parser.add_argument('--candidate',type=Path,action='append',default=[])
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    if args.mib_per_second<=0:parser.error('rate must be positive')
    work=HERE/'cath_serial';work.mkdir(exist_ok=True)
    with (work/'job.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=HERE/'official_cath_s40.pdb.tgz'
        candidates=[*args.candidate,HERE/'official_cath_s40.pdb.incomplete',HERE/'official_cath_s40.pdb.tgz.incomplete',HERE.parents[2]/'data/raw/cath-S40.pdb.tgz']
        receipt=acquire(ledger(),list(dict.fromkeys(candidates)),HERE/'cath_repair_parts',work,dest,speed=args.mib_per_second*(1<<20))
        receipt.update(validate_members(dest,not args.verify_only))
        name='archive_repair_validation.json' if args.verify_only else 'archive_repair_receipt.json'
        target=HERE/name
        if target.exists():
            original=json.loads(target.read_text())
            if any(original.get(k)!=receipt[k] for k in ['sha256','verified_domains','domain_manifest_sha256']):raise ValueError('existing receipt conflicts')
        else:
            temp=work/name
            temp.write_text(json.dumps(receipt,indent=2)+'\n')
            os.link(temp,target)
        print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
