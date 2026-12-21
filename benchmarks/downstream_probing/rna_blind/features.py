"""Fixed-arity structural views for a readout on the frozen corpus."""
import argparse
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RNA_CODE = Path(os.environ.get('STAGE1_RNA_CODE', HERE.parents[1]/'benchmarks/rna'))
sys.path.insert(0,str(RNA_CODE))
N_SLOTS=16
WIDTH=128
ARMS=('batoken','ribosphere_c4','ribosphere_a11','bio2token','continuous')


def norm(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def cube(v, h, n):
    cell=np.clip(np.floor((v+h)/(2*h/n)),0,n-1).astype(int)
    return ((cell[:,0]*n + cell[:,1])*n + cell[:,2])+1


def geometry(x):
    # Full fixed ten-atom backbone. No access to the optional glycosidic anchor.
    x=x[:,:10].astype(float)
    ok=np.isfinite(x).all((1,2))
    x=np.nan_to_num(x)
    n=len(x)
    pos=x[:,2]
    ex=norm(x[:,3]-pos)
    v=x[:,1]-pos
    ey=norm(v-(ex*v).sum(1)[:,None]*ex)
    rot=np.stack((ex,ey,np.cross(ex,ey)),axis=2)
    ok &= np.linalg.det(rot)>.999
    rot[~ok]=np.eye(3)
    # Chain tree with independent roots at missing positions and chain breaks.
    prev=np.maximum(np.arange(n)-1,0)
    attached=ok & ok[prev] & (np.linalg.norm(pos-pos[prev],axis=1)<18)
    attached[0]=False
    parent=np.where(attached,prev,np.arange(n))
    depth=np.arange(n)-np.maximum.accumulate(np.where(~attached,np.arange(n),0))
    frame=rot[parent].transpose(0,2,1) @ rot
    move=np.einsum('nij,ni->nj',rot[parent],pos-pos[parent])
    rv=Rotation.from_matrix(frame).as_rotvec()
    rv[~attached]=0;move[~attached]=0
    tokens=np.zeros((n,N_SLOTS),np.int16)
    tokens[:,0]=attached.astype(int)+1
    tokens[:,1]=np.minimum(depth,255)+1
    tokens[:,2]=cube(rv,np.pi,8)
    tokens[:,3]=cube(move,18.,12)
    torsions=((0,6,1,2),(6,1,2,3),(1,2,3,8),(7,5,4,3),(5,4,3,2),(4,3,2,7),(3,2,7,5),(2,7,5,4))
    for i,(a,b,c,d) in enumerate(torsions,4):
        u=norm(x[:,c]-x[:,b]);v=x[:,a]-x[:,b];v-=np.sum(u*v,1)[:,None]*u
        w=x[:,d]-x[:,c];w-=np.sum(u*w,1)[:,None]*u
        angle=np.arctan2((np.cross(u,v)*w).sum(1),(v*w).sum(1))
        tokens[:,i]=np.floor(((angle+np.pi)%(2*np.pi))*(32/(2*np.pi))).astype(int)+1
    # The continuous control retains intra-residue geometry and inter-residue frame motion.
    local=np.einsum('nki,nij->nkj',x-pos[:,None],rot)
    continuous=np.concatenate([local.reshape(n,30),move,rv],axis=1).astype(np.float32)
    tokens[~ok]=0
    continuous[~ok]=0
    return tokens,continuous,ok


def runs(mask):
    positions=np.flatnonzero(mask)
    for region in np.split(positions,np.flatnonzero(np.diff(positions)!=1)+1):
        for i in range(0,len(region),WIDTH):
            yield region[i:i+WIDTH]


def actual_model(arm,device):
    if arm=='bio2token':
        from bio2_rna import official_runtime
        return official_runtime(Path(os.environ['BIO2_SOURCE']),Path(os.environ['BIO2_DRIVER']),device)
    from tess_ribo import ribo_model
    return ribo_model(arm,device)


def feature(x,arm,model=None,device='cpu'):
    if arm in ('batoken','continuous'):
        codes,cont,ok=geometry(x)
        return (codes if arm=='batoken' else cont),ok
    import torch
    slots={'ribosphere_c4':[2],'ribosphere_a11':list(range(11)),'bio2token':[0,6,1,2,7,3,8,4,9,5]}[arm]
    xyz=x[:,slots]
    ok=np.isfinite(xyz).all((1,2))
    out=np.zeros((len(x),N_SLOTS),dtype=np.int16)
    for ix in runs(ok):
        if not len(ix):continue
        a=xyz[ix].copy()
        if arm=='bio2token':
            a=a.reshape(-1,3)
            a-=a.mean(0)
            ids=model.encode(a).reshape(len(ix),len(slots))
        else:
            t=torch.from_numpy(a)[None].to(device)
            t=t-t.mean((1,2),keepdim=True)
            with torch.inference_mode():
                _,_,z=model.encode(t,preprocess=True)
            ids=z[0].detach().cpu().numpy().reshape(-1,1)
        if np.any(ids<0) or np.any(ids>=4375):raise ValueError('Unexpected official indices')
        out[ix,:ids.shape[1]]=ids+1
    return out,ok


def prepare(input_dir,out_dir,arms,smoke=False,device='cpu',heldout=False):
    rows=json.loads((input_dir/'split.json').read_text())
    for arm in arms:
        model=None if arm in ('batoken','continuous') else actual_model(arm,device)
        for split in (['test'] if heldout else ['train','val']):
            group=[r for r in rows if r['split']==split]
            if smoke:group=group[:3]
            out_dir.mkdir(parents=True,exist_ok=True)
            name=out_dir/(arm+'_'+split+'.zip')
            tmp=name.with_suffix('.part')
            with zipfile.ZipFile(input_dir/(split+'.xyz.zip')) as z,zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as output:
                for row in group:
                    x=np.load(io.BytesIO(z.read(row['id'])),allow_pickle=False)
                    v,m=feature(x,arm,model,device)
                    buf=io.BytesIO()
                    np.savez(buf,v=v,ok=m)
                    output.writestr(row['id'],buf.getvalue())
            tmp.replace(name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('arms',nargs='+',choices=ARMS)
    p.add_argument('--device',default='cpu')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--heldout',action='store_true')
    a=p.parse_args()
    prepare(a.directory,a.output,a.arms,a.smoke,a.device,a.heldout)

