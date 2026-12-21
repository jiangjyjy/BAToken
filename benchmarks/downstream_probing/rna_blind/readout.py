"""Train identical non-autoregressive residue classifiers. Export aggregate scores only."""
import argparse
import copy
import io
import json
import math
import subprocess
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import ARMS,N_SLOTS,WIDTH

SEEDS=(19,37,73)
BATCH=24
EPOCHS=3


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(4376,6,padding_idx=0)
        self.project=nn.Linear(N_SLOTS*6+36,48)
        self.position=nn.Embedding(WIDTH,48)
        layer=nn.TransformerEncoderLayer(48,4,128,dropout=.1,batch_first=True,activation='gelu')
        self.stack=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.out=nn.Linear(48,4)

    def forward(self,x,mask,continuous):
        shape=(*x.shape[:2],)
        if continuous:
            codes=torch.zeros((*shape,N_SLOTS),device=x.device,dtype=torch.long)
            c=x
        else:
            codes=x.long()
            c=torch.zeros((*shape,36),device=x.device)
        h=self.project(torch.cat([self.embed(codes).flatten(-2),c],-1))
        return self.out(self.stack(h+self.position(torch.arange(x.shape[1],device=x.device)),src_key_padding_mask=~mask))


class Dataset:
    def __init__(self,data,features,split):
        self.rows=[r for r in json.loads((data/'split.json').read_text()) if r['split']==split]
        self.x={k:[] for k in ARMS};self.ok={k:[] for k in ARMS}
        self.labels=[];self.windows=[]
        available={k:zipfile.ZipFile(features/(k+'_'+split+'.zip')) for k in ARMS}
        try:
            with zipfile.ZipFile(data/(split+'.labels.zip')) as labels:
                for i,row in enumerate(self.rows):
                    uid=row['id'];y=np.load(io.BytesIO(labels.read(uid)),allow_pickle=False).astype(int)
                    self.labels.append(y)
                    for k,z in available.items():
                        with np.load(io.BytesIO(z.read(uid)),allow_pickle=False) as f:
                            self.x[k].append(f['v']);self.ok[k].append(f['ok'])
                            if f['ok'].shape!=y.shape:raise ValueError(uid)
                    for start in range(0,len(y),WIDTH):self.windows.append((i,start,min(start+WIDTH,len(y))))
        finally:
            for z in available.values():z.close()
        self.common=[(y>=0)&np.logical_and.reduce([self.ok[k][i] for k in ARMS]) for i,y in enumerate(self.labels)]
        self.train_windows=[w for w in self.windows if self.common[w[0]][w[1]:w[2]].any()]

    def batch(self,windows,arm,device,common=True):
        L=max(b-a for i,a,b in windows)
        width=36 if arm=='continuous' else N_SLOTS
        x=np.zeros((len(windows),L,width),np.float32 if arm=='continuous' else np.int64)
        y=np.full((len(windows),L),-100,np.int64);mask=np.zeros(y.shape,bool)
        for n,(i,a,b) in enumerate(windows):
            x[n,:b-a]=self.x[arm][i][a:b]
            eligible=(self.common[i] if common else self.ok[arm][i])[a:b] & (self.labels[i][a:b]>=0)
            y[n,:b-a]=np.where(eligible,self.labels[i][a:b],-100)
            mask[n,:b-a]=True
        return tuple(torch.from_numpy(t).to(device) for t in (x,y,mask))


@torch.inference_mode()
def evaluate(ds,arm,model,device,prior=None):
    # Per-chain sufficient statistics. Neither class predictions nor logits are written to disk.
    stats=np.zeros((2,len(ds.rows),17))
    if model is not None:model.eval()
    for off in range(0,len(ds.windows),BATCH):
        batch=ds.windows[off:off+BATCH];x,y,mask=ds.batch(batch,arm,device,common=False)
        logp=(model(x,mask,arm=='continuous').log_softmax(-1) if model is not None else
              torch.tensor(np.log(prior),device=device).expand(*y.shape,4)).cpu().numpy()
        for n,(i,a,b) in enumerate(batch):
            nat=ds.labels[i][a:b]
            for j,valid in enumerate((ds.common[i][a:b],ds.ok[arm][i][a:b]&(nat>=0) if model is not None else nat>=0)):
                target=nat[valid];log=logp[n,:b-a][valid]
                if len(target):
                    stats[j,i,:16]+=np.bincount(4*target+log.argmax(1),minlength=16)
                    stats[j,i,16]-=log[np.arange(len(target)),target].sum(dtype=np.float64)
    return stats


def metrics(arr):
    cm=arr[:,:16].reshape(-1,4,4)
    total=cm.sum((1,2));v=total>0
    if not v.any():raise ValueError('no scored bases')
    c=cm.sum(0);a=np.diag(c);den=c.sum(1)+c.sum(0)
    return dict(bases=int(c.sum()),chains=int(v.sum()),recovery=float(a.sum()/c.sum()),
                chain_macro=float(np.mean(cm.trace(axis1=1,axis2=2)[v]/total[v])),
                macro_f1=float(np.divide(2*a,den,out=np.zeros(4),where=den>0).mean()),
                ppl=float(np.exp(arr[:,16].sum()/c.sum())))


def train_one(ds,val,arm,seed,device,smoke):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Head().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0006)
    best=None;loss_best=float('inf');log=[]
    for epoch in range(1 if smoke else EPOCHS):
        model.train()
        windows=[ds.train_windows[j] for j in rng.permutation(len(ds.train_windows))]
        for i in range(0,len(windows),BATCH):
            x,y,mask=ds.batch(windows[i:i+BATCH],arm,device)
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x,mask,arm=='continuous').transpose(1,2),y,ignore_index=-100)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        score=metrics(evaluate(val,arm,model,device)[0])['ppl']
        log.append(score)
        if score<loss_best:best=copy.deepcopy(model.cpu().state_dict());loss_best=score;model.to(device)
    return best,log


def launch(data,features,out,device,smoke):
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    ds=Dataset(data,features,'train');val=Dataset(data,features,'val')
    if not ds.train_windows or not val.train_windows: raise ValueError('empty common smoke or training set')
    train_y=np.concatenate([y[ok] for y,ok in zip(ds.labels,ds.common)])
    prior=(np.bincount(train_y,minlength=4)+1)/(len(train_y)+4)
    seeds=(19,) if smoke else SEEDS
    chosen={};hist={}
    for arm in ARMS:
        for seed in seeds:
            chosen[arm,seed],hist[f'{arm}/{seed}']=train_one(ds,val,arm,seed,device,smoke)
            print('validated',arm,seed,hist[f'{arm}/{seed}'],flush=True)
    # Hyperparameters and all chosen checkpoints are frozen before scoring held-out data.
    (out/'validation.json').write_text(json.dumps(hist,indent=2))
    if not smoke:
        subprocess.run(['bash','heldout.sh',str(data),str(features)],check=True)
    test=val if smoke else Dataset(data,features,'test')
    stats={};table={}
    for arm in (*ARMS,'majority'):
        replicates=[]
        for seed in seeds:
            model=None
            if arm!='majority':
                model=Head().to(device);model.load_state_dict(chosen[arm,seed])
            replicates.append(evaluate(test,arm if arm!='majority' else 'batoken',model,device,prior))
        stats[arm]=np.stack(replicates)
        table[arm]=[dict(common=metrics(a[0]),available=metrics(a[1])) for a in replicates]
    names=('recovery','chain_macro','macro_f1','ppl')
    intervals={}
    for group in ('cluster','component'):
        keys=sorted({r[group] for r in test.rows})
        groups=[np.array([i for i,r in enumerate(test.rows) if r[group]==g]) for g in keys]
        rng=np.random.default_rng(1121)
        # Aggregate each block sufficient stats once. Chain macro needs its own numerator.
        summary={}
        for arm,v in stats.items():
            vectors=[]
            for rep in v:
                arr=rep[0];cm=arr[:,:16].reshape(-1,4,4);size=cm.sum((1,2));alive=size>0
                accuracy=np.divide(cm.trace(axis1=1,axis2=2),size,out=np.zeros(len(size)),where=alive)
                per=np.c_[arr,accuracy,alive]
                vectors.append(np.stack([per[g].sum(0) for g in groups]))
            summary[arm]=np.stack(vectors)
        def metric_samples(x):
            cm=x[:,:,:16].reshape(*x.shape[:2],4,4);diag=cm.diagonal(axis1=-2,axis2=-1)
            den=cm.sum(-1)+cm.sum(-2);n=cm.sum((-1,-2))
            return np.stack([diag.sum(-1)/n,x[:,:,17]/x[:,:,18],
                np.divide(2*diag,den,out=np.zeros_like(diag),where=den>0).mean(-1),
                np.exp(x[:,:,16]/n)],axis=-1).mean(0)
        if len(keys)<2:continue
        values={k:[] for k in table}
        for _ in range(4 if smoke else 40):
            counts=rng.multinomial(len(keys),np.full(len(keys),1/len(keys)),size=50)
            for arm,arr in summary.items():values[arm].extend(metric_samples(np.einsum('bg,sgk->sbk',counts,arr)))
        intervals[group]={}
        for arm in table:
            diff=np.asarray(values['batoken'])-np.asarray(values[arm])
            intervals[group][arm]={k:list(np.quantile(diff[:,i],[.025,.975])) for i,k in enumerate(names)}
    result=dict(mode='training-side smoke' if smoke else 'frozen test',seeds=seeds,scope=dict(train=len(ds.rows),val=len(val.rows),evaluation=len(test.rows),
                total_canonical_bases=sum(int((y>=0).sum()) for y in test.labels),all_residue_rows=sum(map(len,test.labels))),
                eval_clusters=len({r['cluster'] for r in test.rows}),results_by_seed=table,paired_batoken_minus_comparator_ci95=intervals)
    (out/'summary.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    lines=['# RNA sequence-blind representation readout','',f"Evaluated chains: {len(test.rows)}. Each value is the mean over three seeds (one seed for smoke runs). The majority-class baseline assigns probabilities by training-set frequency.",'',
           '|Method|Common bases|Recovery %|Per-chain macro recovery %|Macro-F1|PPL|','|---|---:|---:|---:|---:|---:|']
    for arm,v in table.items():
        m=[t['common'] for t in v];a=[np.mean([t[k] for t in m]) for k in names]
        lines.append(f'|{arm}|{m[0]["bases"]}|{100*a[0]:.2f}|{100*a[1]:.2f}|{a[2]:.4f}|{a[3]:.3f}|')
    (out/'results.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('features',type=Path)
    p.add_argument('out',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--smoke',action='store_true')
    a=p.parse_args();launch(a.data,a.features,a.out,a.device,a.smoke)

