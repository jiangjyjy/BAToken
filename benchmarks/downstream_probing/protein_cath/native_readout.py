"""Evaluate frozen native CATH domains; persist only aggregate readout statistics."""
import argparse
import copy
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ARMS = ('batoken_blind','continuous','esm3','bihito','dplm2','bio2token')
SEEDS = (11,23,37)
WINDOW = 256


def load_manifest(path, smoke):
    def read(p):
        with p.open() as f:
            return list(csv.DictReader(f))
    frozen = {r['domain_id']:r for r in read(HERE/'domains.csv')}
    rows = read(path)
    if len({r['domain_id'] for r in rows}) != len(rows):
        raise ValueError('duplicate domain')
    if not smoke and len(rows) != len(frozen):
        raise ValueError('formal runs require the complete whitelist')
    for r in rows:
        official = frozen[r['domain_id']]
        if any(r[k] != v for k,v in official.items() if k not in ('fold_split','inverse_split')):
            raise ValueError('roster differs from verified native data')
        for k in ('fold_split','inverse_split'):
            if (smoke and official[k] != 'train') or (not smoke and official[k] != r[k]):
                raise ValueError('unapproved split reassignment or sealed-domain smoke')
    for key,group in [('fold_split','superfamily'),('inverse_split','topology')]:
        by_group=defaultdict(set)
        for r in rows:
            by_group[r[group]].add(r[key])
        if any(len(v)!=1 for v in by_group.values()):
            raise ValueError('split group overlaps')
    return rows


@lru_cache(maxsize=192)
def load_feature(directory,arm,uid):
    p=directory/arm/(uid.encode('ascii').hex()+'.npz')
    if not p.is_file():
        return None
    with np.load(p,allow_pickle=False) as f:
        if str(f['domain_id'].item()) != uid:
            raise ValueError('feature domain mismatch')
        x, v, y = f['values'], f['valid'], f['native']
    if v.dtype != np.bool_ or v.ndim!=1 or y.shape!=v.shape or x.shape!=(len(v),24 if arm=='continuous' else 20):
        raise ValueError(f'invalid feature shape: {arm}/{uid}')
    if not np.issubdtype(y.dtype,np.integer) or not np.all((y>=-1)&(y<20)):
        raise ValueError('invalid native label')
    if arm=='continuous':
        if not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x[v]).all():
            raise ValueError('invalid continuous input')
    elif not np.issubdtype(x.dtype,np.integer) or not np.all((x>=0)&(x<=65536)):
        raise ValueError('invalid token index')
    return x,v,y


def audit_masks(rows,directory,arms):
    result={}
    for r in rows:
        uid=r['domain_id']
        labels=None
        valid=[]
        present=[]
        for arm in arms:
            entry=load_feature(directory,arm,uid)
            if entry is None:
                continue
            _,v,y=entry
            if labels is not None and not np.array_equal(y,labels):
                raise ValueError(f'residue lattice or labels differ for {uid}')
            labels=y
            valid.append(v)
            present.append(arm)
        if labels is None:
            from backbone import domain_from_lines
            from native_assets import coordinates
            raw=coordinates(r)
            if hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()!=r['canonical_lf_sha256']:
                raise ValueError('missing-feature domain coordinate mismatch')
            labels=domain_from_lines(raw.decode('ascii').splitlines()).native
        common=np.logical_and.reduce(valid) if len(present)==len(arms) else np.zeros(len(labels),bool)
        result[uid]=(labels,common)
    return result


class Readout(nn.Module):
    """Shared bidirectional classifier and fixed input adapters across all arms."""
    def __init__(self,nclasses):
        super().__init__()
        g=torch.Generator().manual_seed(53141)
        table=torch.randn(65537,8,generator=g)
        table[0].zero_()
        self.register_buffer('codebook',table,persistent=False)
        self.project=nn.Linear(160,64)
        wave=torch.arange(WINDOW)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,64,2)/64)
        self.register_buffer('position',torch.stack((wave.sin(),wave.cos()),dim=-1).reshape(WINDOW,64),persistent=False)
        layer=nn.TransformerEncoderLayer(64,4,128,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
        self.stack=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.final=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,nclasses))

    def forward(self,values,valid,continuous):
        if continuous:
            x=F.pad(values.float(),(0,136))
        else:
            x=F.embedding(values.long(),self.codebook).flatten(2)
        x=self.project(x)+self.position[:x.shape[1]]
        hidden=self.stack(x,src_key_padding_mask=~valid)
        return self.final(hidden)


def iter_batches(rows,arm,directory,meta,classes,task,mode,batch_size):
    # Bound attention memory without discarding any encoded residue. Sum per-domain
    # fold logits over all windows weighted by the number of valid residues.
    for start in range(0,len(rows),batch_size):
        block=rows[start:start+batch_size]
        records=[]; values=[]; masks=[]; targets=[]; owners=[]
        for row in block:
            uid=row['domain_id']; native,common=meta[uid]
            item=load_feature(directory,arm,uid)
            if item is None:
                continue
            x,valid,_=item
            mask=valid if mode=='available' else common
            if not np.any(mask) or (task=='inverse' and not np.any(mask&(native>=0))):
                continue
            index=len(records)
            records.append(row)
            for i in range(0,len(mask),WINDOW):
                m=mask[i:i+WINDOW]
                if not np.any(m):
                    continue
                xv=x[i:i+WINDOW].copy()
                xv[~m]=0
                values.append(torch.as_tensor(xv)); masks.append(torch.as_tensor(m.copy()))
                y=native[i:i+WINDOW].astype(np.int64); y[~m]=-1
                targets.append(torch.as_tensor(y)); owners.append(index)
        if records:
            pad=nn.utils.rnn.pad_sequence
            yield (records,pad(values,batch_first=True),pad(masks,batch_first=True),
                   pad(targets,batch_first=True,padding_value=-1),torch.tensor(owners),
                   torch.tensor([classes[r['topology']] for r in records]) if task=='fold' else None)


def logits_batch(model,batch,task,arm,device):
    records,x,v,y,owners,fold_y=batch
    v=v.to(device); owners=owners.to(device)
    output=model(x.to(device),v,arm=='continuous')
    if task=='fold':
        sums=output.new_zeros(len(records),output.shape[-1]).index_add(0,owners,(output*v.unsqueeze(-1)).sum(1))
        count=output.new_zeros(len(records)).index_add(0,owners,v.sum(1).to(output.dtype))
        return sums/count[:,None],fold_y.to(device),torch.arange(len(records),device=device)
    y=y.to(device); use=v & (y>=0)
    return output[use],y[use],owners[:,None].expand_as(y)[use]


def evaluate(model,rows,batch_factory,task,arm,mode,device,k,collect):
    model.eval(); total_nll=0.; total_n=0
    groups=defaultdict(lambda:np.zeros(7+3*k,np.float64))
    conf=np.zeros((k,k),np.int64)
    with torch.inference_mode():
        for batch in batch_factory(rows,mode):
            z,y,owner=logits_batch(model,batch,task,arm,device)
            nll=F.cross_entropy(z,y,reduction='none')
            if not torch.isfinite(nll).all():
                raise ValueError('non-finite evaluation NLL')
            total_nll+=nll.sum().item(); total_n+=len(y)
            if not collect:
                continue
            pred=z.argmax(1).cpu().numpy(); y=y.cpu().numpy(); nll=nll.cpu().numpy(); owner=owner.cpu().numpy()
            np.add.at(conf,(y,pred),1)
            for j,r in enumerate(batch[0]):
                a=(owner==j); actual,chosen=y[a],pred[a]; correct=actual==chosen; n=int(a.sum())
                if not n:
                    continue
                stats=groups[r['superfamily' if task=='fold' else 'topology']]
                stats[:5]+=[n,correct.sum(),float(nll[a].sum(dtype=np.float64)),1,correct.mean()]
                stats[7:7+k]+=np.bincount(actual,minlength=k)
                stats[7+k:7+2*k]+=np.bincount(chosen,minlength=k)
                stats[7+2*k:]+=np.bincount(actual[correct],minlength=k)
    return (total_nll/total_n if total_n else float('inf')),groups,conf


def measures(array,k):
    a=np.atleast_2d(array)
    n,correct,nll,chains,chain_acc,eligible,domains=a[:,:7].T
    t,p,tp=np.split(a[:,7:],3,axis=1)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        by_class=np.divide(2*tp,t+p,out=np.zeros_like(tp),where=t+p>0)
        macro=(by_class*(t>0)).sum(1)/(t>0).sum(1)
        return dict(accuracy=correct/n,chain_macro=chain_acc/chains,macro_f1=macro,
                    ppl=np.exp(nll/n),full_denominator_accuracy=correct/eligible,
                    unit_coverage=n/eligible,domain_coverage=chains/domains)


def run_arm(rows,arm,directory,meta,task,seed,args):
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    by={s:[r for r in rows if r[task+'_split']==s] for s in ('train','val','test')}
    fold_labels=sorted({r['topology'] for r in by['train']})
    classes={x:i for i,x in enumerate(fold_labels)}
    if task=='fold' and any(r['topology'] not in classes for s in ('test','val') for r in by[s]):
        raise ValueError('fold absent from training')
    k=len(classes) if task=='fold' else 20
    model=Readout(k).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    def batches(r,m):
        return iter_batches(r,arm,directory,meta,classes,task,m,args.batch_size)
    best=None; best_nll=float('inf'); history=[]; best_epoch=0
    for epoch in range(1,args.epochs+1):
        model.train(); sum_loss=0.; count=0
        shuffled=[by['train'][i] for i in rng.permutation(len(by['train']))]
        for batch in batches(shuffled,'common'):
            z,y,_=logits_batch(model,batch,task,arm,args.device)
            loss=F.cross_entropy(z,y)
            if not torch.isfinite(loss):
                raise ValueError('non-finite training loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step(); sum_loss+=loss.item()*len(y); count+=len(y)
        if not count:
            raise ValueError(f'empty common training support: {task}/{arm}')
        vl,_,_=evaluate(model,by['val'],batches,task,arm,'common',args.device,k,False)
        if not math.isfinite(vl):
            raise ValueError('empty or non-finite validation')
        history.append(dict(epoch=epoch,training_nll=sum_loss/count,validation_nll=vl,training_units=count))
        if vl<best_nll:
            best_nll=vl; best_epoch=epoch
            best=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=3:
            break
    model.load_state_dict(best); del best
    evaluations={}
    for mode in ('common','available'):
        _,groups,conf=evaluate(model,by['test'],batches,task,arm,mode,args.device,k,True)
        for r in by['test']:
            group=r['superfamily' if task=='fold' else 'topology']; native=meta[r['domain_id']][0]
            groups[group][5]+=1 if task=='fold' else int((native>=0).sum())
            groups[group][6]+=1
        if not groups:
            raise ValueError('empty test set')
        evaluations[mode]=(groups,conf)
    print(f'{task} {arm} seed={seed} epochs={len(history)} best_val_nll={best_nll:.5f}',flush=True)
    return history,best_epoch,evaluations,fold_labels if task=='fold' else list('ARNDCQEGHILKMFPSTWYV')


def finite(x):
    return float(x) if np.isfinite(x) else None


def finish(task,runs,n_boot):
    from scipy.sparse import csr_matrix
    base=next(iter(runs.values()))
    clusters=sorted(base[0][2]['common'][0]); c=len(clusters)
    rng=np.random.default_rng(61211)
    weights=rng.multinomial(c,np.full(c,1/c),size=n_boot).astype(np.float64) if c>=2 else None
    outputs={}; draws={}; global_metrics={}
    for arm,seeds in runs.items():
        outputs[arm]={}; draws[arm]={}; global_metrics[arm]={}
        for mode in ('common','available'):
            seed_stats=[]; seed_draws=[]; seed_ledger=[]
            for seed,(hist,best,evaluations,labels) in zip(SEEDS,seeds,strict=True):
                groups,conf=evaluations[mode]; k=len(labels)
                if sorted(groups)!=clusters:
                    raise ValueError('bootstrap groups differ across methods')
                mat=np.stack([groups[g] for g in clusters]); total=mat.sum(0)
                row=measures(total,k); seed_stats.append(row)
                sparse_conf=[[int(i),int(j),int(conf[i,j])] for i,j in zip(*np.nonzero(conf))]
                counts={g:{'domain_and_unit_totals':v[:7].tolist(),'per_class_nonzero':[[int(i),int(v[7+i]),int(v[7+k+i]),int(v[7+2*k+i])] for i in np.flatnonzero(v[7:7+k]+v[7+k:7+2*k])]} for g,v in groups.items()}
                seed_ledger.append(dict(seed=seed,epochs=hist,best_epoch=best,denominators=total[:7].tolist(),
                                        metrics={m:finite(d[0]) for m,d in row.items()},confusion_triplets=sparse_conf,by_cluster=counts))
                if weights is not None:
                    seed_draws.append(measures((csr_matrix(mat).T@weights.T).T,k))
            summary={}
            for m in seed_stats[0]:
                point=finite(np.mean([v[m][0] for v in seed_stats])); interval=None
                if weights is not None:
                    vals=np.mean([v[m] for v in seed_draws],axis=0)
                    valid=vals[np.isfinite(vals)]
                    if len(valid): interval=np.quantile(valid,[.025,.975]).tolist()
                    if mode=='common': draws[arm][m]=vals
                summary[m]={'mean_over_seeds':point,'cluster_ci95':interval}
                if mode=='common': global_metrics[arm][m]=point
            outputs[arm][mode]=dict(metrics=summary,seeds=seed_ledger)
    diffs={}
    for arm in runs:
        if arm=='batoken_blind' or 'batoken_blind' not in runs: continue
        diffs[arm]={}
        for m,a in global_metrics['batoken_blind'].items():
            b=global_metrics[arm][m]; interval=None
            if m in draws[arm]:
                d=draws['batoken_blind'][m]-draws[arm][m]; valid=d[np.isfinite(d)]
                if len(valid): interval=np.quantile(valid,[.025,.975]).tolist()
            diffs[arm][m]=dict(batoken_minus_comparator=a-b if a is not None and b is not None else None,cluster_ci95=interval)
    return dict(labels=base[0][3],cluster_count=c,unit='domain' if task=='fold' else 'known native residue',arms=outputs,common_paired_differences=diffs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True); p.add_argument('--features',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--device',default='cpu',choices=['cpu','cuda']); p.add_argument('--smoke',action='store_true')
    p.add_argument('--epochs',type=int,default=12); p.add_argument('--batch-size',type=int,default=12)
    p.add_argument('--bootstrap',type=int,default=1000); args=p.parse_args()
    if min(args.epochs,args.batch_size,args.bootstrap)<1 or len(set(args.arms))!=len(args.arms):
        p.error('invalid budget or duplicate arm')
    if not args.smoke and set(args.arms)!=set(ARMS): p.error('formal run requires all six approved arms')
    torch.set_num_threads(2); rows=load_manifest(args.manifest,args.smoke)
    args.out.mkdir(parents=True,exist_ok=True)
    meta=audit_masks(rows,args.features,args.arms)
    report=dict(protocol='Closed native CATH readouts. All arms train/validate on identical common valid positions. Full denominators include missing features. Available and common test passes use their respective context masks. 256-position windows, fixed seeded categorical embedding and continuous zero-pad, shared 2-layer 64-wide bidirectional transformer. Macro-F1 averages over ground-truth-supported classes per resample. Cluster resampling shares draws across methods and seeds.',
                totals_layout=['scored_units','correct_units','sum_nll','scored_domains','sum_domain_accuracy','eligible_units','eligible_domains'],
                class_triplet_layout=['class_index','true_count','prediction_count','true_positive_count'],
                flags=dict(smoke=args.smoke,epochs=args.epochs,batch_size=args.batch_size,bootstrap=args.bootstrap,seeds=SEEDS),
                manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),domains=len(rows),
                split_counts={k:dict(Counter(r[k] for r in rows)) for k in ('fold_split','inverse_split')},tasks={})
    for task in ('fold','inverse'):
        runs={arm:[run_arm(rows,arm,args.features,meta,task,s,args) for s in SEEDS] for arm in args.arms}
        report['tasks'][task]=finish(task,runs,args.bootstrap)
    # One typed aggregate ledger. Individual sequences and trained weights never leave memory.
    dest=args.out/'native_readout_summary.json'; tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,allow_nan=False,separators=(',',':'))+'\n'); tmp.replace(dest)
    print('completed',dest,flush=True)


if __name__=='__main__':
    main()
