from collections import defaultdict
import numpy as np
def paired_cluster_metrics(rows, methods):
    fields=('ff','survived','clash_free','stable','bond_fraction','angle_fraction')
    def value(r,key):
        if key in ('bond_fraction','angle_fraction'):
            kind=key.split('_')[0];den=r['bonds' if kind=='bond' else 'angles']
            return r[kind+'_pass']/den if den else None
        if key=='clash_free':return int(bool(r[key]))
        return int(r[key])
    outcomes=[]
    for method in methods:
        if method=='batoken' or 'batoken' not in methods:continue
        for t in range(1,6):
            a={r['id']:r for r in rows if r['method']=='batoken' and r['t']==t}
            b={r['id']:r for r in rows if r['method']==method and r['t']==t}
            if a.keys()!=b.keys():raise ValueError('unpaired risk set')
            for metric in fields:
                groups=defaultdict(list)
                for k in sorted(a):
                    x,y=value(a[k],metric),value(b[k],metric)
                    if x is not None and y is not None:groups[a[k]['cluster']].append(x-y)
                means=np.array([np.mean(groups[g]) for g in sorted(groups)])
                if not len(means):continue
                rng=np.random.default_rng(20261207)
                ci=None if len(means)<2 else np.percentile(means[rng.integers(0,len(means),(4000,len(means)))].mean(axis=1),[2.5,97.5]).tolist()
                outcomes.append(dict(method=method,t=t,metric=metric,n=sum(map(len,groups.values())),clusters=len(groups),clusters_equal_weight_mean_delta=float(means.mean()),ci=ci))
    return outcomes
