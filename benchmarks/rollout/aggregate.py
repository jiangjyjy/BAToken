import argparse,json,csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from run import METHODS,read_plan
from paired import paired_cluster_metrics
def load(path):
    return json.loads(path.read_text())
def ci_values(values):
    cs=sorted(values)
    if len(cs)<2:return None
    rng=np.random.default_rng(20261207)
    # Same draw for each method at a given risk set. Micro-averages across roots.
    picks=rng.integers(0,len(cs),size=(4000,len(cs)))
    num=np.array([sum(values[g]) for g in cs]);den=np.array([len(values[g]) for g in cs])
    return np.percentile(num[picks].sum(axis=1)/den[picks].sum(axis=1),[2.5,97.5]).tolist()
def aggregate(directory,plan,methods,smoke=False):
    rows=[]; outputs={};pairs=[]
    for method in methods:
        for path in plan['paths']:
            if smoke and path['id'] not in plan['smoke']:continue
            stable=0; active=True; vals=[]
            for t in range(1,1+len(path['operations'])):
                loc=directory/method/path['id']/str(t); ip=loc/'infer.json'; sp=loc/'score.json'
                inf=load(ip) if ip.exists() else {}; score=load(sp) if sp.exists() else {}
                if inf.get('ok') and not score:raise ValueError(f'prediction awaits scoring {loc}')
                if inf.get('ok') and inf['prediction']!=score['prediction']:raise ValueError('invalid prediction digest')
                if t>1 and inf and inf.get('input')!=vals[-1]['output']:raise ValueError('previous model output was not fed back')
                ff=bool(score.get('ff')); active=active and ff
                stable+=int(active)
                vals.append(dict(id=path['id'],cluster=path['cluster'],method=method,t=t,decoded=bool(inf.get('ok')),
                    ff=ff,survived=active,stable=stable,output=inf.get('prediction'),**{k:score.get(k) for k in ['bond_pass','bonds','angle_pass','angles','clash_free','ff_reason']}))
            rows.extend(vals)
        for t in range(1,6):
            vals=[r for r in rows if r['t']==t and r['method']==method]
            if not vals:continue
            bycluster=defaultdict(list)
            for r in vals:bycluster[r['cluster']].append(int(r['survived']))
            measured=[v for v in vals if v['decoded']]
            def measure(field):return sum(int(v[field] or 0) for v in vals)
            def fraction(a,b):return measure(a)/measure(b) if measure(b) else None
            outputs[f'{method}/{t}']=dict(denominator=len(vals),clusters=len(bycluster),decoded=len(measured),decoded_geometry_den=len(measured),
                bond_valid_fraction=fraction('bond_pass','bonds'),angle_valid_fraction=fraction('angle_pass','angles'),
                strict_bond_state_n=sum(v['bond_pass']==v['bonds'] for v in measured),strict_angle_state_n=sum(v['angle_pass']==v['angles'] for v in measured),
                clash_free_n=measure('clash_free'),step_ff_n=measure('ff'),ff_at_t_n=measure('survived'),ff_at_t_ci=ci_values(bycluster),
                mean_stable_steps_through_t=measure('stable')/len(vals))
    for method in methods:
        if method=='batoken' or 'batoken' not in methods:continue
        for t in range(1,6):
            a={r['id']:r for r in rows if r['method']=='batoken' and r['t']==t}
            b={r['id']:r for r in rows if r['method']==method and r['t']==t}
            if not a:continue
            if a.keys()!=b.keys():raise ValueError('unequal risk set')
            diffs=defaultdict(list)
            for key in sorted(a):diffs[a[key]['cluster']].append(int(a[key]['survived'])-int(b[key]['survived']))
            pairs.append(dict(method=method,t=t,n=len(a),clusters=len(diffs),ff_at_t_delta=float(np.mean([item for v in diffs.values() for item in v])),paired_ci=ci_values(diffs)))
    return dict(summary=outputs,paired_survival=pairs,paired_equal_cluster=paired_cluster_metrics(rows,methods)),rows
def main():
    p=argparse.ArgumentParser();p.add_argument('dir',type=Path);p.add_argument('--cohort',choices=['natural','return'],default='natural');p.add_argument('--smoke',action='store_true');p.add_argument('--methods',nargs='+',default=METHODS,choices=METHODS);args=p.parse_args()
    result,rows=aggregate(args.dir,read_plan(args.cohort),args.methods,args.smoke)
    if args.smoke and not all(v['decoded'] for v in rows):raise ValueError('one of the prescribed smoke steps did not decode')
    if not rows:raise ValueError('empty plan')
    (args.dir/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.dir/'steps.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(len(rows),'planned steps',sum(v['decoded'] for v in rows),'decoded')
if __name__=='__main__':main()
