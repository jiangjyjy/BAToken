"""Replay only the hash-bound actions in the deposited, independent test panel."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
os.environ.setdefault('OPENMM_CPU_THREADS','1')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
deps=ROOT/'outputs/benchmarks/checks/test_deps'
if deps.is_dir():sys.path.append(str(deps))
from geometry import read_seed,store_state,load_state,state_hash,prescribed,unconstrained,score_heavy,score_ff
from representations import batoken,bio
METHODS=('rule','cartesian','batoken','bio2token')
def read_plan(cohort='natural'):
    file=HERE/('action_plan.json' if cohort=='natural' else 'return_plan.json')
    audit=json.loads((HERE/('panel_audit.json' if cohort=='natural' else 'return_audit.json')).read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest()!=audit['plan_sha256']:raise ValueError('action plan changed')
    return json.loads(file.read_text())
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--phase',choices=['infer','score'],required=True);p.add_argument('--mode',choices=['smoke','full'],required=True)
    p.add_argument('--methods',nargs='+',choices=METHODS,required=True)
    p.add_argument('--cohort',choices=['natural','return'],default='natural')
    args=p.parse_args(); plan=read_plan(args.cohort)
    for path in plan['paths']:
        if args.mode=='smoke' and path['id'] not in plan['smoke']:continue
        links=json.loads((HERE/'start_disulfides.json').read_text()).get(path['id'],[])
        for method in args.methods:
            directory=args.out/method/path['id']; directory.mkdir(parents=True,exist_ok=True)
            if args.phase=='infer':
                seed=args.seeds/(path['origin']+'.cif.gz')
                try:
                    raw_sha=hashlib.sha256(seed.read_bytes()).hexdigest()
                    if method=='bio2token' and (args.seeds/(path['id']+'.npz')).exists():
                        file=args.seeds/(path['id']+'.npz');state=load_state(file)
                        if json.loads(file.with_suffix('.json').read_text())!={'origin':raw_sha,'state':state_hash(state)}:raise ValueError('canonical input mismatch')
                    else:state=read_seed(seed,path['chain'])
                except (FileNotFoundError,ValueError) as ex:
                    (directory/'unavailable.json').write_text(json.dumps({'error':repr(ex)}));continue
            for t,op in enumerate(path['operations'],1):
                work=directory/str(t);work.mkdir(exist_ok=True)
                receipt=work/'infer.json'; out=work/'prediction.npz'
                if args.phase=='infer':
                    previous=state_hash(state)
                    if receipt.exists():
                        previous_record=json.loads(receipt.read_text())
                        if previous!=previous_record['input'] or previous_record['source_sha256']!=raw_sha:raise RuntimeError('checkpoint input changed')
                        if not previous_record['ok']:break
                        state=load_state(out)
                        if state_hash(state)!=previous_record['prediction']:raise RuntimeError('checkpoint prediction changed')
                        continue
                    record=dict(input=previous,method=method,t=t,source_sha256=raw_sha)
                    try:
                        candidate=prescribed(state,op);record['prescribed']=state_hash(candidate)
                        if method=='rule': state=candidate
                        elif method=='cartesian': state=unconstrained(candidate,op['label_seq_id'],links)
                        elif method=='batoken': state=batoken(candidate,work,links)
                        else: state=bio(candidate,work)
                        if set(candidate)!=set(state) or not all(__import__('numpy').isfinite(v).all() for v in state.values()):raise ValueError('invalid named output')
                        record.update(ok=True,prediction=store_state(out,state))
                    except ValueError as exc:
                        record.update(ok=False,reason=str(exc))
                    receipt.write_text(json.dumps(record,indent=2))
                    print(path['id'],method,t,record['ok'],record.get('reason',''),flush=True)
                    if not record['ok']:break
                else:
                    output=work/'score.json'
                    if output.exists():continue
                    if not receipt.exists() or not json.loads(receipt.read_text())['ok']: break
                    state=load_state(out)
                    if state_hash(state)!=json.loads(receipt.read_text())['prediction']:raise RuntimeError('prediction digest changed')
                    seed=int.from_bytes(hashlib.sha256(f"{path['id']}.{t}".encode()).digest()[:4],'big')
                    score={**score_heavy(state,links),**score_ff(state,seed,links), 'prediction':state_hash(state)}
                    output.write_text(json.dumps(score,indent=2))
                    print(path['id'],method,t,score['ff'],score['ff_reason'],flush=True)
if __name__=='__main__':main()
