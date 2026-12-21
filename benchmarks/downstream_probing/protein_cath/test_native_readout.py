import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s6_native_readout',HERE/'native_readout.py')
readout=importlib.util.module_from_spec(spec)
spec.loader.exec_module(readout)


def put(directory,arm,uid,y,v,id_field=None):
    d=directory/arm; d.mkdir(exist_ok=True)
    np.savez(d/(uid.encode().hex()+'.npz'), domain_id=uid if id_field is None else id_field,
             values=np.ones((len(v),20),np.int32), valid=np.array(v,bool),native=np.array(y,np.int8))


def test_common_residues_preserve_native_denominator_and_absent_domains(tmp_path):
    put(tmp_path,'esm3','1a00A00',[0,1,-1,3],[1,0,1,1]); put(tmp_path,'bihito','1a00A00',[0,1,-1,3],[1,1,0,1])
    put(tmp_path,'esm3','1b00A00',[0,1],[1,1]); rows=[{'domain_id':s} for s in ['1a00A00','1b00A00']]
    masks=readout.audit_masks(rows,tmp_path,['esm3','bihito'])
    assert masks['1a00A00'][1].tolist()==[True,False,False,True]
    assert masks['1b00A00'][0].tolist()==[0,1] and not masks['1b00A00'][1].any()


def test_reject_misidentified_or_shifted_features(tmp_path):
    uid='1a00A00'; put(tmp_path,'esm3',uid,[0],[1],id_field=uid.lower())
    with pytest.raises(ValueError,match='domain mismatch'):
        readout.load_feature(tmp_path,'esm3',uid)
    put(tmp_path,'esm3',uid,[0],[1]); put(tmp_path,'bihito',uid,[1],[1])
    with pytest.raises(ValueError,match='residue lattice'):
        readout.audit_masks([{'domain_id':uid}],tmp_path,['esm3','bihito'])


def test_complete_domain_context_over_multiple_windows(tmp_path):
    uid='1b00A00'; n=readout.WINDOW+19; valid=np.ones(n,bool); valid[2:6]=False
    y=np.resize(np.arange(20),n); y[-1]=-1
    put(tmp_path,'esm3',uid,y,valid)
    rows=[dict(domain_id=uid,topology='1.1.1',superfamily='1.1.1.1')]
    meta=readout.audit_masks(rows,tmp_path,['esm3'])
    batch=next(readout.iter_batches(rows,'esm3',tmp_path,meta,{'1.1.1':0},'inverse','common',4))
    model=readout.Readout(20).eval()
    with torch.inference_mode(): z,t,owner=readout.logits_batch(model,batch,'inverse','esm3','cpu')
    assert z.shape==(n-5,20) and t.tolist()==y[valid & (y>=0)].tolist() and set(owner.tolist())=={0}


def test_denominator_and_f1_and_paired_identical_arm():
    # Six correct among eight scored of ten total, prediction/support both [4,4].
    v=np.array([8,6,4,2,1.5,10,3,4,4,4,4,3,3],dtype=float)
    out=readout.measures(v,2)
    for key,value in [('accuracy',.75),('macro_f1',.75),('chain_macro',.75),('full_denominator_accuracy',.6),('unit_coverage',.8)]:
        assert out[key][0]==pytest.approx(value)
    groups={'h1':v.copy(),'h2':2*v}; conf=np.array([[9,3],[3,9]]); evaluations={m:(groups,conf) for m in ['common','available']}
    seed=([],1,evaluations,['f1','f2']); runs={arm:[seed]*3 for arm in ['batoken_blind','esm3']}
    result=readout.finish('fold',runs,50)
    assert result['common_paired_differences']['esm3']['accuracy']==dict(batoken_minus_comparator=0.,cluster_ci95=[0.,0.])


def test_sealed_structures_cannot_enter_smoke(tmp_path):
    if not (HERE/'domains.csv').is_file():
        pytest.skip('needs domains.csv from build.py on the CATH v4.4 S40 release')
    with (HERE/'domains.csv').open() as f:
        rows=csv.DictReader(f); item=next(r for r in rows if r['inverse_split']=='test')
    out=tmp_path/'tampered.csv'
    with out.open('w') as f:
        w=csv.DictWriter(f,list(item)); w.writeheader(); w.writerow(item)
    with pytest.raises(ValueError,match='sealed-domain smoke'):
        readout.load_manifest(out,True)
