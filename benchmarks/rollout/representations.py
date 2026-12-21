"""Round trips of the named candidate produced at the current step."""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def extras():
    paths=(ROOT/'batoken/code',ROOT/'scripts/batoken_closedloop_experiment',ROOT/'reports/codec35_projection_20261201',
           ROOT/'tools/batoken_comparison_20261203',ROOT/'outputs/benchmarks/protein')
    for path in paths:
        if path.is_dir():sys.path.insert(0,str(path))

@lru_cache(maxsize=1)
def load_batoken():
    extras()
    import export_real,local_detail31 as detail,batoken_cl as tc
    from batoken.code import Codec,CodecConfig
    from batoken.tiles import TileDictionary
    cfg=Path(os.environ.get('A2_CODEC_CONFIG',ROOT/'configs/default.yaml'))
    dic=Path(os.environ.get('A2_CODEC_DICT',ROOT/'data/dictionary_paper.json'))
    book=Path(os.environ.get('A2_CODEC_BOOK',ROOT/'reports/af3_comparison_20261202/official_predictions/projected/learned.npz'))
    for p,h in [(book,export_real.BOOK_SHA),(dic,'03c1e91bdeda8901d3586d105d221d92dc391c8afb624bcf6c17564e6f853ddf'),
                (cfg,'ad606113405ba3903de45068d0235156981f7d7ed7b2f7efd03500472e84669b'),
                (Path(detail.__file__),'da2e0a055d84b911f8a93f6050d15c4073f92550083b53686319e0be0a2325e9'),
                (Path(tc.__file__),'112cacfcb85a5569cef95ef3e17eec090e5239804d69a98fc088890f88943408')]:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h: raise RuntimeError('frozen asset changed '+str(p))
    return Codec(TileDictionary.load(dic),CodecConfig.from_yaml(cfg)),detail.DetailCodec.load(book),np.load(book)['books'].astype(float),tc.StageConfig(angle_window_deg=5,planar_window_deg=1.5)

def candidate_metadata(keys,path,links=()):
    import gemmi
    doc=gemmi.cif.Document(); b=doc.add_new_block('candidate')
    sites=list(dict.fromkeys((c,i,r) for c,i,r,n,e in keys))
    seq=b.init_loop('_pdbx_poly_seq_scheme.',['seq_id','asym_id'])
    for c,i,_ in sites:seq.add_row([str(i),c])
    atoms=b.init_loop('_atom_site.',['label_asym_id','label_seq_id','auth_asym_id','auth_seq_id','pdbx_PDB_ins_code','label_comp_id','pdbx_PDB_model_num'])
    for c,i,r in sites:atoms.add_row([c,str(i),c,str(i),'?',r,'1'])
    if links:
        cols=["conn_type_id"]+[prefix+field for prefix in ("ptnr1_","ptnr2_") for field in ("auth_asym_id","auth_seq_id","label_atom_id","symmetry")]
        table=b.init_loop("_struct_conn.",cols)
        chain=sites[0][0]
        cysteine={i for c,i,r,n,e in keys if r=="CYS" and n=="SG"}
        for i,j in links:
            if i in cysteine and j in cysteine:table.add_row(["disulf",chain,str(i),"SG","1_555",chain,str(j),"SG","1_555"])
    doc.write_file(str(path))

def batoken(state,work,links=()):
    codec,book,books,cfg=load_batoken()
    import export_real,local_detail31 as detail,batoken_cl as tc,carrier
    from closed_archive import write_archive,decode_archive
    from partial_geometry import metadata_from_cif,project_partial
    from batoken.structure import Structure
    from batoken.geometry.se3 import kabsch
    keys=list(state); coords=np.array(list(state.values()))
    source=Structure(coords,[k[4] for k in keys],[k[3] for k in keys],[k[2] for k in keys],[k[1] for k in keys],[k[0] for k in keys])
    encoded=codec.encode(source,epsilon=1.)
    base=codec.decode(list(encoded.tokens))
    ids=[(c,i,'',r,n,e) for c,i,r,n,e in keys]
    atoms=[(*ids[int(i)][:4],str(n),str(e).upper()) for i,n,e in zip(encoded.atom_index,base.atom_names,base.elements,strict=True)]
    observed=dict(zip(ids,coords,strict=True)); subset=np.array([observed[k] for k in atoms])
    coarse=detail.base_map(base); target=detail.base_map(base,kabsch(subset,base.coords).apply(subset))
    meta_path=work/'metadata.cif'; candidate_metadata(keys,meta_path,links)
    meta=metadata_from_cif(meta_path,observed)
    packet,_=export_real.make_arrays(coarse,target,atoms,meta_path,detail,book)
    inp=work/'candidate.npz';np.savez(inp,**packet)
    S=tc.load_structure(str(inp));result=tc.encode(S,books,cfg,'closed',sweeps=3,allow_flip=True)
    core=work/'core.bklz';write_archive(core,encoded.tokens,atoms,meta,result,detail)
    named,xyz=decode_archive(core,codec,books,cfg,detail)
    if named!=atoms or not np.allclose(result.xyz,xyz,atol=1e-7,rtol=0): raise RuntimeError('independent token replay differs')
    core_atoms=dict(zip(named,xyz,strict=True))
    blob=carrier.write(core.read_bytes(),core_atoms,carrier.coverage_positions(observed,core_atoms))
    archive=work/'full.bklz';archive.write_bytes(blob)
    def decode_core(f):
        n,x=decode_archive(f,codec,books,cfg,detail)
        return dict(zip(n,x,strict=True))
    recovered=carrier.decode(archive.read_bytes(),decode_core)
    if set(recovered)!=set(observed):raise ValueError('roundtrip coverage mismatch')
    projected,audit=project_partial(recovered,metadata=meta)
    (work/'projection.json').write_text(json.dumps(audit,default=str))
    inp.unlink()
    return {(c,i,r,n,e):p for (c,i,_,r,n,e),p in projected.items()}

@lru_cache(maxsize=1)
def load_bio():
    import runpy
    source=Path(os.environ['A2_BIO_SOURCE'])
    driver=Path(os.environ['A2_BIO_DRIVER'])
    api=runpy.run_path(str(driver))
    runtime=api['OfficialBio2Token'](source,'cuda')
    return api,source,runtime

def bio(state,work):
    import torch
    api,source,rt=load_bio()
    keys=list(state)
    ids=[(c,i,'',r,n,e) for c,i,r,n,e in keys]
    arr,selection=api['prepare_input_from_atoms'](np.array(list(state.values())),ids,source)
    if selection['excluded']: raise ValueError('Bio2Token dropped atoms from the fixed common atom set')
    order=arr['canonical_order']; xyz=arr['coordinates'][order]; x=(xyz-xyz.mean(0)).astype(np.float32)
    with torch.inference_mode():
        enc=rt.model.encoder({'structure':torch.from_numpy(x)[None].to(rt.device)})
        ids=enc['indices']
        numpy_ids=ids.detach().cpu().numpy()
        np.save(work/'tokens.npy',numpy_ids)
        restored=torch.from_numpy(np.load(work/'tokens.npy')).to(rt.device)
        encoded=rt.model.encoder.quantizer.indices_to_codes(restored)
        if not torch.equal(encoded,enc['encoding']):raise RuntimeError('Bio2Token token inversion mismatch')
        decoded=rt.model.decoder({'encoding':encoded})['decoding'][0].detach().cpu().numpy()
    arr=api['restore_order'](decoded,order)
    return dict(zip(keys,arr,strict=True))
