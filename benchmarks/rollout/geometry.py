"""Named-heavy-atom state and measurements on the fixed panel of deposited actions."""
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
BACKBONE={'N','CA','C','O'}
def read_seed(path, chain):
    import gemmi
    structure=gemmi.read_structure(str(path))
    structure.setup_entities(); structure.remove_hydrogens(); structure.remove_alternative_conformations()
    out={}
    for r in structure[0][chain].get_polymer():
        i=r.label_seq
        if not i: raise ValueError('polymer residue has no label_seq_id')
        for a in r:
            if a.name=='OXT': continue
            name='MET' if r.name=='MSE' else r.name
            atom,element=('SD','S') if r.name=='MSE' and a.name=='SE' else (a.name,a.element.name.upper())
            key=(chain,int(i),name,atom,element)
            if key in out: raise ValueError('ambiguous deposited atom')
            out[key]=np.array(list(a.pos),float)
    return out

def store_state(path,state):
    keys=list(state); xyz=np.asarray(list(state.values()),dtype='<f8')
    np.savez_compressed(path,keys=np.array(keys,str),xyz=xyz)
    return state_hash(state)

def load_state(path):
    with np.load(path,allow_pickle=False) as z:
        return {(c,int(i),r,a,e):point for (c,i,r,a,e),point in zip(z['keys'].tolist(),z['xyz'],strict=True)}

def state_hash(state):
    keys=sorted(state)
    return hashlib.sha256(json.dumps(keys,separators=(',',':')).encode()+np.asarray([state[k] for k in keys],dtype='<f8').tobytes()).hexdigest()

def alignment(points, reference):
    x,y=np.asarray(points),np.asarray(reference)
    u,s,v=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
    if s[1]<1e-8: raise ValueError('collinear mutation anchors')
    u[:,-1]*=np.sign(np.linalg.det(u@v))
    return lambda p: (p-x.mean(0))@(u@v)+y.mean(0)

@lru_cache(maxsize=1)
def templates():
    return json.loads((HERE/'templates.json').read_text())

def prescribed(state,action):
    pos=action['label_seq_id']; template=templates()[action['new']]
    found={k[-2]:p for k,p in state.items() if k[1]==pos}
    expected=templates()[action['old']]['name']
    if not found or any(k[2]!=expected for k in state if k[1]==pos): raise ValueError('recorded action and current identity disagree')
    names=template['atoms']; anchors=['N','CA','C']
    if not set(anchors)<=set(found): raise ValueError('recorded site lacks common backbone anchors')
    fit=alignment([names[n][1] for n in anchors],[found[n] for n in anchors])
    result={}
    for k,p in state.items():
        if k[1]!=pos: result[k]=p; continue
        if k[-2]!='CA': continue
        for n,(element,v) in names.items():
            result[(k[0],pos,template['name'],n,element)]=found[n] if n in BACKBONE and n in found else fit(np.array(v))
    return result

def graph(state,links=()):
    keys=list(state); lookup={(k[1],k[3]):i for i,k in enumerate(keys)}
    byname={v['name']:v for v in templates().values()}
    residue={k[1]:k[2] for k in keys}; edges=set()
    for pos,res in residue.items():
        if res not in byname: raise ValueError('unsupported polymer residue '+res)
        for n,m in byname[res]['bonds']:
            a,b=lookup.get((pos,n)),lookup.get((pos,m))
            if a is not None and b is not None: edges.add(tuple(sorted((a,b))))
        a,b=lookup.get((pos,'C')),lookup.get((pos+1,'N'))
        if a is not None and b is not None: edges.add(tuple(sorted((a,b))))
    for p,q in links:
        a,b=lookup.get((p,"SG")),lookup.get((q,"SG"))
        if a is not None and b is not None and keys[a][2]==keys[b][2]=="CYS":edges.add(tuple(sorted((a,b))))
    return keys,np.asarray(list(state.values())),sorted(edges)

def unconstrained(state,pos,links=()):
    """One Cartesian overlap-gradient update, unrestrained by bonds or bond angles."""
    keys,xyz,edges=graph(state,links)
    near=defaultdict(set)
    for a,b in edges:near[a].add(b);near[b].add(a)
    proposal=xyz.copy()
    for i,k in enumerate(keys):
        if k[1]!=pos or k[3] in BACKBONE: continue
        delta=xyz[i]-xyz; dist=np.linalg.norm(delta,axis=1)
        keep=(dist>1e-7)&(dist<3.2)
        skip={i}|near[i]|set().union(*(near[n] for n in near[i]))
        keep[list(skip)]=False
        if np.any(keep):
            force=((3.2-dist[keep])[:,None]*delta[keep]/dist[keep,None]).sum(0)
            proposal[i]+=force/max(1.,np.linalg.norm(force)/0.5)
    return dict(zip(keys,proposal,strict=True))

def score_heavy(state,links=()):
    import itertools
    from batoken.energy.preparation18 import PREPARATION_PROTOCOL as rule,COVALENT_RADII_A,VDW_RADII_A
    keys,xyz,edges=graph(state,links)
    adj=defaultdict(set)
    for i,j in edges:adj[i].add(j);adj[j].add(i)
    bp=0;ap=0;angles=0;clashes=0
    lo,hi=rule['covalent_bond_radius_sum_ratio_range']
    for i,j in edges:
        length=np.linalg.norm(xyz[i]-xyz[j])/(COVALENT_RADII_A[keys[i][-1]]+COVALENT_RADII_A[keys[j][-1]])
        bp+=int(lo<=length<=hi)
    for j, neighbors in adj.items():
        for i,k in itertools.combinations(neighbors,2):
            a,b=xyz[i]-xyz[j],xyz[k]-xyz[j]
            cos=np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12)
            theta=np.degrees(np.arccos(np.clip(cos,-1.,1.))); angles+=1; ap+=int(theta>=rule['minimum_bond_angle_degrees'])
    for i,j in cKDTree(xyz).query_pairs(2*max(VDW_RADII_A.values())*max(rule['heavy_1_4_min_fraction_vdw_sum'],rule['heavy_nonlocal_min_fraction_vdw_sum'])):
        if j in adj[i] or adj[i]&adj[j]: continue
        third=any(adj[n]&adj[j] for n in adj[i])
        threshold=rule['heavy_1_4_min_fraction_vdw_sum' if third else 'heavy_nonlocal_min_fraction_vdw_sum']*(VDW_RADII_A[keys[i][-1]]+VDW_RADII_A[keys[j][-1]])
        clashes+=int(np.linalg.norm(xyz[i]-xyz[j])<threshold)
    return dict(bond_pass=bp,bonds=len(edges),angle_pass=ap,angles=angles,severe_contacts=clashes,clash_free=clashes==0)

def score_ff(state,seed,links=()):
    import random, openmm as mm
    from openmm import app,unit
    from batoken.energy.preparation18 import validate_geometry
    keys,xyz,edges=graph(state,links); top=app.Topology(); chain=top.addChain('A')
    residues={}; atoms=[]; lookup={}
    for k in keys:
        c,i,r,n,e=k
        if i not in residues: residues[i]=top.addResidue(r,chain,id=str(i))
        atoms.append(top.addAtom(n,app.element.get_by_symbol(e),residues[i]));lookup[(i,n)]=len(atoms)-1
    for i,j in edges: top.addBond(atoms[i],atoms[j])
    # OXT is outside Bio2Token's declared atom set. Construct it identically for scoring only.
    end=max(residues); anchor=[lookup.get((end,n)) for n in ('CA','C','O')]
    if None in anchor: return dict(ff=False,ff_reason='terminal_anchors_absent')
    ca,c,o=xyz[anchor]; a=(ca-c)/np.linalg.norm(ca-c); b=(o-c)/np.linalg.norm(o-c); direction=-(a+b)/np.linalg.norm(a+b)
    terminal=top.addAtom('OXT',app.element.oxygen,residues[end]);top.addBond(atoms[anchor[1]],terminal)
    coords=np.vstack((xyz,c+1.25*direction))
    try:
        validate_geometry(top,coords,stage='before_hydrogens')
        m=app.Modeller(top,coords*unit.angstrom)
        ff=app.ForceField('amber14/protein.ff14SB.xml')
        random.seed(seed)
        platform=mm.Platform.getPlatformByName('CPU')
        m.addHydrogens(ff,pH=7.0,platform=platform)
        heavy=[a.index for a in m.topology.atoms() if a.element.symbol!='H']
        fixed=np.asarray(m.positions.value_in_unit(unit.angstrom))[heavy]
        if fixed.shape!=coords.shape or not np.allclose(fixed,coords,rtol=0,atol=1e-6):raise RuntimeError('hydrogen preparation moved heavy atoms')
        validate_geometry(m.topology,m.positions,stage='after_hydrogens')
        system=ff.createSystem(m.topology,nonbondedMethod=app.NoCutoff,constraints=None)
        integrator=mm.VerletIntegrator(0.001); context=mm.Context(system,integrator,platform);context.setPositions(m.positions)
        result=context.getState(getEnergy=True,getForces=True)
        E=result.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        F=result.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
        ok=bool(np.isfinite(E) and np.isfinite(F).all())
        return dict(ff=ok,ff_reason='finite' if ok else 'nonfinite',energy_kjmol=float(E) if ok else None)
    except (ValueError,mm.OpenMMException,RuntimeError) as exc:
        return dict(ff=False,ff_reason=getattr(exc,'code',str(exc).splitlines()[0][:400]))
