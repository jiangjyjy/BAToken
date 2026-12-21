"""Exact local displacement decomposition and cluster-aware summaries.

No learned model. All chemical selections and thresholds are fixed before data analysis.
"""
from __future__ import annotations
from collections import defaultdict
import math
import numpy as np
from scipy.spatial.transform import Rotation
from ..geometry.se3 import frame_from_three_atoms, dihedral
from ..tiles.torsions import CHI_ANGLES, SYMMETRIC_SWAPS

# Conservative graph-symmetry masks, in addition to the codec's renaming set.
SYMMETRIC_SWAPS = dict(SYMMETRIC_SWAPS, LEU=[('CD1','CD2')], VAL=[('CG1','CG2')])

BB = ('N','CA','C','O')
SIDE = {k:tuple(v.split()) for k,v in {
 'ALA':'CB','ARG':'CB CG CD NE CZ NH1 NH2','ASN':'CB CG OD1 ND2','ASP':'CB CG OD1 OD2',
 'CYS':'CB SG','GLN':'CB CG CD OE1 NE2','GLU':'CB CG CD OE1 OE2','GLY':'',
 'HIS':'CB CG ND1 CD2 CE1 NE2','ILE':'CB CG1 CG2 CD1','LEU':'CB CG CD1 CD2',
 'LYS':'CB CG CD CE NZ','MET':'CB CG SD CE','PHE':'CB CG CD1 CD2 CE1 CE2 CZ',
 'PRO':'CB CG CD','SER':'CB OG','THR':'CB OG1 CG2','TRP':'CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2',
 'TYR':'CB CG CD1 CD2 CE1 CE2 CZ OH','VAL':'CB CG1 CG2'}.items()}

def clean(x):
 if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [clean(v) for v in x]
 if isinstance(x,np.ndarray): return clean(x.tolist())
 if isinstance(x,(np.integer,np.floating)): x=x.item()
 if isinstance(x,float) and not math.isfinite(x): return None
 return x

def wrap(x,period=2*np.pi): return (x+period/2)%period-period/2

def cosine(a,b):
 a,b=np.asarray(a).ravel(),np.asarray(b).ravel()
 n=np.linalg.norm(a)*np.linalg.norm(b)
 return float(np.clip(a@b/n,-1,1)) if n>1e-12 else None

def rms(x): return float(np.sqrt(np.mean(np.sum(np.asarray(x)**2,axis=-1))))

def frame(atoms):
 xyz=np.array([atoms[n] for n in ('N','CA','C')],dtype=np.float64)
 if not np.isfinite(xyz).all() or np.linalg.norm(np.cross(xyz[0]-xyz[1],xyz[2]-xyz[1]))<1e-8:
  raise ValueError('degenerate N-CA-C frame')
 return frame_from_three_atoms(*xyz)

def decompose(a,b,names):
 fa,fb=frame(a),frame(b)
 xa=np.array([a[n] for n in names],dtype=np.float64);xb=np.array([b[n] for n in names],dtype=np.float64)
 qa,qb=fa.apply_inverse(xa),fb.apply_inverse(xb)
 Q=fa.R.T@fb.R;u=(fb.t-fa.t)@fa.R
 d=(xb-xa)@fa.R;g=qa@(Q-np.eye(3)).T+u;internal=qb-qa;h=internal@Q.T
 err=float(np.max(np.abs(d-g-h)))
 assert err<=1e-6, f'decomposition reconstruction error {err}'
 cross=float(2*np.mean(np.sum(g*h,axis=1)))
 energy=float(np.mean(np.sum(d*d,axis=1))-np.mean(np.sum(g*g,axis=1))-np.mean(np.sum(h*h,axis=1))-cross)
 assert abs(energy)<=1e-6,'non-orthogonal energy identity failed'
 rv=Rotation.from_matrix(Q).as_rotvec()
 return dict(d=d,g=g,h=h,internal=internal,Q=Q,u=u,rotvec=rv,
             rms_d=rms(d),rms_g=rms(g),rms_h=rms(h),cross=cross,
             reconstruction_max=err,reconstruction_mse=float(np.mean(np.sum((d-g-h)**2,axis=1))))

def summary(d):
 return {k:d[k] for k in ('rms_d','rms_g','rms_h','cross','reconstruction_max','reconstruction_mse')}

def comparison(a,b,names,part):
 return dict(atoms=list(names),cos=cosine(a[part],b[part]),rms=[rms(a[part]),rms(b[part])],
             total_rms=[a['rms_d'],b['rms_d']],decomposition=[summary(a),summary(b)])

def side_status(residues):
 identities=[r.comp for r in residues]
 if len(set(identities))!=1:return 'topology_changed',()
 name=identities[0]
 if name not in SIDE:return 'unsupported_residue',()
 names=SIDE[name]
 if not names:return 'no_sidechain',()
 if any(not set(names).issubset(r.atoms) for r in residues):return 'incomplete_sidechain',names
 if name in SYMMETRIC_SWAPS:return 'symmetric_ambiguous',names
 return 'ok',names

def canonical_atoms(atoms,name):
 """Single-structure geometric naming; never optimises any cross-pair score."""
 out=dict(atoms)
 swaps=SYMMETRIC_SWAPS.get(name,[])
 if swaps and all(a in atoms and b in atoms for a,b in swaps):
  F=frame(atoms);a,b=swaps[0]
  # Deterministic lexicographic local coordinates; explicitly sensitivity only.
  if tuple(F.apply_inverse(atoms[a]))>tuple(F.apply_inverse(atoms[b])):
   for a,b in swaps:out[a],out[b]=atoms[b],atoms[a]
 return out

def chis(atoms,name):
 vals=[]
 for i,names in enumerate(CHI_ANGLES.get(name,())):
  if not set(names).issubset(atoms): vals.append(None);continue
  xyz=np.array([atoms[n] for n in names]);axis=xyz[2]-xyz[1]
  if np.linalg.norm(axis)<1e-8 or min(np.linalg.norm(np.cross(xyz[0]-xyz[1],axis)),np.linalg.norm(np.cross(xyz[3]-xyz[2],axis)))<1e-8:
   vals.append(None);continue
  vals.append(float(dihedral(*xyz)))
 return vals

def chi_compare(residues):
 if len({r.comp for r in residues})!=1:return []
 name=residues[0].comp;cs=[chis(r.atoms,name) for r in residues];out=[]
 for i in range(len(CHI_ANGLES.get(name,()))):
  if (name,i) in {('LEU',1),('VAL',0)}:continue  # branch-swap angle has no simple pi periodicity
  if any(c[i] is None for c in cs):continue
  period=np.pi if (name,i) in {('ASP',1),('GLU',2),('PHE',1),('TYR',1)} else 2*np.pi
  delta=[float(wrap(cs[1][i]-cs[0][i],period)),float(wrap(cs[3][i]-cs[2][i],period))]
  # ARG terminal swaps don't affect chi1..chi4. Aromatic/acid swaps handled by period.
  difference=float(wrap(delta[0]-delta[1],period))
  active=all(np.deg2rad(20)<=abs(x)<=period/2-np.deg2rad(10) for x in delta)
  out.append(dict(index=i+1,period=period,delta=delta,difference=difference,
                  consistency=float(np.cos(2*np.pi*difference/period)),active=active,
                  same_sign=bool(delta[0]*delta[1]>0) if active else None))
 return out

class UnionFind:
 def __init__(self):self.parent={}
 def find(self,x):
  self.parent.setdefault(x,x)
  while self.parent[x]!=x:
   self.parent[x]=self.parent[self.parent[x]];x=self.parent[x]
  return x
 def union(self,*xs):
  if not xs:return
  root=self.find(xs[0])
  for x in xs[1:]:self.parent[self.find(x)]=root

def boot(values,n=10000,seed=1101):
 """Values are one scalar per independent cluster, equal cluster weights."""
 x=np.array(list(values),float)
 if not len(x):return dict(mean=None,ci95=[None,None],ci975=[None,None],clusters=0,invalid_bootstrap=n)
 rng=np.random.default_rng(seed);samples=[]
 for start in range(0,n,250):
  ids=rng.integers(0,len(x),size=(min(250,n-start),len(x)));samples.extend(x[ids].mean(1))
 return dict(mean=float(x.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),
             ci975=np.percentile(samples,[1.25,98.75]).tolist(),clusters=len(x),invalid_bootstrap=0)

def row_weighted_boot(observations,n=10000,seed=1101):
 groups=defaultdict(list)
 for cluster,key,residue,rep,cl,value in observations:groups[cluster].append(value)
 if not groups:return boot([],n,seed)
 s=np.array([sum(v) for v in groups.values()]);c=np.array([len(v) for v in groups.values()])
 rng=np.random.default_rng(seed);bs=[]
 for start in range(0,n,250):
  ids=rng.integers(0,len(c),size=(min(250,n-start),len(c)));bs.extend(s[ids].sum(1)/c[ids].sum(1))
 return dict(mean=float(s.sum()/c.sum()),ci95=np.percentile(bs,[2.5,97.5]).tolist(),clusters=len(c))

def estimate(observations):
 """(cluster,key,residue,rep,class,value). Residue -> sample -> cluster.

 Paired near-far uses the same eligible samples for both channel mean and difference.
 """
 by=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
 for cluster,key,residue,rep,cl,value in observations:
  if value is not None:by[(cluster,key)][cl][residue].append(value)
 sample={k:{cl:float(np.mean([np.mean(v) for v in residues.values()])) for cl,residues in groups.items()} for k,groups in by.items()}
 clusters=defaultdict(lambda:defaultdict(list));paired=0
 for (c,k),x in sample.items():
  for cl,v in x.items():clusters[c][cl].append(v)
  if 'near' in x and 'far' in x:
   clusters[c]['paired_near'].append(x['near']);clusters[c]['paired_far'].append(x['far'])
   clusters[c]['diff'].append(x['near']-x['far']);paired+=1
 result={cl:boot([np.mean(g[cl]) for g in clusters.values() if g.get(cl)]) for cl in ('site','near','shell','far','paired_near','paired_far','diff')}
 result.update(samples=len(sample),paired_samples=paired,observations=len(observations),
               sample_keys=sorted(k for c,k in sample),original_clusters=sorted(clusters))
 return result

def label(summary):
 d=summary['diff'];m=summary['paired_near']['mean']
 if d['mean'] is None:return 'unresolved'
 if d['clusters']>=30 and m is not None and m>=.30 and d['ci975'][0]>.10:return 'strong_candidate'
 if d['ci975'][0]>0:return 'suggestive'
 return 'unresolved'

def val_label(summary,audit_complete=True):
 d=summary['diff']
 if not audit_complete or not d['clusters']:return 'cannot_evaluate'
 if d['clusters']>=30 and d['ci95'][0]>0:return 'supported'
 if d['ci95'][1]<0:return 'opposite_evidence'
 return 'same_direction_uncertain' if d['mean']>0 else 'no_positive_trend'
