"""Anonymous fixed-slot RNA input. Native base labels live in a separate file."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import gemmi
import numpy as np

SLOTS = ("P", "C5'", "C4'", "C3'", "C2'", "C1'", "O5'", "O4'", "O3'", "O2'")
HERE = Path(__file__).resolve().parent
BASES = 'ACGU'


def coordinates(residues):
    """Coordinates only. No residue names, native lengths or base atom names are accepted."""
    x = np.full((len(residues), 11, 3), np.nan, dtype=np.float32)
    for i, (backbone, nitrogen_xyz) in enumerate(residues):
        for j, slot in enumerate(SLOTS):
            if slot in backbone:
                x[i,j] = backbone[slot]
        if nitrogen_xyz and np.isfinite(x[i,5]).all():
            n = np.asarray(nitrogen_xyz)
            dist = np.linalg.norm(n - x[i,5],axis=1)
            candidate = np.nonzero((dist>1.1) & (dist<1.8))[0]
            if len(candidate) == 1:
                x[i,10] = n[candidate[0]]
    return x


def sanitize(chain):
    result = []
    for residue in chain:
        backbone, nitrogen = {}, []
        for a in residue:
            xyz=(a.pos.x,a.pos.y,a.pos.z)
            rank=(-a.occ, a.altloc not in ('\0',' '),a.altloc,xyz)
            k=a.name.strip()
            if k in SLOTS:
                if k not in backbone or rank<backbone[k][0]:
                    backbone[k]=(rank,xyz)
            elif a.element.name.upper()=='N' and a.altloc in ('\0',' ','A'):
                nitrogen.append(xyz)
        result.append(({k:v[1] for k,v in backbone.items()},nitrogen))
    return result


def encode_np(x):
    b=io.BytesIO()
    np.save(b,x,allow_pickle=False)
    return b.getvalue()


def freeze(root):
    idx=json.loads((root/'data/splits/rna_manifest.json').read_text())
    roster=[]
    for split,expected in [('train',1384),('test',619)]:
        cifs=sorted((root/'data/splits'/split/'rna').glob('*.cif'))
        if len(cifs)!=expected: raise ValueError((split,len(cifs)))
        for cif in cifs:
            uid=cif.stem
            if idx[uid]['split']!=split: raise ValueError(uid)
            roster.append(dict(id=uid,split=split,cluster=idx[uid]['cluster'],component=idx[uid]['component']))
    def groups(sp,key):
        return {r[key] for r in roster if r['split']==sp}
    if groups('train','component') & groups('test','component'): raise ValueError('component overlap')
    eligible=sorted(groups('train','cluster'),key=lambda k:hashlib.sha256(('stage3-val-v1/'+k).encode()).digest())
    val=set(eligible[:round(.1*len(eligible))])
    for row in roster:
        if row['split']=='train' and row['cluster'] in val:row['split']='val'
    return roster


def prepare(root, dest):
    dest.mkdir(parents=True,exist_ok=True)
    roster=freeze(root)
    (dest/'split.json').write_text(json.dumps(roster,separators=(',',':')))
    for split in ('train','val','test'):
        rows=[r for r in roster if r['split']==split]
        with zipfile.ZipFile(dest/(split+'.xyz.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=4) as features, zipfile.ZipFile(dest/(split+'.labels.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=5) as targets:
            for row in rows:
                src=root/'data/splits'/('test' if split=='test' else 'train')/'rna'/(row['id']+'.cif')
                st=gemmi.read_structure(str(src))
                if len(st[0])!=1:raise ValueError(row['id'])
                chain=st[0][0]
                features.writestr(row['id'],encode_np(coordinates(sanitize(chain))))
                # Native supervision stays outside all encoder inputs, including positional masks.
                y=np.array([BASES.find(r.name.strip()) if r.name.strip() in tuple(BASES) else -1 for r in chain],np.int8)
                targets.writestr(row['id'],encode_np(y))
        print(split,len(rows),flush=True)


if __name__=='__main__':
    prepare(HERE.parents[2], HERE/'input')

