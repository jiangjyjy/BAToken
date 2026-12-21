"""Frozen three-backbone-atom codec and two explicit all-heavy lifting protocols."""
from __future__ import annotations

import atexit
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
_WORKER = None
_BACKBONE = ("N","CA","C")


class CompletionUnavailable(ValueError):
    """Specific chain or residue lacked the named atoms needed for the selected arm."""
    def __init__(self, reason, meta=None):
        super().__init__(reason)
        self.meta = dict(meta or {})


def _close():
    if _WORKER is not None and _WORKER.poll() is None:
        _WORKER.stdin.close()
        try:
            _WORKER.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _WORKER.terminate()
            _WORKER.wait()


atexit.register(_close)


def _roundtrip(d):
    global _WORKER
    if _WORKER is None:
        _WORKER = subprocess.Popen([os.environ["STAGE7_ESM_PYTHON"],"-B","-u",
            str(HERE/"esm_worker.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    if _WORKER.poll() is not None:
        raise RuntimeError("ESM worker exited with status "+str(_WORKER.returncode))
    _WORKER.stdin.write(json.dumps({"directory":str(d)})+"\n")
    _WORKER.stdin.flush()
    line = _WORKER.stdout.readline()
    if not line:
        raise RuntimeError("ESM worker unexpectedly terminated; inspect stderr and GPU memory")
    result = json.loads(line)
    if not result["ok"]:
        raise RuntimeError(result["error"])
    return result["meta"]


def _frames(bb):
    x = bb[:,2]-bb[:,1]
    n = bb[:,0]-bb[:,1]
    len_x = np.linalg.norm(x,axis=1)
    cross = np.cross(x,n)
    len_z = np.linalg.norm(cross,axis=1)
    if np.any(len_x<1e-7) or np.any(len_z<1e-7):
        raise CompletionUnavailable("collinear or coincident N/CA/C residue frame")
    x /= len_x[:,None]
    z = cross / len_z[:,None]
    return np.stack((x,np.cross(z,x),z),axis=2)


def _rigid(coords, indices, atom_rows, original, decoded):
    """Transport donor offsets via the CA-centered proper frame, preserving their lengths."""
    old_axes = _frames(original)
    new_axes = _frames(decoded)
    delta = coords - original[atom_rows,1]
    local = np.einsum("ai,aij->aj",delta,old_axes[atom_rows])
    xyz = decoded[atom_rows,1] + np.einsum("ai,aji->aj",local,new_axes[atom_rows])
    xyz[indices] = decoded
    return xyz


def _fixer_worker(d):
    """Build exclusively from the decoded N/CA/C and requested atom identities."""
    from openmm import Platform, Vec3, app, unit
    from pdbfixer import PDBFixer

    request = json.loads((d/"fixer_request.json").read_text())
    keys, residues = request["keys"], request["residues"]
    bb = np.load(d/"native_bb.npy",allow_pickle=False)
    top = app.Topology()
    previous, chain = None, None
    for chain_label, position, component in residues:
        if previous != chain_label:
            chain = top.addChain(str(chain_label))
            previous = chain_label
        residue = top.addResidue(component,chain,id=str(position))
        for atom in _BACKBONE:
            element = app.element.nitrogen if atom=="N" else app.element.carbon
            top.addAtom(atom,element,residue)
    top.createStandardBonds()
    xyz = np.asarray(bb,dtype=np.float64).reshape(-1,3)
    positions = unit.Quantity(xyz*0.1,unit.nanometer)
    sdf = StringIO()
    app.PDBFile.writeFile(top,positions,sdf)
    sdf.seek(0)
    fixer = PDBFixer(pdbfile=sdf)
    # Keep full coordinate precision and the same residue ordering as the backbone file.
    fixer.topology = top
    fixer.positions = positions
    fixer.platform = Platform.getPlatformByName("CPU")
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms(seed=20261218)
    generated = {}
    pos = np.asarray(fixer.positions.value_in_unit(unit.angstrom))
    if len(list(fixer.topology.residues())) != len(residues):
        raise RuntimeError("unexpected PDBFixer residue insertion")
    for r, site in zip(fixer.topology.residues(),residues,strict=True):
        if r.name != site[2]:
            raise CompletionUnavailable("PDBFixer changed residue identity "+str(site))
        for atom in r.atoms():
            name = (*site,atom.name,atom.element.symbol.upper())
            if name in generated:
                raise RuntimeError("duplicate restored atom key")
            generated[name] = pos[atom.index]
    required = [tuple(key) for key in keys]
    absent = [k for k in required if k not in generated]
    if absent:
        raise CompletionUnavailable("PDBFixer could not build "+str(len(absent))+" atoms; first: "+str(absent[0]))
    found = np.array([generated[k] for k in required])
    if not np.isfinite(found).all():
        raise CompletionUnavailable("non-finite PDBFixer positions")
    anchors = np.array([[generated[(*site,n,"N" if n=="N" else "C")] for n in _BACKBONE] for site in residues])
    np.testing.assert_allclose(anchors,bb,atol=2e-5,rtol=0)
    np.save(d/"fixer_heavy.npy",found,allow_pickle=False)
    return {"fixer_extra_atoms_excluded":len(generated)-len(required),
            "fixer_seed":20261218,"fixer_source":"decoded N/CA/C + residue identities"}


def _fixer(d, keys, sites, meta):
    (d/"fixer_request.json").write_text(json.dumps({"keys":keys,"residues":sites}))
    exe = os.environ.get("STAGE7_FIXER_PYTHON") or sys.executable
    cp = subprocess.run([exe,"-B",str(HERE/"stage7_bridge.py"),str(d)],
                        stdout=subprocess.PIPE,text=True)
    if cp.returncode:
        raise RuntimeError(f"PDBFixer worker status {cp.returncode}; inspect stderr")
    rec = json.loads(cp.stdout.strip().splitlines()[-1])
    if "unavailable" in rec:
        raise CompletionUnavailable(rec["unavailable"],meta)
    meta.update(rec)
    return np.load(d/"fixer_heavy.npy",allow_pickle=False)


def reconstruct(keys,coords,out_path,arm,*,billing_sites=None):
    """Return lifted coordinates in the exact supplied atom order and a JSON-able receipt.

    Keys use the rollout five-slot schema (chain, residue ID, residue, atom, element).
    Optional archive site labels preserve source chain IDs and insertion codes.
    """
    if arm not in ("rigid","fixer"):
        raise ValueError(f"unknown lift arm {arm!r}")
    d = Path(out_path).resolve()
    d.mkdir(parents=True,exist_ok=True)
    coords = np.asarray(coords,dtype=np.float64)
    keys = [(str(c),int(i),str(r),str(a),str(e).upper()) for c,i,r,a,e in keys]
    if not keys or coords.shape != (len(keys),3) or not np.isfinite(coords).all():
        raise ValueError("invalid non-finite input or shape")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate input identity")
    # Sort by residue position even when atom records are not in PDB order.
    chains = {c:i for i,c in enumerate(dict.fromkeys(k[0] for k in keys))}
    sites = sorted(set(k[:3] for k in keys),key=lambda s:(chains[s[0]],s[1]))
    if len({s[:2] for s in sites})!=len(sites):
        raise CompletionUnavailable("ambiguous polymer residue identity")
    if billing_sites is None:
        labels = [[c,i,"",r] for c,i,r in sites]
    else:
        if isinstance(billing_sites,dict):
            labels = [list(billing_sites[s]) for s in sites]
        else:
            ordered = list(dict.fromkeys(k[:3] for k in keys))
            by_site = dict(zip(ordered,billing_sites,strict=True))
            labels = [list(by_site[s]) for s in sites]
    if len(set(tuple(s) for s in labels))!=len(labels) or any(l[-1]!=s[-1] for l,s in zip(labels,sites,strict=True)):
        raise ValueError("invalid/ambiguous billed residue labels")
    lookup = {k:i for i,k in enumerate(keys)}
    try:
        indices = np.asarray([[lookup[(*s,a,"N" if a=="N" else "C")] for a in _BACKBONE] for s in sites])
    except KeyError as err:
        raise CompletionUnavailable("missing source backbone atom "+str(err)) from err
    np.save(d/"input_bb.npy",coords[indices],allow_pickle=False)
    (d/"sites.json").write_text(json.dumps(labels))
    meta = _roundtrip(d)
    if hashlib.sha256(Path(meta["payload_path"]).read_bytes()).hexdigest() != meta["token_sha256"]:
        raise RuntimeError("ESM payload changed between processes")
    native = Path(meta["native_bb_path"])
    if hashlib.sha256(native.read_bytes()).hexdigest() != meta["native_bb_sha256"]:
        raise RuntimeError("native backbone artifact changed between processes")
    decoded = np.asarray(np.load(native,allow_pickle=False),dtype=np.float64)
    meta.update(native_indices=indices.tolist(), arm=arm, rigid_donor_billed=False)
    (d/"native_receipt.json").write_text(json.dumps(meta,sort_keys=True,indent=2))
    if arm == "fixer":
        result = _fixer(d,keys,sites,meta)
    else:
        site_ix = {s:i for i,s in enumerate(sites)}
        try:
            result = _rigid(coords,indices,np.array([site_ix[k[:3]] for k in keys]),coords[indices],decoded)
        except CompletionUnavailable as err:
            raise CompletionUnavailable(str(err),meta) from err
    if result.shape != coords.shape or not np.isfinite(result).all():
        raise RuntimeError("invalid reconstructed coordinate array")
    np.testing.assert_allclose(result[indices],decoded,rtol=0,atol=2e-5)
    return result,meta


if __name__ == "__main__":
    try:
        print(json.dumps(_fixer_worker(Path(sys.argv[1]))))
    except CompletionUnavailable as err:
        print(json.dumps({"unavailable":str(err)}))
