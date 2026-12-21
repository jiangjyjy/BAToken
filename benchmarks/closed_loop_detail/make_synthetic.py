# -*- coding: utf-8 -*-
"""
make_synthetic.py -- generate synthetic peptide data to check that the code works
before plugging in real data.

The synthetic data only verify that the code is correct; the numbers obtained on
them must not be taken as expectations for real proteins.

Procedure:
  true coordinates    RDKit generates random peptide conformations, optimises them
                      with MMFF and adds a very small coordinate noise
  coarse coordinates  noise on the backbone; every rotatable side-chain bond is
                      rotated by up to ±5° (mimicking 10° torsion bins), the whole
                      side chain is tilted by a small angle about CA, and a few
                      symmetric residues are flipped by 180°
  codebooks           k-means on the local-frame residuals of the training part,
                      64 codewords per group
  target geometry     median of each bond / bond-angle type over the training part
                      (akin to a table of force-field equilibrium values)

Requires: pip install rdkit
Usage: python make_synthetic.py --out demo_data --n-seq 150 --n-test 36
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

import batoken_cl as tc

AA = "ACDEFGHIKLMNPQRSTVWY"
BACKBONE = {"N": 0, "CA": 1, "C": 2, "O": 3, "OXT": 3}
DEPTH = {"B": 4, "G": 5, "D": 6, "E": 7, "Z": 8, "H": 8}
# RDKit builds neutral Asp, Glu and Arg, whose two terminal atoms are not equivalent
# in MMFF, so they are renamed ASH, GLH and ARN and the core module does not swap them
# as equivalent atoms.
NEUTRAL_NAME = {"ASP": "ASH", "GLU": "GLH", "ARG": "ARN"}
FLIP_AXIS = {"PHE": ("CB", "CG"), "TYR": ("CB", "CG")}


def rot_about_axis(P, a, b, deg):
    """Rotate the point set P by deg degrees about the a->b axis."""
    k = (b - a) / np.linalg.norm(b - a)
    t = np.deg2rad(deg)
    v = P - a
    return a + v * np.cos(t) + np.cross(k, v) * np.sin(t) + \
        np.outer(v @ k, k) * (1 - np.cos(t))


def frames_from_backbone(xyz, res_id, name, n_res):
    R = np.tile(np.eye(3), (n_res, 1, 1))
    for r in range(n_res):
        idx = {str(name[i]): i for i in np.nonzero(res_id == r)[0]}
        ca, n, c = xyz[idx["CA"]], xyz[idx["N"]], xyz[idx["C"]]
        e1 = (c - ca) / np.linalg.norm(c - ca)
        v = n - ca
        e2 = v - (v @ e1) * e1
        e2 /= np.linalg.norm(e2)
        R[r] = np.stack([e1, e2, np.cross(e1, e2)], axis=1)
    return R


def kmeans(X, k, rng, iters=30):
    if X.shape[0] <= k:
        C = np.zeros((k, 3))
        C[:X.shape[0]] = X
        return C
    C = [X[rng.integers(X.shape[0])]]
    d2 = ((X - C[0]) ** 2).sum(1)
    for _ in range(k - 1):                       # k-means++ initialisation
        C.append(X[rng.choice(X.shape[0], p=d2 / d2.sum())])
        d2 = np.minimum(d2, ((X - C[-1]) ** 2).sum(1))
    C = np.array(C)
    for _ in range(iters):
        lab = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            m = lab == j
            if m.any():
                C[j] = X[m].mean(0)
    return C


def build_peptide(seq, seed, n_conf):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSequence(seq)
    molH = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = int(seed)
    ps.useRandomCoords = True
    cids = list(AllChem.EmbedMultipleConfs(molH, n_conf, ps))
    if not cids:
        return None
    AllChem.MMFFOptimizeMoleculeConfs(molH, maxIters=400)
    n = mol.GetNumAtoms()
    info = [a.GetPDBResidueInfo() for a in mol.GetAtoms()]
    topo = dict(
        name=np.array([i.GetName().strip() for i in info]),
        resname=np.array([NEUTRAL_NAME.get(i.GetResidueName().strip(),
                                           i.GetResidueName().strip()) for i in info]),
        res_id=np.array([i.GetResidueNumber() - 1 for i in info]),
        element=np.array([a.GetSymbol() for a in mol.GetAtoms()]),
        bonds=np.array([[b.GetBeginAtomIdx(), b.GetEndAtomIdx()]
                        for b in mol.GetBonds()]),
        ring_bond=np.array([b.IsInRing() for b in mol.GetBonds()]),
    )
    confs = [molH.GetConformer(c).GetPositions()[:n].copy() for c in cids]
    return topo, confs


def topology_keys(topo):
    """Collect bonds and bond angles and give each one a type key used to look up its target value."""
    name, resname, res_id = topo["name"], topo["resname"], topo["res_id"]
    N = name.shape[0]
    nb = defaultdict(list)
    for i, j in topo["bonds"].tolist():
        nb[i].append(j); nb[j].append(i)

    def tag(center, i):
        off = int(res_id[i] - res_id[center])
        return f"{name[i]}{off:+d}" if off else str(name[i])

    bonds, bkeys = [], []
    for i, j in topo["bonds"].tolist():
        a, b = (i, j) if (res_id[i], name[i]) <= (res_id[j], name[j]) else (j, i)
        bonds.append((a, b)); bkeys.append(("b", resname[a], name[a], tag(a, b)))
    angles, akeys = [], []
    for j in range(N):
        ns = sorted(nb[j])
        for x in range(len(ns)):
            for y in range(x + 1, len(ns)):
                i, k = ns[x], ns[y]
                ti, tk = sorted([tag(j, i), tag(j, k)])
                if tag(j, i) != ti:
                    i, k = k, i
                angles.append((i, j, k)); akeys.append(("a", resname[j], ti, name[j], tk))
    return np.array(bonds), bkeys, np.array(angles), akeys, nb


def measure(xyz, bonds, angles):
    L = np.linalg.norm(xyz[bonds[:, 0]] - xyz[bonds[:, 1]], axis=1)
    return L, tc._angles_deg(xyz, angles)


def make_coarse(true, topo, nb, rng, a):
    """Build a mock "base-bitstream decoding result" from the true coordinates."""
    name, resname, res_id = topo["name"], topo["resname"], topo["res_id"]
    is_bb = np.array([n in BACKBONE for n in name])
    coarse = true.copy()
    coarse[is_bb] += rng.normal(0, a.bb_noise, (int(is_bb.sum()), 3))
    ring_bond = {tuple(sorted(b)): r for b, r in zip(topo["bonds"].tolist(), topo["ring_bond"])}

    def distal(j, k):
        seen, stack = {k}, [k]
        while stack:
            x = stack.pop()
            for y in nb[x]:
                if y == j or y in seen:
                    continue
                if is_bb[y] or res_id[y] != res_id[k]:
                    return None
                seen.add(y); stack.append(y)
        return sorted(seen)

    flipped = np.zeros(int(res_id.max()) + 1, dtype=bool)
    for r in range(int(res_id.max()) + 1):
        idx = np.nonzero(res_id == r)[0]
        loc = {str(name[i]): int(i) for i in idx}
        side = [i for i in idx.tolist() if not is_bb[i]]
        if not side:
            continue
        # from nearest to farthest, add an error of up to ±bin/2 to each rotatable bond
        order = sorted(side, key=lambda i: DEPTH.get(name[i][1:2], 9))
        for k in order:
            for j in nb[k]:
                if res_id[j] != r or ring_bond[tuple(sorted((j, k)))]:
                    continue
                if DEPTH.get(name[j][1:2], 3) >= DEPTH.get(name[k][1:2], 9) and name[j] != "CA":
                    continue
                d = distal(j, k)
                if d is None or len(d) < 2:
                    continue
                mv = [x for x in d if x != k]
                coarse[mv] = rot_about_axis(coarse[mv], coarse[j], coarse[k],
                                            rng.uniform(-a.torsion_bin / 2, a.torsion_bin / 2))
        ax = FLIP_AXIS.get(str(resname[idx[0]]))
        if ax and ax[0] in loc and ax[1] in loc and rng.random() < a.p_flip:
            d = distal(loc[ax[0]], loc[ax[1]])
            if d:
                mv = [x for x in d if x != loc[ax[1]]]
                coarse[mv] = rot_about_axis(coarse[mv], coarse[loc[ax[0]]],
                                            coarse[loc[ax[1]]], 180.0)
                flipped[r] = True
        axis = rng.normal(size=3)
        ca = coarse[loc["CA"]].copy()
        coarse[side] = rot_about_axis(coarse[side], ca, ca + axis, rng.normal(0, a.tilt_deg))
        coarse[side] += rng.normal(0, a.template_noise, (len(side), 3))
    return coarse, is_bb, flipped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--n-seq", type=int, default=150, help="number of random sequences")
    ap.add_argument("--n-conf", type=int, default=3, help="conformations per sequence")
    ap.add_argument("--n-test", type=int, default=36, help="number of structures held out for testing and written to disk")
    ap.add_argument("--length", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--true-noise", type=float, default=0.012, help="noise added to the true coordinates (Å)")
    ap.add_argument("--bb-noise", type=float, default=0.064, help="per-coordinate noise on the coarse backbone (Å)")
    ap.add_argument("--torsion-bin", type=float, default=10.0)
    ap.add_argument("--tilt-deg", type=float, default=7.0, help="standard deviation of the rigid side-chain tilt (degrees)")
    ap.add_argument("--template-noise", type=float, default=0.03)
    ap.add_argument("--p-flip", type=float, default=0.05, help="probability that a symmetric residue is flipped")
    ap.add_argument("--k", type=int, default=64)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    records = []
    for s in range(a.n_seq):
        seq = "".join(rng.choice(list(AA), a.length))
        built = build_peptide(seq, a.seed * 100003 + s, a.n_conf)
        if built is None:
            continue
        topo, confs = built
        keys = topology_keys(topo)
        for c, xyz in enumerate(confs):
            true = xyz + rng.normal(0, a.true_noise, xyz.shape)
            coarse, is_bb, flipped = make_coarse(true, topo, keys[4], rng, a)
            records.append(dict(id=f"syn{s:04d}_{seq}_{c}", topo=topo, keys=keys,
                                true=true, coarse=coarse, is_bb=is_bb, flipped=flipped))
        if (s + 1) % 25 == 0:
            print(f"  generated {s + 1}/{a.n_seq} sequences")
    # conformations of the same sequence never span train and test
    seq_ids = sorted({r["id"].rsplit("_", 1)[0] for r in records})
    test_seqs = set(seq_ids[-max(1, a.n_test // a.n_conf):])
    train = [r for r in records if r["id"].rsplit("_", 1)[0] not in test_seqs]
    test = [r for r in records if r["id"].rsplit("_", 1)[0] in test_seqs][:a.n_test]

    # target geometry: per-type medians over the training part
    pool = defaultdict(list)
    for r in train:
        bonds, bkeys, angles, akeys, _ = r["keys"]
        L, A = measure(r["true"], bonds, angles)
        for k, v in zip(bkeys, L): pool[k].append(v)
        for k, v in zip(akeys, A): pool[k].append(v)
    target = {k: float(np.median(v)) for k, v in pool.items() if len(v) >= 5}

    # codebooks: local-frame residuals of the training part
    def group_of(name):
        return BACKBONE[name] if name in BACKBONE else DEPTH.get(name[1:2], 8)

    resid = defaultdict(list)
    for r in train:
        t = r["topo"]
        r["frame_R"] = frames_from_backbone(r["coarse"], t["res_id"], t["name"],
                                            int(t["res_id"].max()) + 1)
        loc = np.einsum("nji,nj->ni", r["frame_R"][t["res_id"]], r["true"] - r["coarse"])
        for i, n in enumerate(t["name"]):
            resid[group_of(str(n))].append(loc[i])
    G = max(resid) + 1
    codebooks = np.zeros((G, a.k, 3))
    for g in range(G):
        codebooks[g] = kmeans(np.array(resid[g]), a.k, rng)
    np.save(os.path.join(a.out, "codebooks.npy"), codebooks)

    n_flip = 0
    for r in test:
        t = r["topo"]
        bonds, bkeys, angles, akeys, _ = r["keys"]
        kb = [i for i, k in enumerate(bkeys) if k in target]
        ka = [i for i, k in enumerate(akeys) if k in target]
        frame_R = frames_from_backbone(r["coarse"], t["res_id"], t["name"],
                                       int(t["res_id"].max()) + 1)
        group = np.array([group_of(str(n)) for n in t["name"]])
        fields = dict(
            coarse_xyz=r["coarse"], true_xyz=r["true"], res_id=t["res_id"],
            frame_R=frame_R, group=group, is_backbone=r["is_bb"],
            bonds=bonds[kb], bond_len=np.array([target[bkeys[i]] for i in kb]),
            angles=angles[ka], angle_deg=np.array([target[akeys[i]] for i in ka]),
            atom_name=t["name"], res_name=t["resname"], element=t["element"],
        )
        tc.save_structure(os.path.join(a.out, r["id"] + ".npz"), **fields)
        n_flip += int(r["flipped"].sum())
    meta = dict(vars(a), n_train=len(train), n_test=len(test), n_flipped_test=n_flip,
                groups="0 N,1 CA,2 C,3 O/OXT,4 beta,5 gamma,6 delta,7 epsilon,8 zeta/eta")
    with open(os.path.join(a.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{len(train)} training structures (used only for codebooks and target values), {len(test)} test structures written; "
          f"{n_flip} flipped residues in the test set -> {a.out}/")


if __name__ == "__main__":
    main()
