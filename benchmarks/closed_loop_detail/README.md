# Closed-loop protein side-chain detail coding

Code for the closed-loop detail layer (paper §2.2, Table 4). The detail layer adds, for each protein side-chain atom, one 6-bit index into an element-grouped 64-entry residual codebook, expressed in the residue's backbone frame.

The decoder output is not `coarse + R · codeword` alone: a deterministic intra-residue projection (`stage`) follows it. The projection runs Levenberg–Marquardt on flat-bottom distance constraints: bond lengths, bond angles written as 1–3 distance windows, narrower windows at sp2 centres, and para distances in aromatic rings. The backbone stays fixed and only side-chain atoms move. **Closed-loop** encoding chooses the codes for which `stage(raw)`, not `raw`, lies closest to the experimental coordinates (decode-then-select). An optional 1-bit flag per symmetric residue (PHE, TYR, ASP, GLU, ARG) swaps equivalent terminal atoms. The codebooks and the bitstream format are the same as for nearest-codeword encoding.

## Files

| File | Purpose |
|---|---|
| `batoken_cl.py` | numpy-only library: projection, the `nearest` / `closed` / `penalty` encoders, symmetry flip |
| `run_closedloop.py` | command-line entry point (`check`, `tune`, `run`, `decode`) |
| `make_synthetic.py` | builds a small synthetic peptide dataset for smoke tests (needs RDKit); its numbers are not expectations for real proteins |
| `hard_gate.py` | wraps check, tune and verify as machine-readable pass/fail gates |
| `test_batoken_cl.py` | unit tests, numpy only: `pytest -q` |
| `score_closedloop.py`, `report_experiment.py` | geometry / energy scoring against the archived validation assay and the final report; these import archive modules that are not included in this repository and need OpenMM |

## Usage

```bash
python run_closedloop.py check  --data DIR --codebooks codebooks.npy                 # validate exports, saturation and flip diagnostics
python run_closedloop.py tune   --data DIR --codebooks codebooks.npy --limit 100     # scan angle / planar windows on a dev set
python run_closedloop.py run    --data DIR --codebooks codebooks.npy --out OUT       # compare settings, write per_structure.csv, summary.md/json
python run_closedloop.py decode --data DIR --codebooks codebooks.npy --codes CODES --out OUT   # rebuild coordinates from codes only
```

`run` compares the settings base, nearest, nearest + stage, penalty (optional), closed + stage and closed + flip + stage. Add `--save-coords` to also write `coords/*.npz`, which `decode` can read back through `--codes`. The default keys there are `codes_closed_flip` and `flip_closed_flip`.

Smoke test on synthetic data:

```bash
python make_synthetic.py --help        # on a non-UTF-8 console, set PYTHONIOENCODING=utf-8 first
```

## Input format

`--data DIR` holds one `.npz` per structure (the file stem is the structure name). `--codebooks` is a `.npy` array of shape `(G, 64, 3)`.

Required fields (N atoms, R residues, B bonds, A angles):

| Field | Shape | Meaning |
|---|---|---|
| `coarse_xyz` | (N, 3) | heavy-atom coordinates decoded from the base bitstream |
| `res_id` | (N,) | residue index, 0 … R−1 |
| `frame_R` | (R, 3, 3) | rotation from the residue frame to global (`check` detects a transposed export) |
| `group` | (N,) | codebook group; −1 means no detail code |
| `is_backbone` | (N,) | True for N, CA, C, O |
| `bonds`, `bond_len` | (B, 2), (B,) | bonded pairs and target lengths in Å (0.5–3.5) |
| `angles`, `angle_deg` | (A, 3), (A,) | i–j–k with vertex j, target angles in degrees (30–180) |

Optional fields:

| Field | Meaning |
|---|---|
| `true_xyz` (N, 3) | experimental coordinates; needed by `check`, `tune` and `run`, never read by `decode` |
| `angle_tol_deg` (A,) | per-angle window; NaN uses the global window |
| `extra_pairs`, `extra_lo`, `extra_hi` | extra distance intervals |
| `mobile` (N,) | atoms the projection may move |
| `codes_ref` (N,), `decoded_ref` (N, 3) | output of the reference encoder/decoder, for cross-checking |
| `atom_name`, `res_name`, `element` (N,) | without names, planar windows, ring-para constraints and flip bits are off; without `element`, the covalent-radius bond check is skipped |
