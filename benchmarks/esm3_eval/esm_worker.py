"""Persistent frozen ESM3 structure encoder/decoder with billed, replayed token archives."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import traceback
import zlib

import numpy as np

WEIGHTS = {
    "encoder": "467acbaee703ba3ccde6e75241a912a316952e5ff071355f85c1d33c68704f40",
    "decoder": "3b726258a44274792b40ce7ea307e10c5da09936368a4ffa2970264d909da65b",
}
VQVAE_MODULE = "f78969f3d11b3af7077898350dca78762b5825ad3bc80181774e7ab2cc93b74b"


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive(path, labels, codes):
    """Same zlib9 site list + packed 12-bit stream profile as the panel codec."""
    codes = np.asarray(codes, dtype=np.int64)
    if codes.shape != (len(labels),) or np.any((codes < 0) | (codes >= 4096)):
        raise ValueError("invalid residue token stream")
    bits = ((codes[:, None] >> np.arange(12)) & 1).astype("uint8")
    packed = np.packbits(bits, bitorder="little").tobytes()
    sites = json.dumps(labels, separators=(",", ":")).encode()
    blob = zlib.compress(struct.pack("<III", len(sites), len(codes), 12) + sites + packed, 9)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(path)
    on_disk = path.read_bytes()
    if on_disk != blob:
        raise RuntimeError("bitstream write/read mismatch")
    raw = zlib.decompress(on_disk)
    size, count, width = struct.unpack_from("<III", raw)
    decoded_labels = json.loads(raw[12:12+size])
    bb = np.unpackbits(np.frombuffer(raw[12+size:], dtype=np.uint8), bitorder="little")
    if count != len(labels) or width != 12 or len(bb) != ((12*count+7)//8)*8 or bb[12*count:].any():
        raise RuntimeError("bitstream header or padding mismatch")
    restored = bb[:count*width].reshape(count, width) @ (1 << np.arange(width))
    if decoded_labels != labels or not np.array_equal(restored, codes):
        raise RuntimeError("decoded token or site identities changed")
    return restored, decoded_labels, hashlib.sha256(on_disk).hexdigest(), len(on_disk)


def with_breaks(labels):
    """Derive chainbreak special-token positions exclusively from archived chain IDs."""
    positions = []
    cursor = 0
    seen = set()
    for i, site in enumerate(labels):
        if i == 0 or site[0] != labels[i-1][0]:
            if site[0] in seen:
                raise ValueError("interleaved chains cannot be decoded as contiguous blocks")
            seen.add(site[0])
            if i:
                cursor += 1
        positions.append(cursor)
        cursor += 1
    return positions, cursor


class Worker:
    def __init__(self):
        from importlib.metadata import version
        import torch
        from esm.models import vqvae
        from esm.tokenization.structure_tokenizer import StructureTokenizer

        if version("esm") != "3.2.3" or file_sha(vqvae.__file__) != VQVAE_MODULE:
            raise RuntimeError("esm release or official VQ-VAE source hash mismatch")
        self.device = torch.device(os.environ.get("STAGE7_DEVICE","cuda:0"))
        self.tokenizer = StructureTokenizer()
        torch.set_num_threads(1)
        self.hashes = {}
        for name, expected in WEIGHTS.items():
            path = Path(os.environ["STAGE7_ESM_WEIGHTS"]) / (name+".pth")
            self.hashes[name] = file_sha(path)
            if self.hashes[name] != expected:
                raise RuntimeError("unexpected SHA-256 for " + str(path))
            if name == "encoder":
                model = vqvae.StructureTokenEncoder(d_model=1024,n_heads=1,v_heads=128,n_layers=2,d_out=128,n_codes=4096)
            else:
                model = vqvae.StructureTokenDecoder(d_model=1280,n_heads=20,n_layers=30)
            model.load_state_dict(torch.load(path,mmap=True,map_location="cpu",weights_only=True),strict=True)
            setattr(self,name,model.eval().to(self.device))
        self.validated_coordinate_head = False

    def run(self, directory):
        import torch
        from esm.utils.encoding import tokenize_structure
        from esm.utils.constants import esm3 as C
        bb = np.load(directory/"input_bb.npy",allow_pickle=False)
        labels = json.loads((directory/"sites.json").read_text())
        pos, span = with_breaks(labels)
        if bb.shape != (len(labels),3,3) or not np.isfinite(bb).all():
            raise ValueError("incomplete encoder input")
        atom37 = torch.full((span,37,3), torch.inf, dtype=torch.float32)
        atom37[pos,:3] = torch.from_numpy(bb.astype(np.float32))
        with torch.inference_mode():
            _, _, encoded = tokenize_structure(atom37,self.encoder,self.tokenizer,add_special_tokens=True)
            site_codes = encoded[1:-1][pos].cpu().numpy()
            carry = directory/"stream.esm3"
            restored, decoded_labels, digest, size = archive(carry,labels,site_codes)
            del encoded, site_codes
            pos, span = with_breaks(decoded_labels)
            wire = np.full(span+2,C.STRUCTURE_CHAINBREAK_TOKEN,dtype=np.int64)
            wire[0],wire[-1] = C.STRUCTURE_BOS_TOKEN,C.STRUCTURE_EOS_TOKEN
            wire[np.asarray(pos)+1] = restored
            tokens = torch.from_numpy(wire).unsqueeze(0).to(self.device)
            # Official coordinate path; skip quadratic pairwise confidence heads in full runs.
            ids = torch.zeros_like(tokens)
            h,_,_ = self.decoder.decoder_stack(self.decoder.embed(tokens),affine=None,
                affine_mask=None,sequence_id=ids,chain_id=ids)
            _, geom = self.decoder.affine_output_projection(h,affine=None,affine_mask=ids.bool())
            if not self.validated_coordinate_head and span <= 700:
                ref = self.decoder.decode(tokens)["bb_pred"]
                torch.testing.assert_close(geom,ref,rtol=1e-5,atol=1e-5)
                self.validated_coordinate_head=True
            xyz = geom[0,1:-1][pos].float().cpu().numpy()
        if xyz.shape != bb.shape or not np.isfinite(xyz).all():
            raise RuntimeError("invalid native decoded N/CA/C coordinates")
        native = directory/"native_bb.npy"
        np.save(native,xyz,allow_pickle=False)
        return dict(payload_path=str(carry), native_bb_path=str(native), token_sha256=digest,
                    native_bb_sha256=file_sha(native),payload_bytes=size,bit_per_res=8*size/len(labels),
                    token_readback_verified=True, esm_version="3.2.3",weights=self.hashes,
                    vqvae_module_sha256=VQVAE_MODULE,nres=len(labels), n_chainbreaks=span-len(labels),
                    coordinate_head_crosschecked=self.validated_coordinate_head,
                    input_bb_sha256=file_sha(directory/"input_bb.npy"))


def main():
    from contextlib import redirect_stdout
    protocol = sys.stdout
    with redirect_stdout(sys.stderr):
        worker = Worker()
        for line in sys.stdin:
            try:
                record = {"ok":True,"meta":worker.run(Path(json.loads(line)["directory"]))}
            except Exception:
                record = {"ok":False,"error":traceback.format_exc()}
            print(json.dumps(record),file=protocol,flush=True)


if __name__ == "__main__":
    main()
