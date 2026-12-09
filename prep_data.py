"""Step 0: turn GOLD_XYZ_OSC.0001_1024.hdf5 into a compact, normalised subset.

RadioML 2018.01A: X (2,555,904, 1024, 2), Y one-hot (24), Z = SNR (-20..+30 dB, step 2).
Data is stored in contiguous blocks of 4096 frames per (modulation, SNR).
Some modulation classes are held out as "unknown" for open-set evaluation.
"""
import argparse, json, os
import h5py
import numpy as np
from common import MODS


def normalize_iq(x):
    """Per-frame RMS normalization; matches inference in decision_engine.py.
    x: (n, 1024, 2) float array -> (n, 2, 1024) float16.
    """
    x = np.asarray(x, dtype=np.float32)
    rms = np.sqrt((x ** 2).sum(-1).mean(-1))[:, None, None] + 1e-9
    x = x / rms
    return x.transpose(0, 2, 1).astype(np.float16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--h5", required=True)
    p.add_argument("--out", default="data")
    p.add_argument("--per_block", type=int, default=1024, help="frames kept per (mod,SNR); 512 if RAM < 16 GB")
    p.add_argument("--unknown", nargs="+", default=["GMSK", "AM-SSB-SC", "32APSK", "OOK"])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    with h5py.File(a.h5, "r") as f:
        N = f["X"].shape[0]
        # Detect contiguous (class,snr) blocks. RadioML 2018.01A uses fixed 4096,
        # but we support arbitrary layouts (including fake/smoke HDF5s).
        y0 = f["Y"][:].argmax(1)
        z0 = f["Z"][:].reshape(-1).astype(int)
        change = np.where((y0[1:] != y0[:-1]) | (z0[1:] != z0[:-1]))[0] + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [N]])
        cls = y0[starts]
        snr = z0[starts]
        B = int(np.median(ends - starts))
        print(f"detected {len(starts)} blocks, median block size={B}")

        unk_ids = [MODS.index(m) for m in a.unknown]
        known_ids = [i for i in range(len(MODS)) if i not in unk_ids]
        remap = {c: i for i, c in enumerate(known_ids)}

        Xk, yk, sk, bk, Xu, su = [], [], [], [], [], []
        for n, (s, e, c, z) in enumerate(zip(starts, ends, cls, snr)):
            blk = f["X"][s:e]
            take = min(a.per_block, len(blk))
            idx = np.sort(rng.choice(len(blk), take, replace=False))
            x = normalize_iq(blk[idx])
            if c in unk_ids:
                Xu.append(x); su.append(np.full(len(x), z, dtype=np.int16))
            else:
                Xk.append(x); yk.append(np.full(len(x), remap[c], dtype=np.int64))
                sk.append(np.full(len(x), z, dtype=np.int16))
                bk.append(np.full(len(x), n, dtype=np.int32))  # block id for leakage-safe split
            if n % 50 == 0:
                print(f"block {n}/{len(starts)}")

    Xk, yk, sk, bk = np.concatenate(Xk), np.concatenate(yk), np.concatenate(sk), np.concatenate(bk)
    # Split by block id to avoid frame-level leakage across train/val/test.
    block_ids = np.unique(bk)
    rng.shuffle(block_ids)
    n = len(block_ids)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    assign = {}
    for i, bid in enumerate(block_ids):
        assign[bid] = 0 if i < n_tr else (1 if i < n_tr + n_va else 2)
    split = np.array([assign[b] for b in bk], dtype=np.int8)
    np.save(f"{a.out}/Xk.npy", Xk); np.save(f"{a.out}/yk.npy", yk)
    np.save(f"{a.out}/snrk.npy", sk); np.save(f"{a.out}/split.npy", split)
    Xu_arr = np.concatenate(Xu) if Xu else np.empty((0, 2, 1024), dtype=np.float16)
    su_arr = np.concatenate(su) if su else np.empty((0,), dtype=np.int16)
    np.save(f"{a.out}/Xu.npy", Xu_arr); np.save(f"{a.out}/snru.npy", su_arr)
    meta = {"known": [MODS[i] for i in known_ids], "unknown": a.unknown,
            "per_block": a.per_block, "seed": a.seed, "n_known": int(len(Xk)), "n_unknown": int(len(Xu_arr))}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=2)
    print("known:", Xk.shape, "unknown:", Xu_arr.shape)
    print("split counts:", {k: int((split == k).sum()) for k in range(3)})


if __name__ == "__main__":
    main()
