"""Audit saved tables and one full-data primary block via direct, dense predictions."""
import csv
import argparse
import numpy as np
from .protocol import (RESULT,HERE,SPEC,TARGET,ROOT,read,digest,check,write,G)
from .predict import root
from .score import verify
from .metrics import observed,load_npz


def literal():
    # Independently compute the first primary pair for all 101 permutations,
    # from two reconstructed target predictions. No Gram formula or gain shortcut.
    verify(False)
    d = root(False)/"r0f0"
    hashes = read(d/"index.json")
    for key in ["source","p0_0_20","p1_0_20","p2_0_20"]:
        check(digest(d/(key+".npz"))==hashes[key],key)
    s = load_npz(d/"source.npz")
    q = s["q"][:2]
    keep = ~np.isin(np.arange(G),TARGET[q])
    src = s["src"][:,:2]
    x = src.mean(0)
    results = []
    for r in range(3):
        p = load_npz(d/f"p{r}_0_20.npz")
        rows = np.vstack([src.reshape(4,-1),p["mean"]])[:,keep]
        _,sing,vt = np.linalg.svd(rows,full_matrices=False)
        v = vt[sing>sing[0]*1e-10]
        def score(y):
            e = y[...,keep]
            return np.mean((e-(e@v.T)@v)**2,axis=-1)
        y = np.stack([observed(line,r,q) for line in SPEC["roles"][0]["targets"]])
        actual = y[0,0]-y[1,0]-y[0,1]+y[1,1]
        out = [score(actual)]
        for method in ["a1","a2"]:
            yh = []
            for t in range(2):
                d0 = x-p["mx"]
                plain = p["mean"][t]+p["alpha"][t]*d0
                u = d0@s["v"]
                b = p[method][t,:101]
                adj = u*b[:,None,:] if method=="a1" else u@b
                yh.append(plain+adj@s["v"].T)
            dy = yh[0]-yh[1]
            loss = score(dy[:,0]-dy[:,1]-actual)
            out.extend([out[0]-loss[0],out[0]-np.mean(loss[1:])])
        results.append(out)
    with np.load(root(False)/"assessment/r0f0.npz") as z:
        fast = [z["n20_"+k][0,0] for k in ("null","a1","a1_wrong","a2","a2_wrong")]
    absolute = np.max(np.abs(np.mean(results,axis=0)-fast))
    check(absolute<1e-11,"Dense and factorized primary results disagree")
    return float(absolute)


def verify_files():
    run = read(RESULT/"run.json")
    for rootdir,hashes in [(RESULT,run["files"]),(HERE,run["code"])]:
        for file,h in hashes.items():
            check(digest(rootdir/file)==h,"digest mismatch: "+file)
    with np.load(RESULT/"paired_scores.npz") as p:
        check(p["n20_a1"].shape==(6,10,310),"incomplete")
        with (RESULT/"comparisons.csv").open(encoding="utf8") as f:
            data = {r["comparison"]:float(r["mean"]) for r in csv.DictReader(f)}
        for name,key in (("zero",None),("wrong","a1_wrong"),("matched","a1_matched"),("bi","bi")):
            diff = p["n20_a1"]-(0 if key is None else p["n20_"+key])
            check(abs(data["n20_a1_vs_"+name]-diff.mean())<1e-14,"inconsistent comparison "+name)
    print("Output hashes and primary comparisons verified")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense",action="store_true")
    parser.add_argument("--files-only",action="store_true")
    args = parser.parse_args()
    if not args.dense:
        verify_files()
    if not args.files_only:
        err = literal()
        print("maximum absolute difference",err)
        if not args.dense:
            write(RESULT/"verification.json",dict(summary_sha256=digest(RESULT/"run.json"),
                verifier=digest(__file__),dense_max_error=err,pair="r0f0 draw 0 first pair, all rotations",
                marker_sha256=digest(RESULT/"marker_contrast.csv")))
