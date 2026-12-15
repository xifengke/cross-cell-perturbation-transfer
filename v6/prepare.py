"""Prepare label-blind partitions and batch sufficient statistics. No prediction here."""
import argparse
import hashlib
import time
import h5py
import numpy as np
from response import log_normalize
from stage1_audit import Screen
from .protocol import (CACHE, ROOT, G, IDS, GENES, LOCK, SPLITS, HERE, LINES,
                       MAN, MULTI, SEED, check, digest, write, read)


def order(rows, tag):
    return np.array(sorted(rows, key=lambda i: hashlib.sha256(
        f"{tag}:{i}".encode()).digest()), dtype=int)


def prepare(line):
    folder = CACHE / line
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "inputs.json"
    if stamp.exists():
        m = read(stamp)
        check(m["folds"] == LOCK and m["prep"] == digest(__file__), "incompatible cache")
        check(all(digest(folder/k)==v for k,v in m["files"].items()), "cache digest")
        print(line, "verified cache", flush=True)
        return
    start = time.time()
    manifest = MAN["inputs"][line]
    path = ROOT / "data" / "raw" / manifest["file"]
    check(digest(path,"md5") == manifest["catalog_md5"], "raw digest")
    with h5py.File(path) as h:
        s = Screen(h)
        labels = {next(iter(ids)):label for label, ids in s.targets_by_condition.items() if len(ids)==1}
        mp = {labels[g]:j for j,g in enumerate(IDS)}
        pos = {g:j for j,g in enumerate(s.genes)}
        cols = [pos[g] for g in GENES]
        batches = sorted(s.controls_by_batch)
        lookup = {b:i for i,b in enumerate(batches)}
        bb = np.array([lookup.get(b,-1) for b in s.batches])
        group = np.array([mp.get(c,-1) for c in s.conditions])
        group[~s.matched] = -1
        ctrl = s.control & (bb >= 0)
        group[ctrl] = len(IDS)+bb[ctrl]
        rows = np.flatnonzero(group>=0)
        grp, batch = group[rows], bb[rows]
        X = np.empty((len(rows), G), dtype=np.float32)
        step = s.matrix.chunks[0] if s.matrix.chunks else 512
        for ix in range(0,len(group),step):
            a,b = np.searchsorted(rows,[ix, ix+step])
            if b>a:
                y,ok = log_normalize(s.matrix[ix:ix+step][rows[a:b]-ix][:,cols])
                check(ok.all(), "empty library on common axis")
                X[a:b] = y
    print(line, "extracted", X.shape, round(time.time()-start,1), flush=True)
    B, N = len(batches), len(IDS)
    groups = [np.flatnonzero(grp==j) for j in range(N+B)]
    counts = np.array(list(map(len,groups)))
    check(counts[:620].min()>=2 and counts[N:].min()>=5 and counts.min()>0, "cannot split")
    allrows = [order(rows[g], f"v6-control:{line}:{b}") for b,g in zip(batches,groups[N:])]
    controls = [np.searchsorted(rows,a) for a in allrows]
    # Groupwise shuffle is independent of perturbation labels. Thirds and fifths
    # are used in separate experiments, never pooled inside one fit.
    def moments(k):
        u = np.empty((k,B,G))
        size = np.zeros((k,B), dtype=int)
        ss = np.zeros((k,G))
        detection = np.zeros((k,G))
        for j,g in enumerate(controls):
            for r in range(k):
                z = X[g[r::k]].astype(float)
                size[r,j] = len(z)
                detection[r] += np.count_nonzero(z, axis=0)
                u[r,j] = z.mean(0)
                ss[r] += ((z-u[r,j])**2).sum(0)
        return u, size, np.sqrt(ss/(size.sum(1)-B)[:,None]), detection/size.sum(1)[:,None]
    u1,n1,sd1,d1 = moments(1)
    u,n,sd,det = moments(3)
    f,n5,_,_ = moments(5)
    check(np.all(n.sum(0)==n1[0]) and np.all(n5.sum(0)==n1[0]), "lost controls")
    check(np.allclose((u*n[:,:,None]).sum(0),u1[0]*n1[0,:,None]), "control sum")
    check(np.allclose((f*n5[:,:,None]).sum(0),u1[0]*n1[0,:,None]), "five sum")
    files = []
    def save(key,data):
        name = key+".npy"
        np.save(folder/name,data,allow_pickle=False)
        files.append(name)
    save("control", np.concatenate([u1,u,f]))
    save("control_n",np.vstack([n1,n,n5]))
    save("sd",np.vstack([sd1,sd]))
    save("detect",np.vstack([d1,det]))
    # Only the support rows are exposed to each target's fitting code.
    means = np.empty((N,G))
    ct = np.empty((N,B), dtype=int)
    half_path = folder/"half.npy"
    half = np.lib.format.open_memmap(half_path,mode="w+",dtype="float32",shape=(620,SPLITS,G))
    half_ct = np.zeros((620,SPLITS,B), dtype=np.int32)
    rare = np.isin(batches,["21","36"]) if line=="HepG2" else np.zeros(B,bool)
    no_small = np.empty((620,G))
    for j,g in enumerate(groups[:N]):
        z = X[g].astype(float)
        means[j] = z.mean(0)
        ct[j] = np.bincount(batch[g],minlength=B)
        if j>=620:
            continue
        # Store one case half. The other is reconstructed from total sums.
        good = ~rare[batch[g]]
        no_small[j] = z[good].mean(0) if good.any() else np.nan
        weights = np.zeros((SPLITS,len(g)))
        for rep in range(SPLITS):
            ii = order(rows[g],f"{line}:{SEED+rep}")
            chosen = np.searchsorted(rows[g],ii[rep%2::2])
            half_ct[j,rep] = np.bincount(batch[g[chosen]],minlength=B)
            weights[rep,chosen] = 1/len(chosen)
        half[j] = weights @ z
    half.flush()
    del half,X
    files.append(half_path.name)
    save("half_n",half_ct)
    save("no_small",no_small)
    save("rare",rare)
    save("counts",ct)
    save("case",means)
    full = means - ct@u1[0]/ct.sum(1,keepdims=True)
    save("source",full)
    for r in range(4):
        ctrl_mean = u[r] if r<3 else f[0]
        save("support"+str(r), means[620:] - ct[620:]@ctrl_mean/ct[620:].sum(1,keepdims=True))
    # Integrity check of aggregation against the historical cache. No scores.
    worst = 0.
    for part, idx in (("source_fit",np.arange(620)),("adaptation",np.arange(620,N))):
        ref = MAN["panels"][line+"_"+part]
        file = MULTI/ref["file"]
        check(digest(file)==ref["fixture_sha256"], "reference hash")
        with np.load(file) as old:
            key = {v:i for i,v in enumerate(old["conditions"])}
            pick = [key[IDS[i]] for i in idx]
            check(np.array_equal(GENES, old["genes"]), "gene order")
            check(np.array_equal(ct[idx].sum(1),old["case_counts"][pick]), "case counts")
            worst = max(worst,float(np.max(np.abs(old["delta"][pick]-full[idx]))))
    check(worst<1e-5, "delta mismatch")
    write(stamp, dict(folds=LOCK, prep=digest(HERE/"prepare.py"), raw_md5=manifest["catalog_md5"],
        line=line,batches=list(map(str,batches)), n_controls=int(n.sum()),
        min_batch=int(n1.min()),n_cases=int(ct.sum()), min_case=int(ct[:620].sum(1).min()),
        delta_check=worst, files={name:digest(folder/name) for name in files}))
    print(line,"ready",round(time.time()-start,1),"seconds, max abs",worst,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--line",choices=LINES)
    args = parser.parse_args()
    for name in ([args.line] if args.line else LINES):
        prepare(name)
