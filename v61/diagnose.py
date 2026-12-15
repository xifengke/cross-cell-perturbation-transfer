"""Post-hoc challenge to the secondary asym50 result. Never changes the registered decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from v6.metrics import (observed, Frame, directions, pair_mask, interaction, diff, lowrank_gain)
from .common import (G, TARGET, SPEC, DRAWS, OUT, Bootstrap, old_load, array, csvout,
                     check, jobs, digest, write, read, HERE)
from .fit import factor, prior, ridge, loo, weights
from .score import scorer, verify


def grid50(d, t, a):
    """Same grid as fit.asym, independently evaluated across all label assignments."""
    optimum = np.full_like(a + d[:, 0], np.inf)
    result = np.zeros_like(optimum)
    cost = (d*d).sum(1).mean(-1, keepdims=True)
    for w in np.linspace(0., 1., 21):
        y = d*w
        sq = (y-t)**2
        val = np.where(np.abs(y)>np.abs(t), 50*sq, sq).sum(1) + cost*(w-a)**2
        result[val < optimum] = w
        optimum = np.minimum(optimum, val)
    return result


def same_length(full, small):
    den = np.linalg.norm(full, axis=-1, keepdims=True)
    num = np.linalg.norm(small, axis=-1, keepdims=True)
    matched = full*(num/np.maximum(den, 1.e-25))
    np.testing.assert_allclose(np.linalg.norm(matched,axis=-1), num[...,0], atol=1.e-10)
    return matched


def replay(s, z, info, p, r, role, perm):
    ids = p["ids"]
    mask = TARGET[ids]
    mask = mask[mask>=0]
    src = np.stack([array(t, "source")[ids] for t in role["sources"]])
    src[:, :, mask] = 0.
    ct = np.stack([array(t, "counts")[ids].sum(1) for t in role["sources"]])
    v = info["v"]
    h, w = ridge(src.mean(0)@v, info["ridge"])
    delta = []
    gates = []
    for i, line in enumerate(role["targets"]):
        y = array(line, "support"+str(r))[ids-620]
        y[:, mask] = 0.
        f = prior(s["context"],src,ct,z["context"][i],z["corr"][i],s["b16"])
        f[:, mask] = 0.
        resid = (y@v)[perm]-f@v
        d,t = loo(resid,h)
        a,_ = weights(d,t)
        g = grid50(d,t,a)
        beta = (w@resid)*g[:,None,:]
        np.testing.assert_allclose(beta[0],p["asym50"][i],atol=1.e-10)
        delta.append(beta)
        gates.append(g[0])
    return np.stack(gates), (diff(info["xq"])@(delta[0]-delta[1])).transpose(1,0,2)


def block(job):
    ri, _ = job
    role = SPEC["roles"][ri]
    load = scorer(job, False)
    old = old_load(job)
    info = load("basis")
    s = old("source")
    q = info["q"]
    mask = pair_mask(TARGET[q],G)
    rows, gates = [], []
    for r in range(3):
        z = old("zero"+str(r))
        y = np.stack([observed(line,r,q) for line in role["targets"]])
        err = interaction(y-z["ab"])
        for seed, ids in enumerate(DRAWS):
            key = f"p{r}_{seed}_20"
            p = load(key)
            check(np.array_equal(ids,p["ids"]),"wrong support draw")
            gate, co = replay(s,z,info,p,r,role,old(key)["perms"])
            gates.append(gate)
            pred = factor(info["xq"],p)
            eq = same_length(pred["full"],pred["asym50"])
            fr = Frame(directions(s["src"],mask,p["ybar"]),mask)
            comp = fr.components(info["v"], fr.remove(err))
            gain = lowrank_gain(fr,comp,co)
            aux = np.stack([interaction(eq),co[:,1:101].mean(1)],axis=1)
            val = lowrank_gain(fr,comp,aux)
            np.testing.assert_allclose(interaction(pred["asym50"]),co[:,0],atol=1.e-10)
            if seed == 0:
                direct = fr.loss(err)-fr.loss(err-interaction(eq)@info["v"].T)
                np.testing.assert_allclose(direct,val[:,0],atol=1.e-11)
            align = 2*(co[:,0]*comp[1]).sum(1)/fr.g
            rows.append(dict(fifty=gain[:,0], wrong=gain[:,1:101].mean(1),
                             stratified=gain[:,101:].mean(1), equal=val[:,0], avg_wrong=val[:,1],
                             alignment=align, cost=align-gain[:,0]))
    return {k:np.stack([x[k] for x in rows]).reshape(3,10,62).mean(0)
            for k in rows[0]}, np.stack(gates)


def main(workers):
    seal = verify(False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = []
        for i, row in enumerate(pool.map(block, jobs(False))):
            parts.append(row)
            if (i+1)%5 == 0:
                print("post-hoc replay", i+1, flush=True)
    a = {k:np.stack([p[0][k] for p in parts]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
         for k in parts[0][0]}
    gates = np.stack([p[1] for p in parts])
    with np.load(OUT/"measurements.npz") as saved:
        np.testing.assert_allclose(a["fifty"],saved["asym50"],atol=1.e-11)
        scale = 100/saved["null"].mean()
        top = saved["asym50_top"]-saved["v4_top"]
        mae, ref = saved["asym50_mae"],saved["v4_mae"]
    np.savez_compressed(OUT/"posthoc.npz",**a,gates=gates)
    records = []
    boot = Bootstrap()
    def add(name, x, unit="R", base=None):
        row = dict(contrast=name,unit=unit,**boot.interval(x,base))
        records.append(row)
        print(name, *(round(row[k],6) for k in ("mean","low","high")))
    for k in ("fifty","equal","alignment","cost"):
        add(k,a[k]*scale)
    for k in ("equal","wrong","stratified","avg_wrong"):
        add("fifty_vs_"+k,(a["fifty"]-a[k])*scale)
    add("fifty_vs_v4_top",top*100,"pp")
    add("fifty_vs_v4_mae",(mae-ref)*100,"percent",ref)
    csvout("posthoc",records)
    write(OUT/"posthoc.json",dict(exploratory=True,seal=seal,implementation=digest(HERE/"diagnose.py"),
          decision_before=digest(OUT/"decision.json"),mean_gate=float(gates.mean()),
          zero_gate_fraction=float((gates==0).mean()),n=len(parts),control="same norm per query and target, before projection"))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=3)
    main(cli.parse_args().workers)