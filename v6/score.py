"""Score a fully committed run. A second pass cannot update fitted parameters."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .protocol import (SPEC, DRAWS, TARGET, HERE, G, SEED, read, write, digest, check,
                       fold_ids, array, SPLITS)
from .predict import jobs, root, settings, package
from .metrics import (load_npz, pair_mask, Frame, directions, interaction, FullMetrics,
                      observed, assessment, sensitivity, diff, reconstruct)


def verify(smoke):
    d = root(smoke)
    config = read(d/"protocol.json")
    lock = read(d/"sealed.json")
    check(lock["protocol"]==digest(d/"protocol.json") and config==settings(smoke),"protocol mismatch")
    for role,fold in jobs(smoke):
        k = f"r{role}f{fold}"
        check(lock["predictions"][k]==digest(d/k/"index.json"),"index "+k)
    return digest(d/"sealed.json")


def get_halves(line,q):
    # Keep the cell subsets fixed across thirds and in the five-way diagnostic.
    ct = array(line,"counts")[q].astype(float)
    n = ct.sum(1)[:,None,None]
    c1 = array(line,"half_n")[q].astype(float)
    c2 = ct[:,None,:]-c1
    n1,n2 = c1.sum(2,keepdims=True),c2.sum(2,keepdims=True)
    a = array(line,"half")[q].astype(float)
    b = (array(line,"case")[q,None]*n-a*n1)/n2
    return a,b,c1/n1,c2/n2,array(line,"control")


def repeat_measure(halves,r):
    a,b,n1,n2,u = halves
    if r==3:
        # Fifth 0 for support. Pseudo cases 1,3 and controls 2,4.
        first,second = 6,8
    else:
        first,second = 1+(r+1)%3,1+(r+2)%3
    def scale(ct,m):
        return (ct.reshape(-1,ct.shape[-1])@m).reshape(a.shape)
    out = [a-scale(n1,u[first]),b-scale(n2,u[second])]
    if r==3:
        out.extend([scale(n1,u[5]-u[6]),scale(n2,u[7]-u[8])])
    return out


def cross_energy(u,v,ref,mask):
    # (U P)(V P)' on the diagonal, averaged over the 20 repeat splits.
    base = np.einsum("pkg,pkg,pg->p",u,v,mask)/SPLITS
    def evaluate(means):
        extra = np.broadcast_to(means,(len(mask),*means.shape))*mask[:,None,:]
        rows = np.concatenate([ref,extra],axis=1)
        f = Frame(rows,mask)
        a = u@rows.transpose(0,2,1)
        b = v@rows.transpose(0,2,1)
        removed = np.einsum("pki,pki->p",a@f.inv,b)/SPLITS
        return (base-removed)/f.g
    return evaluate


def reliability(s,targets,d,smoke):
    q = s["q"]
    mask = pair_mask(TARGET[q],G)
    src = directions(s["src"],mask)
    halves = [get_halves(line,q) for line in targets]
    rows = []
    seeds = range(1 if smoke else 10)
    for r in ([0,3] if smoke else [0,1,2,3]):
        left,right = (repeat_measure(h,r) for h in halves)
        # Axes of each split array are queries, repeats, genes.
        val = [(a[::2]-b[::2])-(a[1::2]-b[1::2]) for a,b in zip(left,right)]
        del left,right
        calc = cross_energy(*val[:2],src,mask)
        if r==3:
            fake = cross_energy(*val[2:],src,mask)
            extra = []
        per = []
        for seed in seeds:
            if r==3:
                ids = DRAWS[seed]
                templates = np.stack([array(t,"support3")[ids-620] for t in targets])
                idx = TARGET[ids]
                templates[:,:,idx[idx>=0]] = 0
                mu = templates.mean(1)
                extra.append(fake(mu))
            else:
                with np.load(d/f"p{r}_{seed}_20.npz") as p:
                    mu = p["mean"]
            per.append(calc(mu))
        if r==3:
            return dict(repeat=np.mean(rows,axis=0),repeat5=np.array(per),pseudo=np.array(extra))
        rows.append(per)


def zero_metrics(s,z,y,full):
    src = s["src"]
    mask = full.pm
    frame = Frame(directions(src,mask),mask)
    actual = interaction(y)
    null = frame.loss(actual)
    out = dict(null=null)
    for k in ("expr","prog","ab","sdgain","v5","shuffled","equal","v4"):
        if k=="equal":
            pred = np.broadcast_to(.3*src.mean(0),y.shape)
        else:
            pred = z[k]*.3 if k=="v4" else z[k]
        out[k] = null - frame.loss(interaction(pred)-actual)
        for metric,value in full.score(pred).items():
            out[k+"_"+metric] = value
    return out


def score_job(args):
    role,fold,smoke,stage,stamp = args
    folder = root(smoke)
    key = f"r{role}f{fold}"
    d = folder/key
    outdir = folder/stage
    meta = outdir/(key+".json")
    path = outdir/(key+".npz")
    if meta.exists():
        m = read(meta)
        check(m["signature"]==stamp and m["hash"]==digest(path),"stale assessment "+key)
        return key,m["hash"]
    for file,h in read(d/"index.json").items():
        check(digest(d/(file+".npz"))==h,"prediction changed: "+file)
    s = load_npz(d/"source.npz")
    train,q = fold_ids(fold)
    q = q[:4] if smoke else q
    check(np.array_equal(s["q"],q) and np.array_equal(s["train"],train),"fold mismatch")
    targets = SPEC["roles"][role]["targets"]
    if stage=="reliability":
        scores = reliability(s,targets,d,smoke)
    else:
        scores = {}
        for r in range(1 if smoke else 3):
            z = load_npz(d/f"zero{r}.npz")
            truth = np.stack([observed(t,r,q) for t in targets])
            alt = np.stack([observed(t,r,q,True) for t in targets])
            full = FullMetrics(truth,TARGET[q])
            for name,val in zero_metrics(s,z,truth,full).items():
                scores.setdefault("zero_"+name,[]).append(val)
            for seed in range(1 if smoke else 10):
                for budget in ([20] if smoke else [5,10,20]):
                    p = load_npz(d/f"p{r}_{seed}_{budget}.npz")
                    check(np.array_equal(p["ids"],DRAWS[seed,:budget]), "wrong support")
                    stats = assessment(s,p,z,truth,full if budget==20 else None,seed==0)
                    if budget==20:
                        stats.update(sensitivity(s,p,z,truth,"roll"))
                        stats.update(sensitivity(s,p,z,truth,"sd"))
                        stats.update(sensitivity(s,p,z,alt,"small"))
                    for name,val in stats.items():
                        scores.setdefault(f"n{budget}_"+name,[]).append(val)
        for name,vals in scores.items():
            scores[name] = np.array(vals).reshape(1 if smoke else 3,-1,len(q)//2).mean(0)
        scores["stable"] = s["stable"]
        scores["angles"] = s["angle"]
    # Missing values are permitted only for the removed-small-GEM sensitivity.
    missing = {k:np.isnan(v) for k,v in scores.items() if k.startswith("n20_small_")}
    for k,m in missing.items():
        if m.any():
            scores[k+"_valid"] = ~m
            scores[k] = np.where(m,0.,scores[k])
    h = package(path,**scores)
    write(meta,dict(hash=h,signature=stamp))
    return key,h

def main(smoke,workers,requested):
    lock = verify(smoke)
    stamp = dict(predictions=lock,code={name:digest(HERE/name) for name in ["score.py","metrics.py"]})
    started = time.time()
    for stage in (["reliability","assessment"] if requested=="both" else [requested]):
        d = root(smoke)/stage
        d.mkdir(exist_ok=True)
        tasks = [(r,f,smoke,stage,stamp) for r,f in jobs(smoke)]
        results = {}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for key,h in pool.map(score_job,tasks):
                results[key]=h
                print(stage,key,round(time.time()-started,1),"s",h[:10],flush=True)
        write(d/"scores.json",dict(signature=stamp,files=results))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--stage",choices=["reliability","assessment","both"],default="both")
    args = p.parse_args()
    main(args.smoke,args.workers,args.stage)
