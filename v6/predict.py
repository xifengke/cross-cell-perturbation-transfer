"""Fit from permitted rows and commit factorized predictions BEFORE scoring."""
import argparse
import time
import numpy as np
from v5_model import pool,average_ranks
from .model import (basis, slope, fit_target, projected_fit, regression_inputs, bipert,
                    mismatches, stability)
from .protocol import (IDS, HERE, ROOT, CACHE, SEED, SPEC, TARGET, G, DRAWS, LOCK,
                       REPS, array, digest, write, read, check, fold_ids, data_lock)


def direct(s, idx):
    a = s.copy()
    cols = TARGET[idx]
    has = cols>=0
    a[:,np.flatnonzero(has),cols[has]]=0
    return a


def weighted(sim, counts):
    w = np.exp(8*(sim-sim.max()))[:,None]*np.clip(np.sqrt(counts/np.median(counts,axis=0)),.5,2)
    return w/w.sum(0)


def unit(x):
    return x/np.maximum(1e-14,np.linalg.norm(x,axis=-1,keepdims=True))


def state(line,r):
    counts = array(line,"control_n")[r]
    mean = counts @ array(line,"control")[r]/counts.sum()
    return np.stack((mean,array(line,"sd")[r],array(line,"detect")[r]))


def source_variance(line,ids):
    root = ROOT/"data/v5_evidence"
    info = read(root/"manifest.json")["lines"][line]
    file = root/info["file"]
    check(digest(file)==info["sha256"], "V5 source variance")
    with np.load(file) as d:
        index = {label:i for i,label in enumerate(d["conditions"])}
        return d["variance"][[index[IDS[i]] for i in ids]]


def support_fit(ss,yy,v,w,random,rot,ref_variance,perms,ratio):
    """All inputs here are independent of the query responses in both targets."""
    x = ss.mean(0)
    n = len(x)
    out = {"mx":x.mean(0)}
    geom = regression_inputs(ss,v)
    random_geom = regression_inputs(ss,random)
    rotated_geom = regression_inputs(ss,v@rot)
    def add(name,t,value):
        out.setdefault(name,[]).append(value)
    for t,y in enumerate(yy):
        ft = fit_target(geom,y,perms)
        for key,value in ft.items():
            add(key,t,value)
        add("random",t,projected_fit(random_geom,y,perms[:1])[0])
        add("rotated",t,projected_fit(rotated_geom,y,perms[:1])[0])
        u = (x-x.mean(0))@v
        err = (y-y.mean(0)-ft["alpha"]*(x-x.mean(0)))@v
        energy = (u*u).sum(0)
        add("raw",t,(err*u).sum(0)/np.maximum(energy+energy.mean(),1e-20))
        h = regression_inputs(ss,v[:,:1])
        add("first",t,projected_fit(h,y,perms[:1])[0,0])
        mix = np.einsum("ij,ijg->jg",ratio[t],ss)
        a = slope(mix,y)
        add("v4alpha",t,a)
        add("v4offset",t,y.mean(0)-a*mix.mean(0))
        # Also refit the ordinary slope with all support labels mismatched.
        centered = x-x.mean(0)
        cross = centered@y.T
        e = (centered*centered).sum()
        add("swap_alpha",t,(cross[np.arange(n),perms].sum(1)+.1*e)/(1.1*e) if e else np.ones(len(perms)))
        for alpha,key in [(1.,"bi"),(.01,"bi001"),(.1,"bi01"),(10.,"bi10")]:
            p = perms[:1+REPS] if alpha==1 and n==20 else perms[:1]
            db,offset = bipert(x,y,w,alpha*n*ref_variance,p)
            add(key,t,db)
            add(key+"_offset",t,offset)
    return {k:np.asarray(a) for k,a in out.items()}


def blank_context(src,query,ctx,counts,variance,lowrank):
    """A, B, A+B and masked V5-front analogue. Each row reads just one target."""
    mean,sd,det = ctx
    corr = np.array([np.corrcoef(x[0],mean)[0,1] for x in src])
    weights = weighted(corr,counts)
    mixed = np.einsum("ij,ijg->jg",weights,query)
    gain = np.sqrt(np.clip((mean+.05)/(weights.T@src[:,0]+.05),.25,4))
    b = .1*mixed+.55*(mixed@lowrank)@lowrank.T
    sd_gain = np.clip((sd+.01)/(weights.T@src[:,1]+.01),.5,2.)
    variable = np.argsort(-(src[:,1]**2).mean(0),kind="stable")[:1024]
    ranks = np.array([average_ranks(row[variable]) for row in [*src[:,0], mean]])
    similarity = np.corrcoef(ranks)[:2,2]
    wc = np.exp(8*(similarity-similarity.max()))
    context = np.clip(2*wc/wc.sum(),.25,4)[:,None,None]
    front = pool(query,variance,context)[0]*.30
    # Single fixed shuffled-feature comparator matched on source mean and detection.
    labels = np.lexsort((src[:,2].mean(0),src[:,0].mean(0)))
    rng = np.random.default_rng(SEED)
    perm = np.arange(G)
    for block in np.array_split(labels,20):
        for level in np.array_split(block[np.argsort(src[:,2].mean(0)[block])],5):
            perm[level] = rng.permutation(level)
    fake = np.sqrt(np.clip((mean[perm]+.05)/(weights.T@src[:,0]+.05),.25,4))
    return dict(corr=corr, v4=mixed, expr=.30*mixed*gain, prog=b, ab=b*gain,
                sdgain=.30*mixed*sd_gain, v5=front, shuffled=.30*mixed*fake)


def package(path,**kw):
    for k,v in kw.items():
        check(np.isfinite(v).all(), "non-finite "+k)
    temp = path.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f,**kw)
    temp.replace(path)
    return digest(path)


def run_one(folder,role,fold,smoke):
    names = SPEC["roles"][role]
    src,tgt = names["sources"],names["targets"]
    train,q = fold_ids(fold)
    if smoke:
        q = q[:4]
    xs = [array(s,"source") for s in src]
    tr = direct(np.stack([a[train] for a in xs]),train)
    mu = tr.mean(0)
    v = basis(mu,4)
    b16 = basis(mu,16,False)
    w = basis(np.vstack([z-z.mean(0) for z in tr]),30,False)
    refvar = (mu@w).var(0).mean()
    rng = np.random.default_rng(SEED+100*role+fold)
    random = np.linalg.qr(rng.normal(size=v.shape))[0]
    rot = np.linalg.qr(rng.normal(size=(4,4)))[0]
    stable,angle = stability(mu)
    qsrc = direct(np.stack([a[q] for a in xs]),q)
    nsrc = np.array([array(s,"counts").sum(1) for s in src])
    var = np.stack([source_variance(s,np.r_[train,q]) for s in src])
    floor = np.maximum(.1*np.median(var[:,:len(train)].reshape(-1,G),axis=0),1e-6)
    noise = np.maximum(var[:,len(train):],floor)
    context = np.stack([state(s,0) for s in src])
    # Local COMPASS-X, use source training means to avoid transductive access.
    template = unit(tr.mean(1))
    beta = np.einsum("ijg,ig->ij",qsrc,template)
    common = (qsrc-beta[:,:,None]*template[:,None,:]).mean(0)
    d = folder/f"r{role}f{fold}"
    d.mkdir(parents=True,exist_ok=True)
    hashes = {}
    def save(key,**kw):
        hashes[key] = package(d/(key+".npz"),**kw)
    save("source",q=q,train=train,v=v,w=w,random=random,rot=rot,src=qsrc,
         context=context, stable=stable,angle=angle,common=common,beta=beta.mean(0),
         qcount=nsrc[:,q],ref_variance=refvar,b16=b16)
    for r in range(1 if smoke else 3):
        targets = np.stack([state(s,r+1) for s in tgt])
        zeros = [blank_context(context,qsrc,c,nsrc[:,q],noise,b16) for c in targets]
        save(f"zero{r}",context=targets,**{k:np.stack([a[k] for a in zeros]) for k in zeros[0]})
        for seed in range(1 if smoke else 10):
            for budget in ([20] if smoke else [5,10,20]):
                ids = DRAWS[seed,:budget]
                # A common mask prevents the missing coordinate identifying a permuted row.
                mask = TARGET[ids]
                mask = mask[mask>=0]
                ss = np.stack([a[ids] for a in xs])
                yy = np.stack([array(t,"support"+str(r))[ids-620] for t in tgt])
                ss[:,:,mask] = 0
                yy[:,:,mask] = 0
                weights = [weighted(z["corr"],nsrc[:,ids]) for z in zeros]
                p = np.vstack([np.arange(budget),mismatches(budget,seed,REPS)])
                if budget==20:
                    order = np.lexsort((np.array(IDS)[ids],np.linalg.norm(ss.mean(0),axis=1)))
                    p = np.vstack([p,mismatches(budget,seed,REPS,order)])
                out = support_fit(ss,yy,v,w,random,rot,refvar,p,weights)
                # Difference in the query versus nearest support-source cosine.
                nearest = (unit(qsrc.mean(0))@unit(ss.mean(0)).T).max(1)
                save(f"p{r}_{seed}_{budget}",ids=ids,perms=p,nearest=nearest,**out)
    write(d/"index.json",hashes)
    return digest(d/"index.json")

def signature():
    return {str(file.relative_to(ROOT)):digest(file) for file in
            [HERE/"predict.py",HERE/"protocol.py",HERE/"model.py",ROOT/"v5_model.py",
             ROOT/"data/v5_evidence/manifest.json",ROOT/"splits/v3.json"]}


def settings(smoke):
    return dict(fold_sha=LOCK,code=signature(),cache=data_lock(),smoke=smoke,
                budget=[20] if smoke else [5,10,20],permutations=REPS,
                primary="a1",secondary="a2",reference="bi",ridge="trace/dimension",
                rotations=1 if smoke else 3, seeds=1 if smoke else 10,
                design="two-source masked; independently fit two targets; no query labels",
                masks="support union, source own target, exclude both targets before pair projection",
                bootstrap={"draws":5000,"seed":SEED,"cluster":"fold-pairs + shared support draws"},
                primary_differences=["wrong-a1","base-a1"],guard=["bi-a1","full MAE, Top50 vs v4"])


def root(smoke):
    return CACHE/("pilot" if smoke else "complete")


def jobs(smoke):
    return [(0,0)] if smoke else [(r,f) for r in range(6) for f in range(5)]


def main(smoke):
    folder = root(smoke)
    data_lock(True)
    protocol = settings(smoke)
    config = folder/"protocol.json"
    if config.exists():
        check(protocol==read(config),"Existing run differs. Use a separate run directory.")
    else:
        write(config,protocol)
    start = time.time()
    index = {}
    for role,fold in jobs(smoke):
        key = f"r{role}f{fold}"
        path = folder/key/"index.json"
        if path.exists():
            check(all(digest(path.parent/(k+".npz"))==v for k,v in read(path).items()),"changed prediction")
            stamp = digest(path)
        else:
            stamp = run_one(folder,role,fold,smoke)
        index[key] = stamp
        print(key, round(time.time()-start,1), "s",stamp[:12],flush=True)
    lock = dict(protocol=digest(config),predictions=index)
    write(folder/"sealed.json",lock)
    print("sealed",digest(folder/"sealed.json"),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
