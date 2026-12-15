"""Post hoc decomposition of already sealed errors. Do not fit or rescale anything."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .protocol import (RESULT,SPEC,G,TARGET,check,digest,read)
from .predict import root,jobs
from .score import verify
from .summary import table,Bootstrap
from .metrics import (load_npz,observed,coefficients,Frame,directions,interaction,pair_mask)


def by_job(job):
    ri,fold = job
    d = root(False)/f"r{ri}f{fold}"
    index = read(d/"index.json")
    def load(key):
        check(index[key]==digest(d/(key+".npz")),"changed "+key)
        return load_npz(d/(key+".npz"))
    s = load("source")
    q = s["q"]
    mask = pair_mask(TARGET[q],G)
    targets = SPEC["roles"][ri]["targets"]
    values = np.empty((3,10,4,2,62))
    for r in range(3):
        truth = np.stack([observed(t,r,q) for t in targets])
        actual = interaction(truth)
        for seed in range(10):
            p = load(f"p{r}_{seed}_20")
            f = Frame(directions(s["src"],mask,p["mean"]),mask)
            y = f.remove(actual)
            gram,dot = f.components(s["v"],y)
            for im,z in enumerate(coefficients(s,p)):
                power = np.einsum("pki,pki->pk",z,z@gram)/f.g[:,None]
                alignment = 2*np.einsum("pki,pi->pk",z,dot)/f.g[:,None]
                for j,v in enumerate((alignment,power)):
                    values[r,seed,im*2,j] = v[:,0]
                    values[r,seed,im*2+1,j] = v[:,1:101].mean(1)
    return values.mean(0)


def main():
    verify(False)
    with ProcessPoolExecutor(max_workers=3) as pool:
        x = np.stack(list(pool.map(by_job,jobs(False))))
    x = x.reshape(6,5,10,4,2,62).transpose(3,4,0,2,1,5).reshape(4,2,6,10,310)
    b = Bootstrap()
    out = []
    with np.load(RESULT/"paired_scores.npz") as scores:
        scale = 100/scores["n20_null"].mean()
        for name,(a,p) in zip(["a1","a1_wrong","a2","a2_wrong"],x):
            np.testing.assert_allclose(a-p,scores["n20_"+name],atol=1e-12)
            for term,value in (("alignment_2dot",a),("size_norm2",p),("net",a-p)):
                out.append(dict(model=name,term=term,**b.interval(value*scale)))
    table("decomposition",out)
    for row in out:
        print(row["model"],row["term"],*[round(row[k],5) for k in ("mean","low","high")])


if __name__=="__main__":
    main()
