"""Three disjoint case measurements. Held out from every prediction function."""
import time
import h5py
import numpy as np
from response import log_normalize
from stage1_audit import Screen
from v6.prepare import order
from v6.protocol import data_lock
from .common import (ROOT,WORK,G,GENES,MAN,IDS,LINES,SEED,check,digest,write,read,
                     array,verify_old,package)


def make(s):
    src = ROOT/"data/raw"/MAN["inputs"][s]["file"]
    check(digest(src,"md5")==MAN["inputs"][s]["catalog_md5"],"input MD5")
    with h5py.File(src) as h:
        z=Screen(h)
        sym={next(iter(ids)):k for k,ids in z.targets_by_condition.items() if len(ids)==1}
        keep={sym[g]:i for i,g in enumerate(IDS[:620])}
        idx={g:i for i,g in enumerate(z.genes)}
        cols=[idx[g] for g in GENES]
        batch={k:i for i,k in enumerate(sorted(z.controls_by_batch))}
        groups=np.array([keep.get(g,-1) for g in z.conditions])
        groups[~z.matched]=-1
        part=np.full(len(groups),-1)
        for i in range(620):
            rr=order(np.flatnonzero(groups==i),f"thirds:{SEED}:{s}")
            part[rr]=np.arange(len(rr))%3
        rows=np.flatnonzero(groups>=0)
        ids=620*part[rows]+groups[rows]
        ct=np.zeros((1860,len(batch)),int)
        np.add.at(ct,(ids,[batch[b] for b in z.batches[rows]]),1)
        total=np.zeros((1860,G))
        step=z.matrix.chunks[0] if z.matrix.chunks else 512
        for start in range(0,len(groups),step):
            a,b=np.searchsorted(rows,[start,start+step])
            if b<=a:
                continue
            data,ok=log_normalize(z.matrix[start:start+step][rows[a:b]-start][:,cols])
            check(ok.all(),"empty cell")
            unique,at=np.unique(ids[a:b],return_counts=True)
            total[unique]+=np.add.reduceat(data[np.argsort(ids[a:b])],np.r_[0,at.cumsum()[:-1]],axis=0)
    ct=ct.reshape(3,620,-1)
    total=total.reshape(3,620,G)
    n=ct.sum(2)
    check(np.array_equal(ct.sum(0),array(s,"counts")[:620]),"batch counts")
    delta=float(np.max(abs(total.sum(0)/n.sum(0)[:,None]-array(s,"case")[:620])))
    check(delta<1e-5 and np.ptp(n,axis=0).max()<=1,"aggregate")
    # Control fifth 0 (index 4) is exclusively for support templates. Pool 3 and 4.
    u=array(s,"control")
    num=array(s,"control_n")
    last=(u[7:9]*num[7:9,:,None]).sum(0)/num[7:9].sum(0)[:,None]
    refs=np.stack([u[5],u[6],last])
    y=(total-ct@refs)/np.maximum(1,n[:,:,None])
    valid=n.min(0)>0
    y[:,~valid]=0
    h=package(WORK/(s+".npz"),y=y,n=n,valid=valid)
    return dict(hash=h,max_error=delta,excluded=np.flatnonzero(~valid).tolist(),cells=int(n.sum()))


def main():
    WORK.mkdir(exist_ok=True,parents=True)
    verify_old()
    cache=data_lock(True)
    start=time.time()
    for s in LINES:
        path=WORK/(s+".json")
        if path.exists():
            m=read(path)
            check(m["code"]==digest(__file__) and m["cache"]==cache[s] and
                  digest(WORK/(s+".npz"))==m["hash"],"stale split")
        else:
            m=make(s)
            write(path,dict(m,code=digest(__file__),cache=cache[s]))
        print(s,m["cells"],m["excluded"],m["max_error"],round(time.time()-start,1),flush=True)


if __name__=="__main__":
    main()
