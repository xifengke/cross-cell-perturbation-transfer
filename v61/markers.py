"""Frozen five-gene contrast, descriptive only."""
import re
import numpy as np
from v6.case_study import annotation,MARKERS
from v6.metrics import observed
from .common import TARGET,DRAWS,SPEC,csvout,old_load
from .fit import factor
from .score import scorer,verify


def main():
    verify(False)
    cols,names=annotation()
    selected=np.array([bool(re.fullmatch("RP[LS][0-9]+A?",name)) for name in names])
    keep=~np.isin(TARGET[:620],cols)
    plus,other=selected[:620]&keep,~selected[:620]&keep
    near=selected[DRAWS].any(1)
    rows=[]
    for ri,role in enumerate(SPEC["roles"]):
        t=role["targets"]
        methods=["observed","off","scalar","select","equal_norm","full"]
        contrasts=np.zeros((len(methods),10,620,5))
        for f in range(5):
            load=scorer((ri,f),False)
            old=old_load((ri,f))
            h=load("basis")
            q=h["q"]
            for r in range(3):
                truth=np.stack([observed(line,r,q)[:,cols] for line in t])
                z=old(f"zero{r}")["ab"][:,:,cols]
                for seed in range(10):
                    p=load(f"p{r}_{seed}_20")
                    co=factor(h["xq"],p)
                    base=z+p["offset"][:,None,cols]
                    panel=np.stack([truth]+[base+co[k]@h["v"][cols].T for k in methods[1:]])
                    contrasts[:,seed,124*f:124*(f+1)]+=(panel[:,0]-panel[:,1])/3
        eff=contrasts[:,:,plus].mean(2)-contrasts[:,:,other].mean(2)
        for group,sel in [("all",np.ones(10,bool)),("near",near),("other",~near)]:
            for j,key in enumerate(methods):
                z=eff[j,sel].mean(0)
                loo=(z.sum()-z)/4
                rows.append(dict(targets="+".join(t),set=group,method=key,n=int(plus.sum()),
                                 controls=int(other.sum()),contrast=z.mean(),lo=loo.min(),hi=loo.max(),
                                 **dict(zip(MARKERS,z))))
    csvout("markers",rows)


if __name__=="__main__":
    main()
