"""Pre-specified comparisons on the fixed V6 pairs. Report all conditions, never choose a winner."""
import re
import shutil
import numpy as np
from v6.case_study import annotation,MARKERS
from .common import (OUT,OLD,PREV,LINES,SPEC,TARGET,SEED,METHODS,METRICS,REQUIRED,CONTROLS,
                     SCALE_TEST,load_npz,check,read,digest,write,table,folder,tag,jobs,
                     old_check,Bootstrap)
from .score import verify


def scores():
    folder0=folder(False)/"scores"
    log=read(folder0/"index.json")
    check(log["seal"]==verify(False),"score seal")
    data=[]
    for job in jobs(False):
        f=folder0/(tag(job)+".npz")
        check(log["files"][tag(job)]==digest(f),str(job))
        data.append(load_npz(f))
    markers=np.stack([item.pop("markers") for item in data])
    markers=markers.reshape(6,5,len(METHODS)+1,124,5).transpose(0,2,1,3,4).reshape(6,len(METHODS)+1,620,5)
    a={k:np.stack([d[k] for d in data]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
       for k in data[0]}
    with np.load(OLD/"paired_scores.npz") as old,np.load(PREV/"baseline.npz") as baseline, \
         np.load(PREV/"length.npz") as prev:
        np.testing.assert_allclose(a["null"],old["n20_null"],atol=1.e-12)
        for k,prevkey in (("expr","expr"),("proj","ab"),("v4","v4")):
            for m in ("mae","top","signed","pearson"):
                np.testing.assert_allclose(a[k+"_"+m],baseline[prevkey+"_"+m],atol=1.e-12)
        for k,prevkey in (("expr","expr"),("proj","ab"),("a1","a1"),("a2","a2")):
            v=a["null"]-old["n20_"+prevkey]
            if k in a:
                np.testing.assert_allclose(a[k],v,atol=1.e-12)
            else:
                a[k]=v
        a["prevlength"]=a["proj"]-prev["gain"]
        for m in METRICS[:-1]:
            a["prevlength_"+m]=prev[m]
            for k in ("a1","a2"):
                a[k+"_"+m]=old["n20_"+k+"_"+m]
    check(all(z.shape==(6,10,310) and np.isfinite(z).all() for z in a.values()),"scores")
    return a,markers


def biology(markers):
    cols,names=annotation()
    pos=np.array([bool(re.fullmatch("RP[LS][0-9]+A?",n)) for n in names[:620]])
    keep=~np.isin(TARGET[:620],cols)
    pairs=[]
    for r,role in enumerate(SPEC["roles"]):
        for i,k in enumerate(("observed",)+METHODS):
            x=markers[r,i]
            m=x[pos&keep].mean(0)-x[~pos&keep].mean(0)
            loo=(m.sum()-m)/4
            pairs.append(dict(targets="+".join(role["targets"]),method=k,n=int((pos&keep).sum()),
                              other=int((~pos&keep).sum()),contrast=m.mean(),lo=loo.min(),hi=loo.max(),
                              **dict(zip(MARKERS,m))))
    table("markers",pairs)


def summarize(a):
    ref=float(a["null"].mean())
    check(abs(ref-read(OLD/"run.json")["null_mse"])<1.e-12,"denominator")
    factor=100/ref
    b=Bootstrap()
    comp=[]
    roles=[]
    draws=[]
    sensitivity=[]
    def add(name,v,unit="R",base=None):
        ci=b.interval(v,base)
        comp.append(dict(name=name,unit=unit,**ci))
        den=np.ones_like(v) if base is None else base
        rolemean=v.mean((1,2))/den.mean((1,2))
        seedmean=v.mean((0,2))/den.mean((0,2))
        for i,item in enumerate(SPEC["roles"]):
            roles.append(dict(name=name,targets="+".join(item["targets"]),value=rolemean[i]))
        for i,t in enumerate(seedmean):
            draws.append(dict(name=name,seed=i,value=t))
        bypair=(310*v.mean()-v.mean((0,1)))/(310*den.mean()-den.mean((0,1)))
        omitted=[]
        for t in LINES:
            idx=[i for i,item in enumerate(SPEC["roles"]) if t not in item["targets"]]
            omitted.append(v[idx].mean()/den[idx].mean())
        sensitivity.append(dict(name=name,positive_roles=int((rolemean>0).sum()),
                                positive_draws=int((seedmean>0).sum()),omit_pair_min=bypair.min(),
                                omit_pair_max=bypair.max(),omit_target_min=min(omitted),
                                omit_target_max=max(omitted)))
        return ci

    methods=METHODS+("a1","a2","prevlength")
    checks={}
    for k in REQUIRED+SCALE_TEST+("proj","direct","raw","v4","a1","a2","prevlength"):
        v=add("length_vs_"+k,(a[k]-a["length"])*factor)
        checks[k]=bool(v["low"]>0)
    for k in methods+CONTROLS:
        if k not in ("expr","length"):
            add(k+"_vs_expr",(a["expr"]-a[k])*factor)
    add("extended_length_vs_expr",(a["ext_expr"]-a["ext_length"])*factor)
    for k in ("alignment","cost"):
        add(k,a[k]*factor)
    for k in ("scale","pool_scale","gate"):
        add(k,a[k],"coefficient")
    for k in METHODS:
        add("coverage_"+k,a[k+"_coverage"]*100,"percent",a["all_energy"])
    comparisons=[("length",k) for k in ("v4","expr","proj","direct","pooled","fixed40","prevlength")]
    comparisons+=[("proj","expr"),("e_dir_p_len","expr"),("proj","p_dir_e_len"),
                  ("p_dir_e_len","expr"),("proj","e_dir_p_len")]
    guards={}
    for x,y in comparisons:
        for m in METRICS:
            if m=="coverage" and y=="prevlength":
                continue
            key=x+"_vs_"+y+"_"+m
            val=a[x+"_"+m]-a[y+"_"+m]
            if m=="mae":
                ci=add(key,val*100,"percent",a[y+"_mae"])
            elif m=="coverage":
                ci=add(key,val*100,"pp",a["all_energy"])
            elif m in ("top","signed"):
                ci=add(key,val*100,"pp")
            else:
                ci=add(key,val,"delta")
            if (x,y)==("length","v4"):
                if m=="mae":
                    guards[m]=bool(ci["high"]<=.5)
                if m in ("top","signed"):
                    guards[m]=bool(ci["low"]>=-.5)
    check(len({v["name"] for v in comp})==len(comp),"duplicate contrast")
    paired=all(checks[k] for k in REQUIRED)
    sizing=all(checks[k] for k in SCALE_TEST)
    return comp,roles,draws,sensitivity,dict(
        exploratory=True,primary="length",error_scale=ref,paired={k:checks[k] for k in REQUIRED},
        sizing={k:checks[k] for k in SCALE_TEST},guards=guards,eligible=paired and sizing and all(guards.values()),
        default="V4",bootstrap=5000,seed=SEED,draws=10,roles=6,queries=620,rotations=3)


def main():
    old_check()
    a,markers=scores()
    comp,roles,draws,sensitivity,d=summarize(a)
    np.savez_compressed(OUT/"measurements.npz",**a,markers=markers)
    for name,rows in (("contrasts",comp),("roles",roles),("draws",draws),("sensitivity",sensitivity)):
        table(name,rows)
    bio=[]
    for k in METHODS+("prevlength","a1","a2"):
        cov=100*a[k+"_coverage"].mean()/a["all_energy"].mean() if k in METHODS else ""
        bio.append(dict(method=k,R_mse=a[k].mean(),gain_vs_R0=100*(1-a[k].mean()/d["error_scale"]),
                        **{m:a[k+"_"+m].mean() for m in METRICS[:-1]},coverage_pct=cov))
    table("full",bio)
    biology(markers)
    write(OUT/"decision.json",d)
    for k in ("protocol.json","seal.json"):
        shutil.copyfile(folder(False)/k,OUT/k)
    shutil.copyfile(folder(False)/"scores/index.json",OUT/"scores.json")
    for v in comp[:12]:
        print(v["name"],*(round(v[k],6) for k in ("mean","low","high")))
    print(d)


if __name__=="__main__":
    main()