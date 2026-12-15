"""Per-pair comparisons and synchronized conditional intervals. No model selection."""
import shutil
import numpy as np
from .common import (OUT,OLD,HERE,WORK,SPEC,LINES,TARGET,G,SEED,DRAWS,jobs,load_npz,check,
                     digest,write,read,Bootstrap,csvout,coded)
from .fit import METHODS,BLOCK
from .score import verify

REQUIRED=("scalar","off","wrong","equal_norm")
METRICS=("mae","pearson","top","signed","pair","s","d","i")


def scores():
    d=WORK/"scores/all"
    log=read(d/"index.json")
    check(log["signature"]==dict(seal=verify(False),code=coded(["score.py"])),"score provenance")
    rows=[]
    for r,f in jobs(False):
        key=f"r{r}f{f}"
        path=d/(key+".npz")
        check(digest(path)==log["files"][key],"score changed")
        rows.append(load_npz(path))
    gates=np.stack([a.pop("gates") for a in rows])
    a={k:np.stack([row[k] for row in rows]).reshape(6,5,10,62).transpose(0,2,1,3).reshape(6,10,310)
       for k in rows[0]}
    with np.load(OLD/"paired_scores.npz") as old:
        np.testing.assert_allclose(a["null"],old["n20_null"],atol=1e-12)
        np.testing.assert_allclose(a["null"]-a["baseline"],old["n20_ab"],atol=1e-12)
        for k in ("a1","a2","bi","bi10","expr","sdgain","ab"):
            a["old_"+k]=old["n20_"+k]-old["n20_ab"]
        for k in ("a1","a2","v4","bi"):
            for m in METRICS:
                a[k+"_"+m]=old[f"n20_{k}_{m}"]
    check(all(x.shape==(6,10,310) and np.isfinite(x).all() for x in a.values()),"missing results")
    return a,gates


def main():
    a,gates=scores()
    ref=a["null"].mean()
    check(abs(ref-read(OLD/"run.json")["null_mse"])<1e-12,"scale")
    np.savez_compressed(OUT/"measurements.npz",**a,gates=gates)
    for p in ["plan.json","seal.json"]:
        shutil.copyfile(BLOCK/"all"/p,OUT/p)
    shutil.copyfile(WORK/"scores/all/index.json",OUT/"scores.json")
    b=Bootstrap()
    contrasts={"select_vs_"+m:a["select"]-a[m] for m in
        REQUIRED+("matched","mean_wrong","full","shuffle","asym2","asym50",
                  "old_a1","old_a2","old_bi","old_bi10","old_expr","old_sdgain")}
    for k in ("scalar","equal_norm","full","shuffle","wrong","matched","mean_wrong","asym2","asym50"):
        contrasts[k+"_vs_off"]=a[k]
    contrasts.update(select_vs_no_R=a["select"]+a["null"]-a["baseline"],
                     sd_select_vs_off=a["sd_select"],sd_select_vs_scalar=a["sd_select"]-a["sd_scalar"],
                     twice_dot=a["align"],size_cost=a["cost"])
    comparisons=[]
    byrole=[]
    byseed=[]
    robust=[]
    for name,x in contrasts.items():
        val=x*100/ref
        ci=b.interval(val)
        comparisons.append(dict(name=name,raw=x.mean(),**ci))
        for r,role in enumerate(SPEC["roles"]):
            byrole.append(dict(name=name,targets="+".join(role["targets"]),value=val[r].mean()))
        for j,p in enumerate(val.mean((0,2))):
            byseed.append(dict(name=name,seed=j,value=p))
        leave=(val.mean()*310-val.mean((0,1)))/309
        omit=[val[[j for j,t in enumerate(SPEC["roles"]) if s not in t["targets"]]].mean() for s in LINES]
        robust.append(dict(name=name,positive_roles=int((val.mean((1,2))>0).sum()),
                           positive_draws=int((val.mean((0,2))>0).sum()),drop_pair_low=leave.min(),
                           drop_pair_high=leave.max(),drop_target_low=min(omit),drop_target_high=max(omit)))
    csvout("contrasts",comparisons)
    csvout("target_pairs",byrole)
    csvout("draws",byseed)
    csvout("sensitivity",robust)
    full=[]
    for m in (*METHODS,"v4","a1","a2","bi"):
        full.append(dict(method=m,**{k:a[m+"_"+k].mean() for k in METRICS}))
    csvout("full",full)
    trade=[]
    for m in ("v4","off","scalar","a2"):
        for k in METRICS:
            prev=a[m+"_"+k]
            ci=b.interval(a["select_"+k]-prev,prev if k=="mae" else None)
            trade.append(dict(versus=m,metric=k,units="relative" if k=="mae" else "difference",**ci))
    csvout("tradeoff",trade)
    g=gates.reshape(-1,gates.shape[-1])
    csvout("gates",[dict(component=i,mean=v.mean(),median=np.median(v),zero=(v==0).mean(),
                   one=(v==1).mean()) for i,v in enumerate(g.T)])
    passed={row["name"]:bool(row["low"]>0) for row in comparisons if row["name"] in
            ["select_vs_"+k for k in REQUIRED]}
    guards={row["metric"]:row for row in trade if row["versus"]=="v4"}
    ok=bool(guards["mae"]["high"]<=.005 and guards["top"]["low"]>=-.005)
    write(OUT/"decision.json",dict(registered_checks=passed,eligible=all(passed.values()) and ok,
          error_scale=ref,guard=ok,mean_gate=float(g[:,1:].mean()),
          zero_gate_fraction=float((g[:,1:]==0.).mean()),n_subjects_per_prediction=20,
          n_distinct_queries=620,bootstrap=5000,prior="frozen AB plus target intercept"))
    for row in comparisons[:10]:
        print(row["name"],*[round(row[k],6) for k in ("mean","low","high")])
    print("conditions",passed,"guard",ok)


if __name__=="__main__":
    main()
