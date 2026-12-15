"""Recompute all comparisons from sealed per-pair scores, with synchronized resampling."""
import csv
import shutil
import numpy as np
from .protocol import (RESULT, SPEC, HERE, LINES, LOCK, SEED, CACHE, write, read, check, digest)
from .predict import jobs, root
from .score import verify
from .metrics import load_npz


def load(stage):
    folder = root(False)/stage
    index = read(folder/"scores.json")
    check(verify(False)==index["signature"]["predictions"],"predictions changed")
    for name,h in index["signature"]["code"].items():
        check(h==digest(HERE/name),name)
    rows = []
    for role,fold in jobs(False):
        k = f"r{role}f{fold}"
        file = folder/(k+".npz")
        check(digest(file)==index["files"][k],k)
        rows.append(load_npz(file))
    keys = set.union(*(set(row) for row in rows))
    out = {}
    for name in sorted(keys):
        a = np.stack([row[name] if name in row else np.ones_like(row["n20_null"],dtype=bool)
                      for row in rows])
        if name in ("stable","angles"):
            out[name] = a
        else:
            check(a.shape[2]==62 and a.shape[1] in (1,10), "score shape")
            out[name] = a.reshape(6,5,a.shape[1],62).transpose(0,2,1,3).reshape(6,a.shape[1],310)
    return out


def table(name,rows):
    with (RESULT/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Bootstrap:
    def __init__(self):
        rng = np.random.Generator(np.random.PCG64(SEED))
        self.pairs = rng.multinomial(62,np.full(62,1/62),size=(5000,5)).reshape(5000,310)/310.
        self.seeds = rng.multinomial(10,np.full(10,.1),size=5000)/10.

    def sample(self,x):
        x = x.mean(0)
        z = self.pairs@x.T
        return ((z*self.seeds).sum(1) if z.shape[1]==10 else z[:,0]),z.mean(1)

    def interval(self,x,base=None):
        y,fix = self.sample(x)
        point = x.mean()
        if base is not None:
            a,b = self.sample(base)
            y,fix,point = y/a,fix/b,point/base.mean()
        lo,hi = np.quantile(y,[.025,.975])
        fl,fh = np.quantile(fix,[.025,.975])
        return dict(mean=point,low=lo,high=hi,fixed_seeds_low=fl,fixed_seeds_high=fh)


def tests(a):
    tests = {"repeat":a["repeat"],"repeat5":a["repeat5"],"pseudo":a["pseudo"],
             "real_minus_pseudo":a["repeat5"]-a["pseudo"]}
    for n in (5,10,20):
        for m in ("a1","a2"):
            k = f"n{n}_{m}"
            tests[k+"_vs_zero"] = a[k]
            tests[k+"_vs_wrong"] = a[k]-a[k+"_wrong"]
            if n==20:
                tests[k+"_vs_matched"] = a[k]-a[k+"_matched"]
                tests[k+"_vs_bi"] = a[k]-a["n20_bi"]
    tests["a2_minus_a1"] = a["n20_a2"]-a["n20_a1"]
    tests["bi_vs_wrong"] = a["n20_bi"]-a["n20_bi_wrong"]
    for k in ("bi","bi001","bi01","bi10","expr","expr_swap","ab","prog","sdgain","v5",
              "shuffled","random","raw","rotated","first","a1_wrong","a2_wrong","bi_wrong"):
        tests[k+"_vs_zero"] = a["n20_"+k]
    for k in ("expr","ab","sdgain","random","rotated","raw"):
        tests["a1_vs_"+k] = a["n20_a1"]-a["n20_"+k]
    for label in ("sd","roll","small"):
        key = "n20_"+label
        tests[label+"_vs_zero"] = a[key+"_a1"]
        tests[label+"_vs_wrong"] = a[key+"_a1"]-a[key+"_wrong"]
    return tests


def main():
    a = {**load("reliability"),**load("assessment")}
    RESULT.mkdir(parents=True,exist_ok=True)
    # Preserve the unaveraged (role, draw, pair) sufficient scores for independent audit.
    np.savez_compressed(RESULT/"paired_scores.npz",**a)
    for key in ("protocol.json","sealed.json"):
        shutil.copyfile(root(False)/key,RESULT/key)
    for stage in ("assessment","reliability"):
        shutil.copyfile(root(False)/stage/"scores.json",RESULT/(stage+".json"))
    b = Bootstrap()
    tests_all = tests(a)
    reference = float(a["n20_null"].mean())
    rows,by_role,by_seed = [],[],[]
    for name,x in tests_all.items():
        ok = a.get("n20_small_a1_valid") if name.startswith("small_") else None
        ci = b.interval(x,None if ok is None else ok.astype(float))
        rows.append(dict(comparison=name,**ci,units_per_100=100*ci["mean"]/reference))
        for r,role in enumerate(SPEC["roles"]):
            by_role.append(dict(comparison=name,targets="+".join(role["targets"]),
                                mean=x[r].mean() if ok is None else x[r].sum()/ok[r].sum()))
        for seed,value in enumerate(x.mean((0,2))):
            by_seed.append(dict(comparison=name,seed=seed,mean=value if ok is None else value/ok[:,seed].mean()))
    table("comparisons",rows)
    table("target_pairs",by_role)
    table("seeds",by_seed)
    metrics = ("mae","pearson","top","signed","pair","s","d","i")
    full = []
    for key in sorted(k[:-4] for k in a if k.endswith("_mae")):
        values = {m:float(np.nanmean(a[key+"_"+m])) for m in metrics}
        full.append(dict(model=key,**values,valid_pearson_blocks=np.isfinite(a[key+"_pearson"]).sum(),
                         blocks=a[key+"_pearson"].size))
    table("full_response",full)
    trade = []
    for method in ("a1","a2","base","bi"):
        for metric in metrics:
            ref = a["n20_v4_"+metric]
            v = a["n20_"+method+"_"+metric]
            ci = b.interval(v-ref,ref if metric=="mae" else None)
            trade.append(dict(model=method,metric=metric,unit="relative" if metric=="mae" else "difference",**ci))
    table("vs_v4",trade)
    summary = []
    for name in ("n20_a1_vs_zero","n20_a1_vs_wrong","n20_a2_vs_zero","n20_a1_vs_bi"):
        x = tests_all[name]
        left = (x.mean()*310-x.mean((0,1)))/309
        line_groups = [x[[j for j,row in enumerate(SPEC["roles"]) if s not in row["targets"]]].mean()
                       for s in LINES]
        summary.append(dict(comparison=name,positive_roles=int((x.mean((1,2))>0).sum()),
                            positive_seeds=int((x.mean((0,2))>0).sum()),leave_pair_min=left.min(),
                            leave_pair_max=left.max(),omit_target_min=min(line_groups),omit_target_max=max(line_groups)))
    table("influence",summary)
    table("stability",[dict(role=i//5,fold=i%5,mean_abs_cos=u[:,0].mean(),mean_top50_overlap=u[:,1].mean(),
                             mean_without_peak=u[:,2].mean(),max_angle_deg=angle.max())
                       for i,(u,angle) in enumerate(zip(a["stable"],a["angles"]))])
    # Disjoint descriptive strata from source-only query counts, strength, proximity.
    src_cells,src_norm = [],[]
    for r,f in jobs(False):
        with np.load(root(False)/f"r{r}f{f}"/"source.npz") as z:
            src_cells.append(z["qcount"].mean(0).reshape(-1,2).mean(1))
            src_norm.append(np.linalg.norm(z["src"].mean(0),axis=1).reshape(-1,2).mean(1))
    strata = []
    for name,values in (("proximity",a["n20_nearest"]),("source_count",np.array(src_cells).reshape(6,1,310)),
                        ("source_norm",np.array(src_norm).reshape(6,1,310))):
        high = values>np.median(values,axis=2,keepdims=True)
        for label,choose in (("high",high),("lower",~high)):
            mask = np.broadcast_to(choose,a["n20_a1"].shape)
            strata.append(dict(split=name,level=label,blocks=int(mask.sum()),
                               vs_zero=tests_all["n20_a1_vs_zero"][mask].mean(),
                               vs_wrong=tests_all["n20_a1_vs_wrong"][mask].mean(),
                               null=a["n20_null"][mask].mean()))
    table("strata",strata)
    print("mean R loss, no correction",reference)
    for row in rows[:4]+rows[12:20]:
        print(row["comparison"],*(f"{row[k]:.8g}" for k in ["mean","low","high"]))
    files = ["paired_scores.npz","protocol.json","sealed.json","assessment.json","reliability.json",
             "comparisons.csv","target_pairs.csv","seeds.csv","full_response.csv","vs_v4.csv",
             "influence.csv","stability.csv","strata.csv"]
    write(RESULT/"run.json",dict(procedure="V6-A internal retrospective evaluation",
          data=data_files(),design=LOCK,seal=digest(RESULT/"sealed.json"),
          code={f.name:digest(f) for f in HERE.glob("*.py") if f.name not in ("plot.py","verify.py")},
          files={k:digest(RESULT/k) for k in files},null_mse=reference,
          draws=5000,seed=SEED,small_gem_invalid=int((~a.get("n20_small_a1_valid",np.ones(1,bool))).sum()),
          zero_shot_null=float(a["zero_null"].mean()),
          zero_shot_r={k:float(a["zero_"+k].mean()) for k in ["equal","v4","prog","expr","ab","sdgain","v5","shuffled"]},
          stability_mean=a["stable"].mean((0,1)).tolist(),angle_mean=a["angles"].mean(0).tolist()))


def data_files():
    return {s:{k:v for k,v in read(CACHE/s/"inputs.json").items() if k not in ("batches","files")} for s in LINES}


if __name__=="__main__":
    main()
