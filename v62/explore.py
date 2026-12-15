"""Create the compact data behind the offline report. No cell-level rows are embedded."""
import numpy as np
from .common import SPEC,OUT,METHODS,write,read_table,check


def main():
    sections=[]
    names=["全部组合"]+[" 与 ".join(x["targets"]) for x in SPEC["roles"]]
    ids=("expr","e_dir_p_len","p_dir_e_len","proj","length","fixed40","pooled","v4")
    with np.load(OUT/"measurements.npz") as a:
        base=float(a["null"].mean())
        for j,label in enumerate(names):
            def avg(k):
                z=a[k]
                return float((z if j==0 else z[j-1]).mean())
            panel={}
            for k in ids:
                panel[k]=dict(top=100*avg(k+"_top"),signed=100*avg(k+"_signed"),
                              coverage=100*avg(k+"_coverage")/avg("all_energy"),
                              mae=avg(k+"_mae"),pearson=avg(k+"_pearson"),
                              gain=(avg("expr")-avg(k))*100/base)
            sections.append(dict(label=label,values=panel))
    rows={v["method"]:v for v in read_table("full")}
    for k in ids:
        vals=sections[0]["values"][k]
        for m,m0,factor in (("top","top",100),("mae","mae",1),("coverage","coverage_pct",1)):
            check(abs(vals[m]-factor*float(rows[k][m0]))<1e-9,"figure inconsistency")
    write(OUT/"explore.json",sections)


if __name__=="__main__":
    main()