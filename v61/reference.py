"""Secondary comparisons in common units, together with consistency checks."""
import numpy as np
from .common import OUT, Bootstrap, csvout, read, check, verify_old, load_npz


def main():
    verify_old()
    a=load_npz(OUT/"measurements.npz")
    t=load_npz(OUT/"baseline.npz")
    c=load_npz(OUT/"length.npz")
    p=load_npz(OUT/"posthoc.npz")
    d=read(OUT/"decision.json")
    b=Bootstrap()
    scale=100/d["error_scale"]
    records=[]

    def add(first,second,unit,x,ref=None):
        records.append(dict(first=first,second=second,metric=unit,**b.interval(x,ref)))

    np.testing.assert_allclose(a["align"]-a["cost"],a["select"],atol=1.e-12)
    np.testing.assert_allclose(c["gain"],p["equal"],atol=1.e-12)
    np.testing.assert_allclose(a["asym50"],p["fifty"],atol=1.e-12)
    for k in ("old_a1","old_a2","off","select"):
        add(k,"R0","R_gain",(a[k]+a["null"]-a["baseline"])*scale)
    add("length","asym50","R_gain",(c["gain"]-p["fifty"])*scale)
    for m in ("mae","top","signed","pearson"):
        y=t["v4_"+m]
        x=t["expr_"+m]
        np.testing.assert_allclose(t["ab_"+m],a["off_"+m],atol=1.e-12)
        np.testing.assert_allclose(y,a["v4_"+m],atol=1.e-12)
        add("expr","v4",m+("_percent" if m=="mae" else "_pp" if m!="pearson" else ""),
            (x-y)*(1 if m=="pearson" else 100),y if m=="mae" else None)
    check(not d["eligible"],"review decision and report")
    csvout("reference",records)
    for q in records:
        print(q["first"],q["second"],q["metric"],round(q["mean"],6))


if __name__=="__main__":
    main()