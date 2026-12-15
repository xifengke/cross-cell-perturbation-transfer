"""Read-only verification of a V6.1 snapshot. --create records a new local manifest once."""
import argparse
import csv
from html.parser import HTMLParser
import platform
import numpy as np
import h5py
import matplotlib
from v6.verify import verify_files
from .common import (ROOT,HERE,OUT,WORK,LINES,SPEC,read,write,digest,check,verify_old,jobs,Bootstrap)
from .fit import BLOCK
from .summary import scores,REQUIRED
from .score import verify


class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        if tag in ("a","img"):
            ref=dict(attrs).get("href" if tag=="a" else "src","")
            if not ref.startswith(("https://","#")):
                check((ROOT/ref).is_file(),"broken local link "+ref)


def table(name,key):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return {r[key]:r for r in csv.DictReader(f)}


def numerical():
    a,gates=scores()
    with np.load(OUT/"measurements.npz") as raw:
        for k,v in dict(a,gates=gates).items():
            np.testing.assert_array_equal(raw[k],v)
    denom=a["null"].mean()
    d=read(OUT/"decision.json")
    np.testing.assert_allclose(denom,d["error_scale"],rtol=1.e-12)
    boot=Bootstrap()
    cmp=table("contrasts","name")
    flags={}
    def compare(row,calc):
        for k in ("mean","low","high"):
            np.testing.assert_allclose(float(row[k]),calc[k],rtol=1.e-11,atol=1.e-12)
    for k in REQUIRED:
        key="select_vs_"+k
        q=boot.interval((a["select"]-a[k])*100/denom)
        compare(cmp[key],q)
        flags[key]=bool(q["low"]>0)
    high=boot.interval(a["select_mae"]-a["v4_mae"],a["v4_mae"])["high"]
    low=boot.interval(a["select_top"]-a["v4_top"])["low"]
    guard=bool(high<=.005 and low>=-.005)
    check(flags==d["registered_checks"] and d["guard"]==guard,"gate mismatch")
    check(d["eligible"]==(guard and all(flags.values())),"decision mismatch")
    with np.load(OUT/"structure_scores.npz") as s:
        check(s["valid"].shape==(6,10,310) and (s["valid"].sum((0,2))==1854).all(),"thirds")
        t=table("structure","measure")
        for k in ("genes50","genes200","genes1000","pc4","pc16","pc64","shuffle16"):
            compare(t[k],boot.interval(100*s[k],s["total"]))
    post=table("posthoc","contrast")
    length=table("length","contrast")
    with np.load(OUT/"posthoc.npz") as p,np.load(OUT/"length.npz") as c:
        np.testing.assert_allclose(p["fifty"],a["asym50"],atol=1.e-11)
        np.testing.assert_allclose(p["equal"],c["gain"],atol=1.e-11)
        compare(post["fifty_vs_equal"],boot.interval((p["fifty"]-p["equal"])*(100/denom)))
        compare(length["equal_vs_off"],boot.interval(c["gain"]*(100/denom)))
        compare(length["equal_vs_v4_top"],boot.interval(100*(c["top"]-a["v4_top"])))
    with np.load(OUT/"baseline.npz") as t:
        np.testing.assert_allclose(t["ab_top"],a["off_top"],atol=1.e-12)
        compare(next(row for row in csv_rows("baseline_pairs") if
                     (row["first"],row["second"],row["metric"])==("ab","expr","top")),
                boot.interval((t["ab_top"]-t["expr_top"])*100))
    with np.load(OUT/"breadth.npz") as t:
        y=t["counts"]
        check(y.shape==(8,223200,4),"breadth counts")
        med=np.median(y,axis=1).reshape(-1)
        np.testing.assert_array_equal(med,[float(r["median"]) for r in csv_rows("breadth")])
    print("Paired checks, consistency and decision verified. Eligibility:",d["eligible"])


def csv_rows(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def provenance():
    verify_old()
    verify_files()
    seal=verify(False)
    for name in ("seal.json","plan.json"):
        check(digest(OUT/name)==digest(BLOCK/"all"/name),name)
    check(digest(OUT/"scores.json")==digest(WORK/"scores/all/index.json"),"score index")
    total=0
    for r,f in jobs(False):
        folder=BLOCK/"all"/f"r{r}f{f}"
        index=read(folder/"index.json")
        check(len(index)==31,"incomplete predictions")
        for k,expected in index.items():
            path=folder/(k+".npz")
            check(digest(path)==expected,str(path))
            total+=1
    for line,info in zip(LINES,read(OUT/"structure_plan.json")["data"]):
        check(read(WORK/(line+".json"))==info and digest(WORK/(line+".npz"))==info["hash"],line)
        check(info["code"]==digest(HERE/"thirds.py"),"thirds version")
    check(read(OUT/"structure_plan.json")["implementation"]==digest(HERE/"structure.py"),"structure version")
    for key,program in (("posthoc","diagnose"),("length","check_length")):
        d=read(OUT/(key+".json"))
        check(d["implementation"]==digest(HERE/(program+".py")) and d["seal"]==seal,"post hoc provenance")
        check(d["decision_before"]==digest(OUT/"decision.json"),"primary decision changed")
    check(read(OUT/"length.json")["posthoc"]==digest(OUT/"posthoc.json"),"secondary order")
    Links().feed((ROOT/"REPORT_V61.html").read_text(encoding="utf8"))
    print("Verified",total,"prediction files and all scoring blocks. Seal",seal)
    return seal


def main(create):
    path=OUT/"audit.json"
    if create:
        check(not path.exists(),"audit already exists")
    seal=provenance()
    numerical()
    files=[p for base in (OUT,HERE) for p in base.iterdir() if p.is_file() and p!=path]
    files+=[ROOT/("REPORT_V61."+k) for k in ("md","html")]
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    if create:
        write(path,dict(seal=seal,python=platform.python_version(),numpy=np.__version__,
                        h5py=h5py.__version__,matplotlib=matplotlib.__version__,sha256=hashes))
    check(read(path)["sha256"]==hashes and read(path)["seal"]==seal,"changed contents")
    print("Verified",len(hashes),"snapshot files")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    main(parser.parse_args().create)