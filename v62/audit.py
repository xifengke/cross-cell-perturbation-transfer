"""Check the local V6.2 snapshot without recomputing or changing earlier reports."""
import argparse
from html.parser import HTMLParser
import platform
import numpy as np
import matplotlib
import h5py
from .common import (ROOT,HERE,OUT,folder,check,digest,read,write,tag,jobs,data_lock,
                     old_check,read_table)
from .score import verify
from .summary import scores,summarize
from .verify import literal


class Links(HTMLParser):
    def handle_starttag(self,tagname,attrs):
        if tagname in ("img","a"):
            path=dict(attrs).get("src" if tagname=="img" else "href","")
            if not path.startswith(("https:","#")):
                check((ROOT/path).is_file(),"missing link "+path)


def check_results():
    a,markers=scores()
    with np.load(OUT/"measurements.npz") as f:
        for key,v in dict(a,markers=markers).items():
            np.testing.assert_array_equal(v,f[key])
    comp,roles,draws,sensitivity,d=summarize(a)
    check(read(OUT/"decision.json")==d,"decision")
    for name,rows in (("contrasts",comp),("roles",roles),("draws",draws),("sensitivity",sensitivity)):
        saved=read_table(name)
        check(len(saved)==len(rows),name)
        for row,ref in zip(saved,rows):
            for k,v in ref.items():
                if isinstance(v,str):
                    check(row[k]==v,name+" "+k)
                else:
                    check(abs(float(row[k])-v)<1.e-10,name+" "+k)
    for row in read_table("full"):
        k=row["method"]
        check(abs(float(row["R_mse"])-a[k].mean())<1e-12,"R score")
        for m in ("mae","top","signed","pearson"):
            check(abs(float(row[m])-a[k+"_"+m].mean())<1.e-12,k+" "+m)
    extra=read(OUT/"followup.json")
    check(extra["original_decision"]==digest(OUT/"decision.json") and
          extra["program"]==digest(HERE/"followup.py"),"diagnostic provenance")
    with np.load(OUT/"followup.npz") as post:
        np.testing.assert_allclose(post["delta"],a["expr"]-a["fixed40"],atol=1e-11)
    verify_log=read(OUT/"verification.json")
    replay=literal()
    check(verify_log["seal"]==replay["seal"] and max(verify_log["metric_errors"].values())<1e-11,
          "replay")
    print("Recomputed",len(comp),"contrasts and all decisions. Eligible:",d["eligible"])


def main(create=False):
    path=OUT/"audit.json"
    if create:
        check(not path.exists(),"snapshot already recorded")
    old_check()
    data_lock(True)
    seal=verify(False)
    for name in ("seal.json","protocol.json"):
        check(digest(folder(False)/name)==digest(OUT/name),name)
    check(digest(folder(False)/"scores/index.json")==digest(OUT/"scores.json"),"score log")
    count=0
    for job in jobs(False):
        d=folder(False)/tag(job)
        idx=read(d/"index.json")
        check(len(idx)==31,tag(job))
        for k,h in idx.items():
            check(digest(d/(k+".npz"))==h,k)
            count+=1
    check_results()
    page=(ROOT/"REPORT_V62.html").read_text(encoding="utf8")
    Links().feed(page)
    check("__RESULTS__" not in page and 'id="compare"' in page,"embedded figures")
    files=[p for d in (OUT,HERE) for p in d.iterdir() if p.is_file() and p!=path]
    files.extend(ROOT/("REPORT_V62."+k) for k in ("md","html"))
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    if create:
        write(path,dict(seal=seal,files=count,python=platform.python_version(),numpy=np.__version__,
                        matplotlib=matplotlib.__version__,h5py=h5py.__version__,sha256=hashes))
    check(read(path)["sha256"]==hashes and read(path)["seal"]==seal,"snapshot changed")
    print("Verified",count,"prediction files and",len(hashes),"report and code artifacts")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--create",action="store_true")
    main(parser.parse_args().create)