"""Projection, half-cell coverage and guard tests. No training data needed."""
import unittest
import numpy as np
from v6.metrics import FullMetrics,Frame,pair_mask,directions,lowrank_gain,interaction
from v6.summary import Bootstrap
from .score import captured,per_pair
from .model import coefficients
from .common import METHODS,METRICS,CONTROLS
from .summary import summarize


class TestScoring(unittest.TestCase):
    def test_split_retrieval(self):
        rng=np.random.default_rng(4)
        y=rng.normal(size=(2,4,104))
        ix=np.array([2,7,33,11])
        metric=FullMetrics(y,ix)
        p=rng.normal(size=y.shape)
        p[:,np.arange(4),ix]=1.e5
        a,b=rng.normal(size=(2,2,4,20,104))
        prod=(a*b).mean(2)
        got=captured(p,metric,prod)
        ref=np.zeros((2,4))
        for t in range(2):
            for j in range(4):
                kept=np.delete(np.arange(104),ix[j])
                chosen=kept[np.argsort(-np.abs(p[t,j,kept]))[:50]]
                ref[t,j]=sum(a[t,j,:,k]@b[t,j,:,k] for k in chosen)/20/103
        np.testing.assert_allclose(got,per_pair(ref),atol=1e-12)

    def test_projection_of_resized_update(self):
        rng=np.random.default_rng(6)
        src,truth=rng.normal(size=(2,2,8,113))
        mask=pair_mask(np.arange(8),113)
        f=Frame(directions(src,mask,truth.mean(1)),mask)
        v=np.linalg.qr(rng.normal(size=(113,16)))[0]
        x=src.mean(0)@v
        p=dict(beta=rng.normal(size=(2,10,16,16)),g=rng.uniform(size=(2,10,16)),
               center=rng.normal(size=(2,16)),pooled=np.array([.5,.6]))
        w,_,_=coefficients(x,p)
        truth_i=interaction(truth)
        comp=f.components(v,f.remove(truth_i))
        z=w[0]-w[1]
        change=(z[:,::2]-z[:,1::2]).transpose(1,0,2)
        measured=lowrank_gain(f,comp,change)
        for k in range(10):
            adjusted=truth-w[:,k]@v.T
            np.testing.assert_allclose(measured[:,k],f.loss(truth_i)-f.loss(interaction(adjusted)),atol=1.e-11)

    def test_bootstrap_matched_denominators(self):
        x=np.random.default_rng(82).uniform(.01,.4,size=(6,10,310))
        out=Bootstrap().interval(.125*x,x)
        for v in out.values():
            self.assertAlmostEqual(v,.125,places=12)

    def test_adaptive_claim_is_separate(self):
        # Use the specified null scale but no empirical scores.
        from .common import OLD,read
        ref=read(OLD/"run.json")["null_mse"]
        a={k:np.full((6,10,310),ref) for k in METHODS+CONTROLS+(
            "null","a1","a2","prevlength","alignment","cost","scale","pool_scale","gate",
            "all_energy","ext_expr","ext_length")}
        for k in METHODS+("prevlength","a1","a2"):
            for m in METRICS:
                a[k+"_"+m]=np.full_like(a["null"],.2)
        a["length"]*=.99
        a["pooled"]=a["length"].copy()
        d=summarize(a)[-1]
        self.assertTrue(all(d["paired"].values()) and all(d["guards"].values()))
        self.assertFalse(d["eligible"] or d["sizing"]["pooled"])
        a["pooled"]=a["expr"].copy()
        self.assertTrue(summarize(a)[-1]["eligible"])
        a["length_signed"]-=.006
        self.assertFalse(summarize(a)[-1]["eligible"])


if __name__=="__main__":
    unittest.main()