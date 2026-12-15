"""Regression tests for target masking, compact permutation scores and control splits."""
import unittest
import numpy as np
from .metrics import Frame,directions,pair_mask,lowrank_gain,top
from .model import residual
from .score import cross_energy,SPLITS


class ScoringTests(unittest.TestCase):
    def test_literal_predictions(self):
        rng = np.random.default_rng(47)
        for rank_deficient in (False,True):
            src = rng.normal(size=(2,8,65))
            if rank_deficient:
                src[0] = src[1]
            mask = pair_mask(np.array([0,1,2,-1,-1,-1,5,5]),65)
            refs = directions(src,mask,rng.normal(size=(2,65)))
            fr = Frame(refs,mask)
            v = np.linalg.qr(rng.normal(size=(65,4)))[0]
            y = rng.normal(size=(4,65))
            z = rng.normal(size=(4,100,4))
            gain = lowrank_gain(fr,fr.components(v,fr.remove(y)),z)
            for i,m in enumerate(mask):
                truth = residual(y[i,m],refs[i][:,m])
                pred = residual((z[i]@v.T)[:,m],refs[i][:,m])
                literal = (truth**2).mean()-((pred-truth)**2).mean(1)
                np.testing.assert_allclose(gain[i],literal,atol=2e-12)
            self.assertFalse(np.allclose(gain.mean(1),
                lowrank_gain(fr,fr.components(v,fr.remove(y)),z.mean(1,keepdims=True))[:,0]))

    def test_half_inner_product(self):
        rng = np.random.default_rng(999)
        u,v = rng.normal(size=(2,3,SPLITS,31))
        m = pair_mask(np.array([1,2,-1,3,6,7]),31)
        src = rng.normal(size=(2,6,31))
        mu = rng.normal(size=(2,31))
        calc = cross_energy(u,v,directions(src,m),m)
        refs = directions(src,m,mu)
        np.testing.assert_allclose(calc(mu),[
            (residual(x[:,mask],rr[:,mask])*residual(y[:,mask],rr[:,mask])).mean()
            for x,y,rr,mask in zip(u,v,refs,m)],atol=1e-12)

    def test_stable_ties(self):
        z = np.ones((2,3,200))
        z[:,:,120:122] = 3
        self.assertTrue(np.array_equal(top(z),np.argsort(-z,axis=-1,kind="stable")[:,:,:50]))


if __name__=="__main__":
    unittest.main()
