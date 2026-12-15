"""Tiny deterministic tests, no biological data or fitting files required."""
import unittest
import numpy as np
from .model import (regression_inputs,fit_target,mismatches,predict,
                    subspace,residual,bipert,projected_fit)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(818)
        self.rng = rng
        self.s = rng.normal(size=(2,7,41))
        self.v = np.linalg.qr(rng.normal(size=(41,4)))[0]
        self.y = rng.normal(size=(7,41))
        self.p = np.vstack((np.arange(7),mismatches(7,8,3)))

    def test_literal_reference(self):
        # Slow literal projected pairs, without the accelerated Gram contractions.
        for singular in [False,True]:
            s = self.s.copy()
            if singular:
                s[1] = 2*s[0]
            x = s.mean(0)
            v = self.v
            fit = fit_target(regression_inputs(s,v), self.y,self.p)
            for pi,p in enumerate(self.p):
                for key,k in (("a1",4),("a2",16)):
                    lhs,rhs = [],[]
                    for i,j in zip(*np.triu_indices(len(x),1)):
                        rows = s[:,[i,j]].reshape(4,-1)
                        scores = (x[i]-x[j])@v
                        basis = v*scores if k==4 else np.column_stack([
                            val*v[:,q] for val in scores for q in range(4)])
                        lhs.append(residual(basis.T,rows).T)
                        rhs.append(residual(self.y[p[i]]-self.y[p[j]],rows))
                    h,r = np.vstack(lhs),np.concatenate(rhs)
                    a = h.T@h
                    expected = np.linalg.solve(a+np.eye(k)*np.trace(a)/k,h.T@r)
                    np.testing.assert_allclose(expected, fit[key][pi].ravel(),atol=1e-11)

    def test_amplitude_and_offsets(self):
        # Even if mixing weights depend on the perturbation, training residual is zero.
        y = np.einsum("ij,ijg->jg",self.rng.normal(size=(2,7)),self.s)+self.y.mean(0)
        f = fit_target(regression_inputs(self.s,self.v),y,self.p)
        for key in ("a1","a2"):
            np.testing.assert_allclose(f[key][0],0,atol=1e-11)
        self.assertEqual(len(subspace(np.zeros((6,8)))),0)

    def test_swapping(self):
        a,b = self.s
        diff = lambda a,b,i,j:(a[i]-b[i])-(a[j]-b[j])
        q = self.v.T
        z = residual(diff(a,b,2,3),q)
        for w in (diff(b,a,2,3),diff(a,b,3,2)):
            np.testing.assert_allclose(residual(w,q),-z)
            self.assertAlmostEqual(z@z,residual(w,q)@residual(w,q))

    def test_unavailable_data(self):
        s,v = self.s,self.v
        query = self.rng.normal(size=(6,41))
        targets = {t:self.rng.normal(size=(20,41)) for t in "ab"}
        aux = self.rng.normal(size=(2,20))
        def run(t,start):
            fit = fit_target(regression_inputs(s,v),targets[t][start:start+7],self.p)
            return predict(query,s.mean((0,1)),v,fit).tobytes()
        original = {(t,j):run(t,j) for t in "ab" for j in (0,7)}
        targets["a"][14:] = 1e8
        aux[:] = -999
        for k,x in original.items():
            self.assertEqual(run(*k),x)
        targets["a"][2] += 11
        for k,x in original.items():
            self.assertEqual(run(*k)==x,k!=("a",0))

    def test_permutation_and_bipert(self):
        p = mismatches(20,3,100,np.arange(20))
        self.assertTrue((p!=np.arange(20)).all() and (p//5==np.arange(20)//5).all())
        x = self.s.mean(0)
        db,shift = bipert(x,x,self.v,1,self.p)
        np.testing.assert_allclose(db[0],0,atol=1e-13)
        np.testing.assert_allclose(shift[0],0,atol=1e-13)


if __name__=="__main__":
    unittest.main()
