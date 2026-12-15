"""Algebra, sample splitting and null checks."""
import unittest
import numpy as np
from v6.metrics import Frame
from .structure import selected,projected_scores,cross_terms


class Tests(unittest.TestCase):
    def test_no_double_dip(self):
        gen=np.random.default_rng(45)
        a=gen.normal(size=(3,2000,100))
        self.assertLess(abs(selected(a,[5])[0].mean()),.2)
        a[:,:,:5]+=8
        np.testing.assert_allclose(selected(a,[5])[0].mean(),5*64,rtol=.02)
        np.testing.assert_allclose(selected(a,[100])[0],cross_terms(a).sum(2).mean(0),atol=1e-11)

    def test_projected_axes(self):
        gen=np.random.default_rng(99)
        v=np.linalg.qr(gen.normal(size=(47,12)))[0]
        mask=np.ones((5,47),bool)
        mask[:,2:4]=False
        fr=Frame(gen.normal(size=(5,6,47))*mask[:,None],mask)
        raw=gen.normal(size=(3,5,47))
        z=np.stack([fr.remove(t) for t in raw])
        got=projected_scores(fr,v,z)
        for i,u in enumerate(fr.u):
            q=np.linalg.qr(u.T)[0]
            m=v*mask[i,:,None]-q@(q.T@v)
            for k in (4,12):
                literal=z[:,i]@np.linalg.qr(m[:,:k])[0]
                np.testing.assert_allclose(literal@literal.T,got[:,i,:k]@got[:,i,:k].T,atol=1e-12)


if __name__=="__main__":
    unittest.main()
