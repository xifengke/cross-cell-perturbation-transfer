"""Cross-check post-hoc controls independently of the screens."""
import unittest
import numpy as np
from .fit import asym
from .diagnose import grid50,same_length
from .check_length import matched


class Tests(unittest.TestCase):
    def test_grid_and_ties(self):
        rng = np.random.default_rng(728)
        d,t = rng.normal(size=(2,9,20,16))
        a = rng.uniform(size=(9,1))
        d[1],t[1] = 0.,0.
        expected = np.stack([asym(x,y,u,50) for x,y,u in zip(d,t,a)])
        np.testing.assert_allclose(grid50(d,t,a),expected,atol=1.e-12)
        np.testing.assert_array_equal(expected[1],0.)

    def test_recalibration_for_each_assignment(self):
        rng = np.random.default_rng(729)
        x = rng.normal(size=(12,16))
        beta = rng.normal(size=(5,16,16))
        g = rng.uniform(size=(5,16))
        g[2] = 0.
        beta[1] = 0.
        a = matched(x,beta,g)
        for i in range(5):
            f = x@beta[i]
            y = x@(beta[i]*g[i])
            np.testing.assert_allclose(a[i],same_length(f,y),atol=1.e-11)
            np.testing.assert_allclose(np.linalg.norm(a[i],axis=1),np.linalg.norm(y,axis=1),atol=1.e-11)
            self.assertTrue(((a[i]*f).sum(1)>=0).all())
        g[0] = 0.
        np.testing.assert_allclose(a[1:],matched(x,beta,g)[1:],atol=1.e-11)


if __name__=="__main__":
    unittest.main()