import unittest
import numpy as np
from .fit import ridge,loo,weights,learn,factor,asym
from v6.model import mismatches


class Tests(unittest.TestCase):
    def test_deleted_examples(self):
        rng=np.random.default_rng(49)
        x,y=rng.normal(size=(2,20,16))
        h,w=ridge(x,20.)
        d,t=loo(y,h)
        for i in range(20):
            xx=np.delete(x,i,0)
            yy=np.delete(y,i,0)
            xc=xx-xx.mean(0)
            ref=np.linalg.solve(xc.T@xc+20*np.eye(16),xc.T@(yy-yy.mean(0)))
            np.testing.assert_allclose(d[i],(x[i]-xx.mean(0))@ref,atol=1e-12)
            np.testing.assert_allclose(t[i],y[i]-yy.mean(0),atol=1e-12)
            y2=y.copy()
            y2[i]+=1e4
            np.testing.assert_allclose(loo(y2,h)[0][i],d[i],atol=1e-10)

    def test_wrong_labels_recompute(self):
        rng=np.random.default_rng(44)
        x,y,f=rng.normal(size=(3,20,16))
        perm=np.vstack([np.arange(20),mismatches(20,3,4)])
        results=learn(x,y,f,10,perm,np.arange(16))
        for i,p in enumerate(perm):
            z=learn(x,y[p],f,10,perm[:1],np.arange(16))
            np.testing.assert_allclose(results["selected"][i],z["selected"][0],atol=1e-12)

    def test_controls(self):
        rng=np.random.default_rng(11)
        x,y,f=rng.normal(size=(3,20,16))
        p=learn(x,y,f,10,np.arange(20)[None,:],np.arange(16))
        batch={k:np.stack([v,v]) for k,v in p.items()}
        batch["mx"]=np.zeros((2,16))
        c=factor(x,batch)
        np.testing.assert_allclose(c["select"],c["shuffle"])
        np.testing.assert_allclose(np.linalg.norm(c["select"],axis=-1),np.linalg.norm(c["equal_norm"],axis=-1))
        empty=learn(x,y,y,10,np.arange(20)[None,:],np.arange(16))
        np.testing.assert_array_equal(empty["selected"],0)
        self.assertTrue((weights(y,-y)[1]==0).all())
        self.assertTrue((weights(y,2*y)[1]==1).all())
        self.assertTrue((asym(y,0*y,0,50)==0).all())


if __name__=="__main__":
    unittest.main()
