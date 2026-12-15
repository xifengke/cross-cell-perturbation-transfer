import unittest
import numpy as np
from .model import resize,calibrate,coefficients,bases,fit_target
from v6.model import mismatches
from v61.fit import asym


class TestModel(unittest.TestCase):
    def test_full_literal_leave_one_out(self):
        rng=np.random.default_rng(31)
        x,y,f=rng.normal(size=(3,20,16))
        perm=np.vstack([np.arange(20),mismatches(20,4,8)])
        b,g,c=calibrate(x,y,f,18.,perm)
        for j,p in enumerate(perm):
            z=y[p]-f
            dc=[]; tc=[]
            for i in range(20):
                xx,yy=np.delete(x,i,0),np.delete(z,i,0)
                u=xx-xx.mean(0)
                k=np.linalg.solve(u.T@u+18*np.eye(16),u.T@(yy-yy.mean(0)))
                dc.append((x[i]-xx.mean(0))@k)
                tc.append(z[i]-yy.mean(0))
            d,t=np.stack(dc),np.stack(tc)
            a=np.clip((d*t).sum()/(d*d).sum(),0.,1.)
            np.testing.assert_allclose(g[j],asym(d,t,a,50),atol=1.e-12)
            if j==0:
                self.assertAlmostEqual(c,np.linalg.norm(d*g[j])/np.linalg.norm(d))
            u=x-x.mean(0)
            actual=np.linalg.solve(u.T@u+18*np.eye(16),u.T@(z-z.mean(0)))
            np.testing.assert_allclose(b[j],actual,atol=1.e-12)

    def test_norms_and_zero(self):
        rng=np.random.default_rng(72)
        p=dict(center=rng.normal(size=(2,16)),beta=rng.normal(size=(2,4,16,16)),
               g=rng.uniform(size=(2,4,16)),pooled=rng.uniform(size=2))
        q=rng.normal(size=(8,16))
        q[0]=p["center"][0]
        z,c,s=coefficients(q,p)
        for j in range(2):
            for k in range(4):
                raw=(q-p["center"][j])@p["beta"][j,k]
                np.testing.assert_allclose(np.linalg.norm(z[j,k],axis=1),
                                           np.linalg.norm(raw*p["g"][j,k],axis=1),atol=1.e-11)
        self.assertTrue(np.all((s>=0)&(s<=1)))
        self.assertTrue((z[0,:,0]==0).all())
        p["g"][1]=0.
        np.testing.assert_array_equal(coefficients(q,p)[0][0],z[0])
        np.testing.assert_array_equal(coefficients(q,p)[0][1],0.)

    def test_crossed_comparison(self):
        rng=np.random.default_rng(101)
        z=dict(expr=rng.normal(size=(2,3,19)),ab=rng.normal(size=(2,3,19)))
        p=dict(ybar=rng.normal(size=(2,19)),ey=rng.normal(size=(2,19)),py=rng.normal(size=(2,19)))
        b={k:v-p["ybar"][:,None] for k,v in bases(z,p).items()}
        for k,d,n in (("e_dir_p_len","expr","proj"),("p_dir_e_len","proj","expr")):
            np.testing.assert_allclose(np.linalg.norm(b[k],axis=-1),np.linalg.norm(b[n],axis=-1))
            np.testing.assert_allclose(resize(b[k],b[d]),b[d],atol=1.e-12)

    def test_shared_support_mask(self):
        rng=np.random.default_rng(13)
        src=rng.normal(size=(2,20,40))
        y=rng.normal(size=(20,40))
        b=rng.normal(size=(40,16))
        args=(np.ones((2,20)),np.ones((2,3,40)),np.ones((3,40)),np.ones(2),b,b,5.)
        mask=np.array([1,5,7])
        p=np.arange(20)[None]
        before=fit_target(src,*args,y,mask,p)
        y[:,mask]+=1.e6
        src[:,:,mask]-=1.e6
        after=fit_target(src,*args,y,mask,p)
        for k in before:
            np.testing.assert_array_equal(before[k],after[k])


if __name__=="__main__":
    unittest.main()