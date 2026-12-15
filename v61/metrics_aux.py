"""Independent weighted contrast using two scoring control thirds."""
import numpy as np
from .common import array


def literal_observation(line,rotation,q):
    c=array(line,"control")
    n=array(line,"control_n")
    a,b=sorted(set([1,2,3])-{1+rotation})
    mean=(n[a,:,None]*c[a]+n[b,:,None]*c[b])/(n[a]+n[b])[:,None]
    return np.stack([array(line,"case")[i]-np.average(mean,axis=0,weights=array(line,"counts")[i]) for i in q])
