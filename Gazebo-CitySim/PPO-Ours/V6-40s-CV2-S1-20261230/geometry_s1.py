import ctypes
from pathlib import Path
import numpy as np

def generate_labels(states,candidates,boxes):
    x=np.ascontiguousarray(states,dtype=np.float64).reshape(-1,85)
    a=np.ascontiguousarray(candidates,dtype=np.float32).reshape(-1,9,4)
    b=np.ascontiguousarray(boxes,dtype=np.float64).reshape(-1,6)
    assert len(x)==len(a) and len(b)<=256 and np.isfinite(x).all() and np.isfinite(a).all()
    assert np.abs(a).max()<=1 and np.all((x[:,4]>=1)&(x[:,4]<=20)&(x[:,4]%1==0))
    y=np.zeros_like(a)
    lib=ctypes.CDLL(str(Path(__file__).with_name('kinematics.so').resolve()))
    fn=lib.labels
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*4
    fn.restype=None
    fn(len(x),len(b),b.ctypes.data,x.ctypes.data,a.ctypes.data,y.ctypes.data)
    # A sample near the route end may have only the 0.5s label.
    ok=x[:,4:5]>=np.array([10,20])
    return y,ok
