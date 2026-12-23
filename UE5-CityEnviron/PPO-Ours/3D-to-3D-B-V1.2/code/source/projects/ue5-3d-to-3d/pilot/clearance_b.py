"""B-stage safety factor from surveyed solid geometry; independent of RGB input."""
import math
import numpy as np
from geometry.local_broadphase import UnknownCoverage

class ClearanceField:
    """Conservative distance to a voxel solid, using a yaw-independent X3 envelope."""
    def __init__(self,cubes):
        if not cubes:raise ValueError('Missing native voxel coverage')
        self.h=float(cubes[0].resolution_m)
        self.origin=np.min([c.first_center for c in cubes],axis=0)
        starts=[];end=[]
        for c in cubes:
            if c.resolution_m!=self.h:raise ValueError('Inconsistent resolution')
            shift=(c.first_center-self.origin)/self.h
            idx=np.rint(shift).astype(int)
            if not np.allclose(idx,shift,rtol=0,atol=1e-7):raise ValueError('Unaligned voxels')
            starts.append(idx);end.append(idx+np.asarray(c.occupied.shape))
        dims=tuple(np.max(end,axis=0))
        self.known=np.zeros(dims,dtype=bool);self.occ=np.zeros(dims,dtype=bool)
        for c,idx,tail in zip(cubes,starts,end):
            sel=tuple(slice(int(a),int(b)) for a,b in zip(idx,tail))
            self.known[sel]=True
            self.occ[sel]|=c.occupied
        self.known.flags.writeable=False;self.occ.flags.writeable=False

    def clearance(self,observer):
        c=np.asarray((observer.east,observer.up,observer.north),dtype=np.float64)
        if not np.isfinite(c).all():raise ValueError('Nonfinite center')
        h=self.h
        radius=math.hypot(.25,.32)
        pad=np.asarray((radius,.15,radius))+.5*h
        # No solid farther than this stage's 2 m saturation needs to be read,
        # but every potentially modifying cell must be known.
        lo=np.ceil((c-pad-2.-self.origin)/h-1e-10).astype(int)
        hi=np.floor((c+pad+2.-self.origin)/h+1e-10).astype(int)
        if np.any(lo<0) or np.any(hi>=np.asarray(self.occ.shape)):
            raise UnknownCoverage('Clearance shell extends beyond voxel coverage')
        sel=tuple(slice(int(a),int(b)+1) for a,b in zip(lo,hi))
        if not self.known[sel].all():
            raise UnknownCoverage('Clearance shell includes unsurveyed cells')
        occupied=np.argwhere(self.occ[sel])
        if not len(occupied):return 2.
        center=self.origin+(occupied+lo)*h
        d=np.maximum(np.abs(center-c)-pad,0.)
        return min(2.,float(np.sqrt(np.einsum('ij,ij->i',d,d).min())))

def safety_factor(clearance_m):
    if not math.isfinite(clearance_m) or clearance_m<0:raise ValueError('Invalid clearance')
    if clearance_m<.30:return clearance_m*(.83/.30)
    if clearance_m<2.:return .83+(clearance_m-.30)*(.17/1.70)
    return 1.

def b_objective(*,base_reward,visible,failed,clearance_m):
    """B has no obstacle-side preference. Multiply only visible nonfailure base."""
    if failed or not visible:return base_reward
    return base_reward*safety_factor(clearance_m)
