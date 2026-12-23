"""Versioned, conservative voxel geometry for open-area preflight.

This broad phase is not a visual line-of-sight oracle near mesh boundaries.
A backend may only use it in surveyed regions with independent RGB validation.
"""
from dataclasses import dataclass
import math

import numpy as np

from simulation.math3d import Pose


class UnknownCoverage(RuntimeError):
    """A needed segment and its envelope are not inside a surveyed cube."""


@dataclass(frozen=True)
class Cube:
    # Values aligned to UE grid centers, array axes [east, up, north].
    center_eun: tuple[float, float, float]
    resolution_m: float
    occupied: np.ndarray

    def __post_init__(self):
        if (len(self.center_eun)!=3 or not all(math.isfinite(x) for x in self.center_eun)
                or not math.isfinite(self.resolution_m) or self.resolution_m<=0):
            raise ValueError("Invalid surveyed cube scale or origin")
        a=self.occupied
        if (not isinstance(a,np.ndarray) or a.dtype!=np.bool_ or a.ndim!=3
                or len(set(a.shape))!=1 or a.shape[0]<2 or a.shape[0]%2):
            raise ValueError("Expected an even, cubic boolean occupancy array")
        frozen=np.array(a,dtype=np.bool_,copy=True,order="C")
        frozen.flags.writeable=False
        object.__setattr__(self,"occupied",frozen)

    @property
    def first_center(self):
        return np.asarray(self.center_eun)-self.resolution_m*(self.occupied.shape[0]//2)

    def hit(self, p, q, inflation):
        p=np.asarray(p,dtype=np.float64)
        q=np.asarray(q,dtype=np.float64)
        inflation=np.asarray(inflation,dtype=np.float64)
        side=self.occupied.shape[0]
        first=self.first_center
        h=self.resolution_m
        outer_half=.5*h+inflation
        lo=(np.minimum(p,q)-outer_half-first)/h
        hi=(np.maximum(p,q)+outer_half-first)/h
        # The full checked envelope must be inside, with a one-voxel safety border.
        low=np.ceil(lo-1e-10).astype(int)
        high=np.floor(hi+1e-10).astype(int)
        if np.any(low<1) or np.any(high>=side-1):
            raise UnknownCoverage("Segment touches unsurveyed voxel boundary")
        sub=self.occupied[tuple(slice(int(a),int(b)+1) for a,b in zip(low,high))]
        hits=np.argwhere(sub)
        if not len(hits):
            return False
        ctr=first+(hits+low)*h
        bounds_min=ctr-outer_half
        bounds_max=ctr+outer_half
        valid=np.ones(len(ctr),dtype=bool)
        enter=np.zeros(len(ctr))
        leave=np.ones(len(ctr))
        delta=q-p
        for axis,d in enumerate(delta):
            if abs(d)<1e-12:
                valid &= (p[axis]>=bounds_min[:,axis]-1e-10)&(p[axis]<=bounds_max[:,axis]+1e-10)
            else:
                t1=(bounds_min[:,axis]-p[axis])/d
                t2=(bounds_max[:,axis]-p[axis])/d
                enter=np.maximum(enter,np.minimum(t1,t2))
                leave=np.minimum(leave,np.maximum(t1,t2))
        return bool(np.any(valid & (enter<=leave+1e-10)))


def center(p: Pose):
    return (p.east,p.up,p.north)


def camera_center(p: Pose):
    return (p.east+.27*math.sin(p.yaw), p.up, p.north+.27*math.cos(p.yaw))


class LocalGeometry:
    def __init__(self, cubes):
        self.cubes=tuple(cubes)
        if not self.cubes:
            raise ValueError("No surveyed geometry")

    def _hit(self,p,q,pad):
        # Occupancy of sampled meshes is conservative. Any surveyed hit suffices
        # to reject a route; a fully covered negative query is required otherwise.
        if not all(math.isfinite(x) for x in (*p,*q,*pad)):
            raise ValueError("Nonfinite geometry query")
        tested=False
        for cube in self.cubes:
            try:
                if cube.hit(p,q,pad):
                    return True
                tested=True
            except UnknownCoverage:
                continue
        if not tested:
            raise UnknownCoverage("No surveyed cube covers this full query")
        return False

    def blocked_center_ray_broadphase(self, observer: Pose, target: Pose):
        return self._hit(camera_center(observer),center(target),(0.,0.,0.))

    def swept_body_broadphase(self,start:Pose,end:Pose):
        # Circumscribed horizontal box is yaw independent and cannot miss
        # overlap of the documented 0.25 x 0.32 m horizontal half envelope.
        h=math.hypot(.25,.32)
        return self._hit(center(start),center(end),(h,.15,h))
