"""Conservative native voxel union: a negative result requires complete coverage."""
import numpy as np
from geometry.local_broadphase import LocalGeometry,UnknownCoverage

class OverlapSurvey(LocalGeometry):
    def _hit(self,p,q,pad):
        a=np.asarray(p,dtype=np.float64);b=np.asarray(q,dtype=np.float64)
        if not np.isfinite(np.concatenate((a,b,np.asarray(pad)))).all():
            raise ValueError('Nonfinite survey query')
        try:
            if super()._hit(p,q,pad):
                return True
            # Negative for an entirely contained cube; still include any hit
            # from partial overlapping cubes below for conservative agreement.
            single=True
        except UnknownCoverage:
            single=False
        delta=b-a;covered=[]
        for cube in self.cubes:
            h=cube.resolution_m
            ext=np.asarray(pad)+.5*h
            lo=cube.first_center+h+ext
            hi=cube.first_center+(cube.occupied.shape[0]-2)*h-ext
            m,n=0.,1.
            for ax in range(3):
                if abs(delta[ax])<1e-12:
                    if not lo[ax]<=a[ax]<=hi[ax]:
                        m,n=1.,0.;break
                else:
                    l,r=sorted(((lo[ax]-a[ax])/delta[ax],(hi[ax]-a[ax])/delta[ax]))
                    m,n=max(m,l),min(n,r)
                    if m>n:break
            if m>n:continue
            try:
                if cube.hit(a+m*delta,a+n*delta,pad):return True
            except UnknownCoverage:
                continue
            covered.append((m,n))
        if single:return False
        end=0.
        for lo,hi in sorted(covered):
            if lo>end+1e-10:break
            end=max(end,hi)
            if end>=1.-1e-10:return False
        raise UnknownCoverage('At least one portion of the segment is unsurveyed')
