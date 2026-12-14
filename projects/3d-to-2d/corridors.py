"""Mixed solid and passable obstacles for the RGB 3D-to-2D curriculum."""
from dataclasses import dataclass
from functools import cached_property
import math
import numpy as np
from scene import (DRONE_ALTITUDE_M, LowBlock, GroundRoute, CAR_BOUND_RADIUS_M, CAR_ROOF_Z_M, DT,
                   SOLID_SIZES_M, ground_route_clearance, footprint_gap)

OPEN_REAR_STAGE = '1-rear'
REAR_STAGE = '2N-rear'
STAGE_2A = '2A'
STAGE_2A_LENGTHS_M = (1.2, 1.4, 1.6)
STAGE_2B = '2B'
STAGE_2B_LENGTHS_M = (1.6, 1.8, 2.0)
STAGE_3A_RGB = '3A-rgb'  # Keep fixed-yaw '3A' for archived experiments.
STAGE_3A_LENGTHS_M = (2.0, 3.0, 4.0)
STAGE_3B_RGB = '3B-rgb'
STAGE_3C_RGB = '3C-rgb'
ARC_SECTIONS = 8
ARC_ANGLE_RAD = (.65, 1.03)
ARC_JOINT_M = .10
# These stages all use the same frustum-based tracking reward.
PROJECTED_TUNNELS = {STAGE_2A: STAGE_2A_LENGTHS_M, STAGE_2B: STAGE_2B_LENGTHS_M,
                     STAGE_3A_RGB: STAGE_3A_LENGTHS_M, STAGE_3B_RGB: STAGE_3A_LENGTHS_M,
                     STAGE_3C_RGB: (2.,2.5,3.,3.5,4.,4.5,5.,5.5,6.,6.5,7.,7.5,8.)}
REAR_STAGES = (OPEN_REAR_STAGE, REAR_STAGE, *PROJECTED_TUNNELS)
NARROW_STAGES = ('2N', REAR_STAGE, *PROJECTED_TUNNELS)
SHORT_STAGES = (OPEN_REAR_STAGE, '2R', *NARROW_STAGES)
STAGES = (*SHORT_STAGES, '3A', '3B', '3C')
# One combined stage-2 variant. Keep 2R available for archived rollouts.
NARROW_OPENING_M = 2.00
NARROW_ALTITUDE_M = 3.80
REAR_ALTITUDE_M = 4.80
REAR_OPENING_M = 1.00
# Gazebo target plan view. Cover the bumper and both outer hub faces.
CAR_OUTER_WIDTH_M = 2 * .38 + .123
CAR_PLAN_BOXES = ((.66, .315), (.22, CAR_OUTER_WIDTH_M/2))
REAR_MIN_GAP_M = .025


def opening_for(stage):
    if stage == OPEN_REAR_STAGE:
        return None
    if stage in (REAR_STAGE, *PROJECTED_TUNNELS):
        return REAR_OPENING_M
    return NARROW_OPENING_M if stage == '2N' else 2.44


def car_block_gap(block, x, y, yaw):
    '''Signed separating-axis margin for the oriented body and wheel envelopes.
    Accept a single car pose or arrays along the trajectory. Positive means
    separated on at least one axis for each box; a touch counts as contact.
    '''
    u, v = block.local(x, y)
    angle = yaw - block.yaw
    scalar = np.isscalar(angle)
    if scalar:
        c, s = math.cos(angle), math.sin(angle)
        larger, smaller = max, min
    else:
        c, s = np.cos(angle), np.sin(angle)
        larger, smaller = np.maximum, np.minimum
    a, b = abs(c), abs(s)
    bx, by = block.width/2, block.length/2
    along = abs(u*c+v*s) - (bx*a+by*b)
    across = abs(v*c-u*s) - (bx*b+by*a)
    margin = math.inf
    for hx, hy in CAR_PLAN_BOXES:
        wall_axes = larger(abs(u)-bx-(hx*a+hy*b), abs(v)-by-(hx*b+hy*a))
        car_axes = larger(along-hx, across-hy)
        margin = smaller(margin, larger(wall_axes, car_axes))
    return margin


def altitude_for(stage):
    if stage in REAR_STAGES:
        return REAR_ALTITUDE_M
    return NARROW_ALTITUDE_M if stage == '2N' else DRONE_ALTITUDE_M

ARENAS = {s: ((30.,30.) if s in SHORT_STAGES else (40.,40.)) for s in STAGES}
# Generate layouts on the original clock so the same seed keeps the same map.
ROUTE_SECONDS = {s: (30 if s in SHORT_STAGES else 120) for s in STAGES}
SECONDS = {s: (25 if s in REAR_STAGES else ROUTE_SECONDS[s]) for s in STAGES}
ARENAS[STAGE_3C_RGB] = (40., 40.)
SECONDS[STAGE_3C_RGB] = 100
ROUTE_SECONDS[STAGE_3C_RGB] = 120
REAR_SPEED_FACTOR = ROUTE_SECONDS[REAR_STAGE] / SECONDS[REAR_STAGE]


def rear_timing(stage, xy, yaw, speed):
    # Resample the path and its continuous heading, keeping the simulator at 20 Hz.
    old = np.arange(len(xy))
    clock = np.linspace(0., old[-1], int(round(SECONDS[stage] / DT)) + 1)
    pos = np.column_stack([np.interp(clock, old, axis) for axis in xy.T])
    angles = np.interp(clock, old, yaw)
    distance = np.interp(clock, old, np.r_[0., np.cumsum(speed * DT)])
    return pos, angles, np.diff(distance) / DT, np.diff(angles) / DT


@dataclass(frozen=True)
class Box(LowBlock):
    yaw: float = 0.

    @cached_property
    def cs(self):
        return math.cos(self.yaw), math.sin(self.yaw)

    def local(self, x, y):
        c,s=self.cs
        return c*(x-self.x)+s*(y-self.y), c*(y-self.y)-s*(x-self.x)

    def planar_distance(self,x,y):
        u,v=self.local(x,y)
        if np.isscalar(u):
            return math.hypot(max(abs(u)-self.width/2,0),max(abs(v)-self.length/2,0))
        return np.hypot(np.maximum(abs(u)-self.width/2,0),np.maximum(abs(v)-self.length/2,0))

    @cached_property
    def radius(self):
        return math.hypot(self.width,self.length)/2

    def blocks_ray(self,start,finish):
        if (abs(self.x-finish[0])>self.radius+abs(start[0]-finish[0]) or
                abs(self.y-finish[1])>self.radius+abs(start[1]-finish[1])):
            return False
        a=(*self.local(*start[:2]),start[2])
        b=(*self.local(*finish[:2]),finish[2])
        t0,t1=0.,1.
        for x,y,lo,hi in zip(a,b,(-self.width/2,-self.length/2,self.base_z),
                              (self.width/2,self.length/2,self.top)):
            d=y-x
            if abs(d)<1e-12:
                if not lo<=x<=hi:return False
            else:
                l,h=sorted(((lo-x)/d,(hi-x)/d))
                t0,t1=max(t0,l),min(t1,h)
                if t0>t1:return False
        return True

    def bounds(self):
        c,s=map(abs,self.cs)
        return LowBlock(self.x,self.y,c*self.width+s*self.length,s*self.width+c*self.length,self.height)

class Portal:
    """Polyline of oriented boxes. The number and dimensions of pieces are fixed per slot."""
    def __init__(self, points, length, kind, count, *, joint=None):
        self.joint=joint
        self.kind,self.width=kind,length
        self.x,self.y=points[len(points)//2]
        self.line=points[::(len(points)-1)//count].copy()
        d=np.diff(self.line,axis=0)
        self.ds=np.linalg.norm(d,axis=1)
        self.u=d/self.ds[:,None]
        self.offset=np.r_[0.,np.cumsum(self.ds)]
        self.bound=length/2+2.
        self.set_opening(2.44)

    def set_opening(self, opening):
        # Local X follows the vehicle. The free passage is along local Y.
        length, count = self.width, len(self.u)
        wall = .18
        offset = (opening + wall) / 2
        self.pieces=[]
        self.centers=[]
        for i,((x,y),(c,s)) in enumerate(zip((self.line[1:]+self.line[:-1])/2,self.u)):
            angle=math.atan2(s,c)
            if self.joint is None:
                w=length/count+(.48 if count>1 else 0.)
            else:
                # Overlap only on interior seams. The required overlap per side
                # is the outer half-width times tan(half the joint angle).
                before=self.joint/2 if i else 0.
                after=self.joint/2 if i<count-1 else 0.
                w=length/count+before+after
                x+=c*(after-before)/2
                y+=s*(after-before)/2
            for sign in (-1,1):
                self.pieces.append(Box(x-sign*s*offset,y+sign*c*offset,w,wall,.92,0.,angle))
            self.pieces.append(Box(x,y,w,opening+2*wall,.18,.92,angle))
            self.centers.append(Box(x,y,w,opening,1.1,0.,angle))
        self.pieces=tuple(self.pieces)

    def components(self):
        return self.pieces

    def contains_ground_center(self,x,y):
        if abs(x-self.x)>self.bound or abs(y-self.y)>self.bound:return False
        for b in self.centers:
            a,c=b.local(x,y)
            if abs(a)<=b.width/2 and abs(c)<=b.length/2:return True
        return False

    def membership(self,xy):
        inside=np.zeros(len(xy),bool)
        for b in self.centers:
            a,c=b.local(*xy.T)
            inside|=(abs(a)<=b.width/2)&(abs(c)<=b.length/2)
        return inside

    def project(self,x,y):
        # Nearest arc point, extended along the entry and exit tangents.
        a=np.array([x,y])-self.line[:-1]
        along=np.sum(a*self.u,axis=1)
        foot=np.clip(along,0,self.ds)
        foot[0]=min(foot[0],along[0])
        foot[-1]=max(foot[-1],along[-1])
        residual=a-foot[:,None]*self.u
        distance2=np.sum(residual**2,axis=1)
        i=int(np.argmin(distance2))
        return self.offset[i]+foot[i],math.sqrt(distance2[i])

def channel(length,kind,rng):
    # The path is the integral of its heading, parameterized by arc length.
    count=10 if length>=4 and kind!='line' else 1
    n=400
    t=(np.arange(n)+.5)/n
    a=rng.uniform(-.13,.13)
    sign=rng.choice([-1,1])
    if kind=='arc': theta=a+sign*rng.uniform(*ARC_ANGLE_RAD)*(t-.5)
    elif kind=='s': theta=a+sign*rng.uniform(.26,.42)*np.cos(2*np.pi*t)
    else: theta=np.full(n,a)
    p=np.vstack([[0.,0.],np.cumsum(np.c_[np.cos(theta),np.sin(theta)]*(length/n),0)])
    p-=(p[0]+p[-1])/2
    return p, math.tan(theta[0]),math.tan(theta[-1])

def join(p1,p2,m1,m2):
    length=p2[0]-p1[0]
    if length<.75:raise ValueError('gate spacing')
    t=np.linspace(0,1,int(length/.025)+2)
    y=p1[1]+(p2[1]-p1[1])*(3-2*t)*t*t+length*t*(1-t)*((1-t)*m1-t*m2)
    return np.c_[p1[0]+t*length,y]

def sample_open_rear(rng):
    """Forward-only car with unrestricted starting heading and five smooth turns."""
    n = int(round(ROUTE_SECONDS[OPEN_REAR_STAGE] / DT))
    t = np.arange(n + 1) * DT
    yaw = np.full(n + 1, rng.uniform(-math.pi, math.pi))
    signs = rng.choice([-1., 1.], 5)
    if np.all(signs == signs[0]):
        signs[-1] *= -1
    for i, sign in enumerate(signs):
        span = rng.uniform(4.2, 5.5)
        start = i * 6. + rng.uniform(0., 6. - span)
        u = np.clip((t - start) / span, 0., 1.)
        # Peak angular speed keeps the desired rear point below 1.6 m/s at the faster clock.
        turn = sign * rng.uniform(.10, .32) * span / 1.5
        yaw += turn * u * u * (3. - 2. * u)
    speed = rng.uniform(.63, .70) + .05 * np.sin(
        t[:-1] * rng.uniform(.4, .9) + rng.uniform(0., 2. * math.pi))
    mid = (yaw[:-1] + yaw[1:]) * .5
    steps = np.column_stack((np.cos(mid), np.sin(mid))) * (speed * DT)[:, None]
    xy = np.vstack((np.zeros(2), np.cumsum(steps, axis=0)))
    xy -= (xy.max(axis=0) + xy.min(axis=0)) * .5
    xy += rng.uniform(-.45, .45, 2)
    if np.max(np.abs(xy)) > 10.75:
        return None
    return GroundRoute(*rear_timing(OPEN_REAR_STAGE, xy, yaw, speed), None)


def sample(stage,rng):
    if stage == STAGE_3C_RGB:
        from mixed_course import new_mixed_route
        return new_mixed_route(rng)
    if stage == OPEN_REAR_STAGE:
        return sample_open_rear(rng)
    small=stage in SHORT_STAGES
    rows=1 if small else 3
    lanes=(np.array([0.]) if small else np.array([-7.4,0.,7.4]))+rng.uniform(-.35,.35,rows)
    half=9.35 if small else 10.25
    phi=rng.uniform(-math.pi,math.pi)
    c,s=math.cos(phi),math.sin(phi)
    rot=np.array([[c,s],[-s,c]])
    origin=rng.uniform(-.6,.6,2)
    reflect=rng.choice([-1,1])
    lens=[1.2,1.6,2.] if small else [1.2,1.6,2.,4.4,5.6]
    if stage in PROJECTED_TUNNELS:
        lens=list(PROJECTED_TUNNELS[stage])
    kinds=['line']*len(lens)
    if stage == STAGE_3B_RGB:kinds=['arc']*len(lens)
    if stage=='3B':kinds[4]='arc'
    if stage=='3C':
        kinds[4]='s'
        kinds[3]=rng.choice(['arc','line'])
    thru=set(rng.choice(3,size=int(rng.integers(1,3)),replace=False))
    if not small:
        thru.add(int(rng.choice([3,4])) if stage=='3A' else 4)
        if rng.random()<.38:thru.update([3,4])
    layout=rng.permutation(len(lens))
    order=iter(layout)
    portals=[None]*len(lens)
    modes=tuple('through' if k in thru else 'bypass' for k in range(len(lens)))
    pieces=[]
    islands=[]
    for i,y in enumerate(lanes):
        dx=(-1)**i
        def world(p):
            return (p*np.array([dx,reflect]))@rot+origin
        u0=np.array([-half,y])
        slope=0.
        stations=[-4.9,0,4.9] if small else ([-5.15,5.15] if i!=1 else [0.])
        if stage in (STAGE_3A_RGB, STAGE_3B_RGB):
            # Keep the 2B clock and path span. Allocate space between tunnel ends
            # in travel order, preserving the fixed shape of each Gazebo slot.
            widths=np.asarray(lens)[layout]
            gap=2.55
            stations=np.cumsum(widths)-widths/2+np.arange(len(widths))*gap
            stations-=(widths.sum()+(len(widths)-1)*gap)/2
        for sx in stations:
            idx=next(order)
            length=lens[idx]
            path,m0,m1=channel(length,kinds[idx],rng)
            cx=sx+rng.uniform(-.25,.25)
            cy=y+rng.uniform(-1.,1.)*(.65 if length>=4 else 1.)
            path+=np.array([cx,cy])
            shift=0 if idx in thru else rng.choice([-1,1])*rng.uniform(3.12,3.45)
            count=10 if (idx==4 and stage in ('3B','3C')) or (idx==3 and stage=='3C') else 1
            if stage == STAGE_3B_RGB:
                portals[idx]=Portal(world(path+[0.,shift]),length,kinds[idx],ARC_SECTIONS,joint=ARC_JOINT_M)
                if idx not in thru:
                    # The bypass is independent of the hidden turn of the unused tunnel.
                    path,m0,m1=channel(length,'line',rng)
                    path+=np.array([cx,cy])
            else:
                portals[idx]=Portal(world(path+[0.,shift]),length,kinds[idx],count)
            # Continue tangent to each entrance to keep the car clear of both posts.
            a=path[0]-np.array([.45,.45*m0])
            b=path[-1]+np.array([.45,.45*m1])
            for part in (join(u0,a,slope,m0),np.linspace(a,path[0],25),path,np.linspace(path[-1],b,25)):
                pieces.append(world(part[:-1]))
            u0,slope=b,m1
        pieces.append(world(join(u0,np.array([half,y]),slope,0.)[:-1]))
        if i<rows-1:
            radius=(lanes[i+1]-y)/2
            t=np.linspace(0,np.pi,600,endpoint=False)
            pieces.append(world(np.c_[half+radius*np.sin(t),y+radius*(1-np.cos(t))]))
            islands.append(world(np.array([half,y+radius])))
    pieces.append(world(np.array([[half,lanes[-1]]])))
    grid=np.vstack(pieces)
    bound=ARENAS[stage][0]/2
    if np.any(abs(grid)>bound-3.):return
    arclen=np.r_[0,np.cumsum(np.linalg.norm(np.diff(grid,axis=0),axis=1))]
    steps=ROUTE_SECONDS[stage]*20
    vbar=arclen[-1]/ROUTE_SECONDS[stage]
    amp=.048 if small else min(.048,.799-vbar,vbar-.651)
    if amp<.01:return
    speed=vbar+amp*np.sin(np.arange(steps)*2*np.pi*rng.integers(2,5 if small else 11)/steps+rng.uniform(-np.pi,np.pi))
    dist=np.r_[0.,np.cumsum(speed*DT)]
    xy=np.column_stack([np.interp(dist,arclen,v) for v in grid.T])
    yaw=np.unwrap(np.arctan2(*np.gradient(xy,axis=0).T[::-1]))
    rate=np.diff(yaw)/DT
    if np.max(np.abs(rate))>1.55:return
    occupied=[]
    clearance=100.
    for k,t in enumerate(portals):
        inside=t.membership(xy)
        if np.count_nonzero(inside & ~np.roll(inside,1))!=int(k in thru):return
        if stage in (STAGE_3A_RGB, STAGE_3B_RGB):
            # Use the actual aperture when spacing the longer roofs. The final
            # car-vs-wall check uses the full oriented footprint after retiming.
            t.set_opening(opening_for(stage))
        boxes=[b.bounds() for b in t.components() if b.base_z>CAR_ROOF_Z_M]
        for b in boxes:
            if abs(b.x)+b.width/2>bound-.5 or abs(b.y)+b.length/2>bound-.5:return
            if any(footprint_gap(b,q)<1.0 for q in occupied):return
        occupied+=boxes
        if stage in (STAGE_3A_RGB, STAGE_3B_RGB):
            continue
        for b in t.components():
            if b.base_z<=CAR_ROOF_Z_M:
                clearance=min(clearance,ground_route_clearance(b,*xy.T))
                if clearance<.16:return
    solids=[]
    for k,size in enumerate(SOLID_SIZES_M*(1 if small else 2)):
        for j in range(140):
            if k<len(islands) and j<15:
                pt=islands[k]+rng.uniform(-.4,.4,2)
            elif k<4 and j<80:
                ii=int(rng.integers(len(xy)))
                pt=xy[ii]+np.array([-math.sin(yaw[ii]),math.cos(yaw[ii])])*rng.choice([-1,1])*rng.uniform(2.55,3.25)
            else:pt=rng.uniform(-bound+2,bound-2,2)
            b=Box(*pt,*size,0.,rng.uniform(-np.pi,np.pi))
            box=b.bounds()
            if abs(b.x)+box.width/2>bound-.4 or abs(b.y)+box.length/2>bound-.4:continue
            if any(footprint_gap(box,o)<1. for o in occupied):continue
            gap=ground_route_clearance(b,*xy.T)
            if gap<.16:continue
            clearance=min(clearance,gap)
            occupied.append(box)
            solids.append(b)
            break
        else:return
    # Place solids using the original envelope first. For paired seeds this
    # preserves both the route and the random reset offset, even near a gate.
    if stage in NARROW_STAGES:
        for t in portals:
            t.set_opening(opening_for(stage))
        ground = [*solids, *(b for t in portals for b in t.components() if b.base_z <= CAR_ROOF_Z_M)]
        if stage in (REAR_STAGE, *PROJECTED_TUNNELS):
            xy, yaw, speed, rate = rear_timing(stage, xy, yaw, speed)
            if np.max(np.abs(rate)) > 1.55:
                return
            for k, t in enumerate(portals):
                inside = t.membership(xy)
                if np.count_nonzero(inside & ~np.roll(inside, 1)) != int(k in thru):
                    return
            # Check the entire footprint through the entrance and exit turns.
            clearance = min(float(np.min(car_block_gap(b,*xy.T,yaw))) for b in ground)
            if clearance < REAR_MIN_GAP_M:
                return
        else:
            clearance = min(ground_route_clearance(b,*xy.T) for b in ground)
            if clearance < .16:
                return
    return GroundRoute(xy,yaw,speed,rate,clearance,tuple(solids),tuple(portals),modes)

def new_route(stage,rng):
    for _ in range(500 if stage == STAGE_3B_RGB else 150):
        a=sample(stage,rng)
        if a is not None:return a
    raise RuntimeError('no collision-free corridor layout for '+stage)
