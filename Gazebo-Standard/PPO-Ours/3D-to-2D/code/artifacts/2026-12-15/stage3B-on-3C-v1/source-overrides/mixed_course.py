"""Stage 3C: procedural RGB course with five modular tunnels and two solid detours."""
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from corridors import (Box, Portal, REAR_MIN_GAP_M, REAR_OPENING_M, STAGE_3C_RGB,
                       SECONDS, ARENAS, car_block_gap)
from scene import (CAR_ROOF_Z_M, DT, GroundRoute, SOLID_SIZES_M,
                   footprint_gap, ground_route_clearance)

LENGTH_OPTIONS = ((2., 2.5, 3., 3.5, 4.), (3., 3.5, 4.), (4., 4.5, 5., 5.5, 6.),
                  (5., 5.5, 6.), (5., 5.5, 6.))
KINDS = ('line', 'arc', 'arc', 's', 's')
MODULE_M = .5
JOINT_M = .16
SPACING_M = 1.
SEGMENTS = 45
# A constant total length gives the same number of 0.5 m Gazebo pieces at every
# reset. The number assigned to each portal is randomized, not their dimensions.
LAYOUTS = tuple(xs for xs in product(*LENGTH_OPTIONS) if sum(xs) == SEGMENTS*MODULE_M)
SOLID_SIZES = SOLID_SIZES_M * 2
HALF = ARENAS[STAGE_3C_RGB][0] / 2
N = round(SECONDS[STAGE_3C_RGB] / DT)


@dataclass(frozen=True)
class MixedRoute(GroundRoute):
    # Ordered by the car's trip, each pair is (path sample at turn start, block index).
    detours: tuple = ()


def config():
    return dict(arena_m=ARENAS[STAGE_3C_RGB], solid_obstacles=len(SOLID_SIZES),
                tunnels_traversed=[2,3,4], tunnel_kinds=KINDS,
                lengths_by_slot_m=LENGTH_OPTIONS, module_length_m=MODULE_M,
                modules=SEGMENTS, joint_overlap_m=JOINT_M, min_obstacle_gap_m=SPACING_M,
                bends_deg=[0,[30,60],[60,90],[45,60],[45,60]],
                right_angle_probability=.5, solid_detours=2)


def _bearing(a):
    return np.array([math.cos(a),math.sin(a)])


def _piece(start, yaw, length, turns):
    """Equal arc-length samples, including every join and the S inflection."""
    count = max(24, 2*int(round(length*20)))
    u = np.linspace(0.,1.,count+1)
    course = yaw + np.interp(u,np.linspace(0.,1.,len(turns)+1),np.cumsum([0.,*turns]))
    mid = .5*(course[1:]+course[:-1])
    step = length/count*np.sinc(np.diff(course)/(2*np.pi))
    xy = np.empty((count+1,2))
    xy[0] = start
    xy[1:] = start + np.cumsum(np.c_[np.cos(mid)*step,np.sin(mid)*step],axis=0)
    return xy,course


def _tunnel(points, idx, lengths, angles):
    n = int(round(lengths[idx]/MODULE_M))
    assert (len(points)-1)%n == 0
    t = Portal(points,lengths[idx],KINDS[idx],n,joint=JOINT_M)
    t.set_opening(REAR_OPENING_M)
    t.turns = angles[idx]
    return t


def _angles(rng):
    big = 90. if rng.random()<.5 else rng.uniform(60.,90.)
    sign = rng.choice([-1.,1.],size=4)
    arc,sharp,s1,s2 = np.radians([rng.uniform(30.,60.),big,
                                  rng.uniform(45.,60.),rng.uniform(45.,60.)])*sign
    return ((0.,),(arc,),(sharp,),(s1,-s1),(s2,-s2))


def _plan(rng):
    lengths = LAYOUTS[rng.integers(len(LAYOUTS))]
    angles = _angles(rng)
    n = int(rng.integers(2,5))
    chosen = list(map(int,rng.choice(5,n,replace=False)))
    # Leave a pair of consecutive tunnels; the other two maneuvers avoid solids.
    seq = chosen+[-1,-2]
    while True:
        rng.shuffle(seq)
        pairs = [i for i in range(1,len(seq)) if min(seq[i-1:i+1])>=0]
        if pairs: break
    paired = int(rng.choice(pairs))
    radii = rng.uniform(2.95,3.55,2)
    bends = np.radians(rng.uniform(77.,112.,2))*rng.choice([-1,1],2)
    total = rng.uniform(45.5,46.9)
    remain = total - sum(lengths[i] for i in chosen) - np.sum(radii*np.abs(bends))
    gaps = np.full(len(seq)+1,1.7)
    gaps[0],gaps[-1],gaps[paired] = 2.9,3.2,rng.uniform(2.05,2.85)
    if gaps.sum()>remain: return
    others = np.arange(len(gaps))!=paired
    gaps[others] += (remain-gaps.sum())*rng.dirichlet(np.ones(sum(others))*2.8)
    parts,headings,distances,spans,avoids = [],[],[],{},[]
    cursor,yaw,dist = np.zeros(2),0.,0.

    def add(length,turns):
        nonlocal cursor,yaw,dist
        xy,a = _piece(cursor,yaw,length,turns)
        parts.append(xy[:-1])
        headings.append(a[:-1])
        distances.append(dist+np.arange(len(a)-1)*length/(len(a)-1))
        cursor,yaw,dist = xy[-1],a[-1],dist+length
        return xy

    for j,gap in enumerate(gaps):
        # Keep the first and last 0.5 m tangent to the corresponding mouth.
        add(.5,(0.,))
        angle = rng.uniform(-1.,1.)*min(1.3,(gap-1.)*.31)
        add(gap-1.,(angle,))
        add(.5,(0.,))
        if j==len(seq): break
        k = seq[j]
        if k>=0:
            spans[k] = add(lengths[k],angles[k])
        else:
            idx = -k-1
            # A straight continuation from here intersects the solid's center.
            goal = cursor + _bearing(yaw)*radii[idx]*rng.uniform(.99,1.10)
            avoids.append((dist,goal,yaw,1+idx))
            add(radii[idx]*abs(bends[idx]),(bends[idx],))

    raw = np.vstack([*parts,cursor])
    headings = np.concatenate([*headings,[yaw]])
    along = np.concatenate([*distances,[dist]])
    # Reject self-intersections and near passes before placing obstacles.
    sparse = raw[::12]
    sep = np.abs(np.subtract.outer(along[::12],along[::12]))
    d2 = sum(np.subtract.outer(axis,axis)**2 for axis in sparse.T)
    if np.any((sep>4.) & (d2<2.45**2)): return
    phi = rng.uniform(-np.pi,np.pi)
    c,s = _bearing(phi)
    rot = np.array([[c,s],[-s,c]])
    geo = raw@rot
    extent = np.ptp(geo,axis=0)
    if max(extent)>2*(HALF-3.6) or min(extent)<9.: return
    shift = rng.uniform(-HALF+3.6-geo.min(0),HALF-3.6-geo.max(0))
    geo += shift
    headings += phi
    t = (np.arange(N)+.5)/N
    speed = total/(N*DT)+.0576*np.sin(t*2*np.pi*rng.integers(4,9)+rng.uniform(-np.pi,np.pi))
    clock = np.r_[0.,np.cumsum(speed)*DT]
    xy = np.column_stack([np.interp(clock,along,axis) for axis in geo.T])
    yaw = np.interp(clock,along,headings)
    rate = np.diff(yaw)/DT
    if max(abs(rate))>1.55: return
    portals = [None]*len(KINDS)
    for k,path in spans.items():
        portals[k] = _tunnel(path@rot+shift,k,lengths,angles)
    solid = [None]*len(SOLID_SIZES)
    detours = []
    for d,pt,a,k in avoids:
        solid[k] = Box(*(pt@rot+shift),*SOLID_SIZES[k],0.,a+phi)
        detours.append((int(np.argmin(abs(clock-d))),k))
    modes = tuple('through' if i in chosen else 'bypass' for i in range(len(KINDS)))
    return xy,yaw,speed,rate,portals,solid,detours,modes,lengths,angles



def _placement(rng,plan):
    xy,yaw,speed,rate,portals,solids,detours,modes,lengths,angles = plan
    occupied = []

    def fits(boxes):
        for b in boxes:
            if max(abs(b.x)+b.width/2,abs(b.y)+b.length/2)>HALF-.5: return False
            if any(footprint_gap(b,q)<SPACING_M for q in occupied): return False
        return True

    def roofs(t):
        return [b.bounds() for b in t.components() if b.base_z>CAR_ROOF_Z_M]

    for t in portals:
        if t is None: continue
        boxes=roofs(t)
        if not fits(boxes): return
        occupied.extend(boxes)
    for b in solids:
        if b is None: continue
        if not fits([b.bounds()]): return
        if np.min(car_block_gap(b,*xy.T,yaw)) < .18: return
        occupied.append(b.bounds())

    def near_route(lo,hi):
        i=int(rng.integers(0,len(xy)))
        pt=xy[i]+rng.choice([-1.,1.])*_bearing(yaw[i]+np.pi/2)*rng.uniform(lo,hi)
        return pt,yaw[i]+rng.uniform(-.72,.72)

    for k in rng.permutation(len(portals)):
        if portals[k] is not None: continue
        for trial in range(80):
            if trial<48: pt,a=near_route(3.1,6.2)
            else: pt,a=rng.uniform(-15.,15.,2),rng.uniform(-np.pi,np.pi)
            path,_=_piece(np.zeros(2),a,lengths[k],angles[k])
            path += pt-path[len(path)//2]
            t=_tunnel(path,k,lengths,angles)
            boxes=roofs(t)
            if not fits(boxes): continue
            if any(ground_route_clearance(b,*xy.T)<.16 for b in t.centers): continue
            portals[k]=t
            occupied.extend(boxes)
            break
        else: return

    for k,size in enumerate(SOLID_SIZES):
        if solids[k] is not None: continue
        for attempt in range(100):
            if k<8 and attempt<50: pos,ang=near_route(2.,5.8)
            else: pos,ang=rng.uniform(-18.,18.,2),rng.uniform(-np.pi,np.pi)
            b=Box(*pos,*size,0.,ang)
            if not fits([b.bounds()]): continue
            if ground_route_clearance(b,*xy.T)<.16: continue
            solids[k]=b
            occupied.append(b.bounds())
            break
        else: return
    entry=[]
    for t,mode in zip(portals,modes):
        hit=t.membership(xy)
        indices=np.flatnonzero(hit)
        if mode=='through':
            if not len(indices) or indices[-1]-indices[0]+1!=len(indices): return
            entry.append((indices[0],indices[-1]))
        elif len(indices): return
    entry.sort()
    if min(b[0]-a[1] for a,b in zip(entry,entry[1:])) < 40: return
    # Check a swept path at 100 Hz with the complete chassis and both wheel faces.
    ground=[*solids,*(b for t in portals for b in t.components() if not b.base_z)]
    grid=np.arange(N*5+1)/5
    x,y,h=(np.interp(grid,np.arange(N+1),a) for a in (*xy.T,yaw))
    minimum=math.inf
    for b in ground:
        mask=((x-b.x)**2+(y-b.y)**2 < (math.hypot(b.width,b.length)/2+1.5)**2)
        if not np.any(mask): continue
        gap=car_block_gap(b,x[mask],y[mask],h[mask])
        minimum=min(minimum,float(gap.min()))
        if minimum<REAR_MIN_GAP_M: return
    return MixedRoute(xy,yaw,speed,rate,minimum,tuple(solids),tuple(portals),modes,tuple(detours))


def new_mixed_route(rng):
    for _ in range(300):
        plan=_plan(rng)
        if plan is not None:
            r=_placement(rng,plan)
            if r is not None: return r
    raise RuntimeError('Unable to sample a safe mixed RGB route')

