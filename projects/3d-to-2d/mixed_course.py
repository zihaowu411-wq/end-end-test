"""Stage 3C: procedural RGB course with five modular tunnels and two solid detours."""
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from corridors import (Box, Portal, REAR_MIN_GAP_M, REAR_OPENING_M, STAGE_3C_RGB,
                       SECONDS, ARENAS, car_block_gap)
from scene import (CAR_ROOF_Z_M, DT, GroundRoute, SOLID_SIZES_M,
                   footprint_gap, ground_route_clearance)

LENGTH_OPTIONS = ((2., 2.5, 3., 3.5, 4.), (3., 3.5, 4.), (4., 4.5, 5., 5.5, 6., 6.5, 7., 7.5, 8.),
                  (5., 5.5, 6.), (5., 5.5, 6.))
KINDS = ('line', 'arc', 'arc', 's', 's')
MODULE_M = .25
# The outer edge of the .68 m half-roof needs at least
# 2*.68*tan(.5/(2*min_radius)) of overlap at a curved seam.
JOINT_M = .12
CORNER_RADIUS_M = 1.50
# Cumulative steps per environment. Switch only when sampling a new scene.
RADIUS_SCHEDULE = ((0, 3.), (2000, 2.25), (4000, CORNER_RADIUS_M))
S_TURN_DEG = (70.,90.)
# Absolute heading change of the first half of each S. The second half reverses it.
JOINT_S_TURNS = {3.: (40.,55.), 2.25: (55.,70.), CORNER_RADIUS_M: S_TURN_DEG}
SPACING_M = 1.
TUNNEL_GAP_M = 4.0
OPEN_RUN_M = 5.0
OPEN_TIME_S = 6.0
CORNER_LENGTHS_M = (6., 6.5, 7., 7.5, 8.)
ARC_LENGTHS_M = (4., 4.5, 5., 5.5, 6.)
SEGMENTS = 94
# A constant total length gives the same number of 0.25 m Gazebo pieces at every
# reset. The number assigned to each portal is randomized, not their dimensions.
LAYOUTS = tuple(xs for xs in product(*LENGTH_OPTIONS) if sum(xs) == SEGMENTS*MODULE_M)
# Draw the large bend's length first, so the rare endpoint combinations
# (4 and 8 m) remain as likely as the middle lengths before placement.
BY_LENGTH = {x: tuple(z for z in LAYOUTS if z[2]==x) for x in LENGTH_OPTIONS[2]}
SOLID_SIZES = SOLID_SIZES_M * 2
HALF = ARENAS[STAGE_3C_RGB][0] / 2
N = round(SECONDS[STAGE_3C_RGB] / DT)


@dataclass(frozen=True)
class MixedRoute(GroundRoute):
    # Ordered by the car's trip, each pair is (path sample at turn start, block index).
    detours: tuple = ()
    # First and last frame at the same tangent intersection, plus signed radians.
    loops: tuple = ()


def config():
    return dict(arena_m=ARENAS[STAGE_3C_RGB], solid_obstacles=len(SOLID_SIZES),
                tunnels_traversed=[2,3,4], tunnel_kinds=KINDS,
                lengths_by_slot_m=LENGTH_OPTIONS, module_length_m=MODULE_M,
                tunnel_gap_m=TUNNEL_GAP_M,min_open_path_m=OPEN_RUN_M,min_open_seconds=OPEN_TIME_S,
                modules=SEGMENTS, joint_overlap_m=JOINT_M, min_obstacle_gap_m=SPACING_M,
                bends_deg=[0,[30,60],[60,90],list(S_TURN_DEG),list(S_TURN_DEG)],
                right_angle_radius_m=CORNER_RADIUS_M,
                right_angle_lengths_m=CORNER_LENGTHS_M, other_large_arc_lengths_m=ARC_LENGTHS_M,
                geometry_version="3c_tight_v2",
                right_angle_probability=.5, solid_detours=2, open_loops=2, loop_turn_deg=[275,310])


def _bearing(a):
    return np.array([math.cos(a),math.sin(a)])


def scheduled_radius(completed_steps):
    if completed_steps < 0:
        raise ValueError("Negative training step")
    return next(r for start,r in reversed(RADIUS_SCHEDULE) if completed_steps >= start)


def _piece(start, yaw, length, turns, *, corner_radius=CORNER_RADIUS_M):
    """Equal arc-length samples, including every join and the S inflection."""
    count = max(24, 2*int(round(length*20)))
    u = np.linspace(0.,1.,count+1)
    # Distance along the path drives the vehicle and the tunnel geometry.
    # Join two straight tangents with an exact quarter circle for either hand.
    if len(turns)==1 and abs(turns[0])==math.pi/2:
        angle=turns[0]
        radius=corner_radius
        arc=radius*abs(angle)
        leg=(length-arc)/2.
        if leg<0:
            raise ValueError("Tunnel too short for the prescribed circular corner")
        dist=length*u
        d=np.clip(dist-leg,0.,arc)
        phi=d/radius
        a=np.minimum(dist,leg)+radius*np.sin(phi)
        b=np.sign(angle)*(radius*(1.-np.cos(phi))+np.maximum(dist-leg-arc,0.))
        fwd=_bearing(yaw)
        xy=start+np.outer(a,fwd)+np.outer(b,[-fwd[1],fwd[0]])
        return xy,yaw+np.sign(angle)*phi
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


def _angles(rng, joint_s=None):
    big = 90. if joint_s is not None or rng.random()<.5 else rng.uniform(60.,90.)
    s_range = S_TURN_DEG if joint_s is None else joint_s
    sign = rng.choice([-1.,1.],size=4)
    arc,sharp,s1,s2 = np.radians([rng.uniform(30.,60.),big,
                                  rng.uniform(*s_range),rng.uniform(*s_range)])*sign
    return ((0.,),(arc,),(sharp,),(s1,-s1),(s2,-s2))


def _plan(rng,n,*,corner_radius=CORNER_RADIUS_M,joint_s=None):
    angles = _angles(rng,joint_s)
    corner = abs(angles[2][0])==math.pi/2
    options = CORNER_LENGTHS_M if corner else ARC_LENGTHS_M
    layouts = BY_LENGTH[options[rng.integers(len(options))]]
    lengths = layouts[rng.integers(len(layouts))]
    if joint_s is None:
        chosen = list(map(int,rng.choice(5,n,replace=False)))
    else:
        # Always visit the quarter circle and one random S. Other slots are optional.
        s_idx = int(rng.integers(3,5))
        extra = rng.choice([0,1,7-s_idx],n-2,replace=False)
        chosen = list(map(int,rng.permutation([2,s_idx,*extra])))
    # Two omega-shaped detours in separate open gaps. Each is tangent to
    # the incoming and outgoing straight at a shared intersection. The car
    # crosses its own previous path, never an occupied tunnel a second time.
    inner=int(rng.integers(1,n))
    second=int(rng.choice([j for j in range(n+1) if j!=inner]))
    loop_at={inner:0,second:1}
    radii=rng.uniform(2.15,2.42,2)
    bends=np.radians(rng.uniform(275.,310.,2))*rng.choice([-1,1],2)
    legs=radii*np.tan((2*math.pi-abs(bends))/2)
    loop_length=2*legs+radii*abs(bends)
    total=rng.uniform(45.5,46.9)*(N*DT/60.)
    remain=total-sum(lengths[i] for i in chosen)-sum(loop_length)
    # The two connectors to a crossing are counted independently.
    gaps=np.full(n+1,OPEN_RUN_M+.32)
    gaps[0],gaps[-1]=2.9,3.2
    for i in loop_at:
        gaps[i]=7.55 if 0<i<n else 6.6
    if gaps.sum()>remain:return
    gaps+=(remain-gaps.sum())*rng.dirichlet(np.full(n+1,3.5))
    loops=[]
    parts,headings,distances,spans,avoids = [],[],[],{},[]
    cursor,yaw,dist = np.zeros(2),0.,0.

    def add(length,turns):
        nonlocal cursor,yaw,dist
        xy,a = _piece(cursor,yaw,length,turns,corner_radius=corner_radius)
        parts.append(xy[:-1])
        headings.append(a[:-1])
        distances.append(dist+np.arange(len(a)-1)*length/(len(a)-1))
        cursor,yaw,dist = xy[-1],a[-1],dist+length
        return xy

    def connect(length):
        add(.5,(0.,))
        angle=rng.uniform(-1.,1.)*min(1.35,(length-1.)*.31)
        add(length-1.,(angle,))
        add(.5,(0.,))

    for j,gap in enumerate(gaps):
        if j not in loop_at:
            connect(gap)
        else:
            idx=loop_at[j]
            connect(gap/2)
            crossing=cursor.copy()
            start=dist
            add(legs[idx],(0.,))
            # The straight continuation intersects the blocking solid. A
            # second solid sits inside the loop, away from the swept body.
            goal=cursor+_bearing(yaw)*radii[idx]*rng.uniform(1.10,1.23)
            center=cursor+_bearing(yaw+math.copysign(math.pi/2,bends[idx]))*radii[idx]
            avoids.append((dist,goal,yaw,1+idx,center))
            add(radii[idx]*abs(bends[idx]),(bends[idx],))
            add(legs[idx],(0.,))
            assert np.linalg.norm(cursor-crossing)<1.e-7
            loops.append((start,dist,float(bends[idx])))
            connect(gap/2)
        if j<n:
            k=chosen[j]
            spans[k]=add(lengths[k],angles[k])
    raw = np.vstack([*parts,cursor])
    headings = np.concatenate([*headings,[yaw]])
    along = np.concatenate([*distances,[dist]])
    # These crossings occur at different times. The complete swept path is
    # checked against every solid and wall during placement below.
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
    for d,pt,a,k,center in avoids:
        solid[k+7] = Box(*(center@rot+shift),*SOLID_SIZES[k+7],0.,a+phi)
        solid[k] = Box(*(pt@rot+shift),*SOLID_SIZES[k],0.,a+phi)
        detours.append((int(np.argmin(abs(clock-d))),k))
    loop_frames=tuple((int(np.argmin(abs(clock-lo))),int(np.argmin(abs(clock-hi))),turn)
                      for lo,hi,turn in loops)
    modes = tuple('through' if i in chosen else 'bypass' for i in range(len(KINDS)))
    return xy,yaw,speed,rate,portals,solid,detours,modes,lengths,angles,loop_frames



def _placement(rng,plan,*,corner_radius=CORNER_RADIUS_M):
    xy,yaw,speed,rate,portals,solids,detours,modes,lengths,angles,loop_frames = plan
    occupied = []
    tunnel_boxes = []

    def fits(boxes, *, tunnel=False):
        for b in boxes:
            if max(abs(b.x)+b.width/2,abs(b.y)+b.length/2)>HALF-.5: return False
            if any(footprint_gap(b,q)<SPACING_M for q in occupied): return False
            gap=TUNNEL_GAP_M if tunnel else SPACING_M
            if any(footprint_gap(b,q)<gap for q in tunnel_boxes): return False
        return True

    def roofs(t):
        return [b.bounds() for b in t.components() if b.base_z>CAR_ROOF_Z_M]

    for t in portals:
        if t is None: continue
        boxes=roofs(t)
        if not fits(boxes,tunnel=True): return
        tunnel_boxes.extend(boxes)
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
            else: pt,a=rng.uniform(-HALF+5.,HALF-5.,2),rng.uniform(-np.pi,np.pi)
            path,_=_piece(np.zeros(2),a,lengths[k],angles[k],corner_radius=corner_radius)
            path += pt-path[len(path)//2]
            t=_tunnel(path,k,lengths,angles)
            boxes=roofs(t)
            if not fits(boxes,tunnel=True): continue
            if any(ground_route_clearance(b,*xy.T)<.16 for b in t.centers): continue
            portals[k]=t
            tunnel_boxes.extend(boxes)
            break
        else: return

    for k,size in enumerate(SOLID_SIZES):
        if solids[k] is not None: continue
        for attempt in range(100):
            if k<8 and attempt<50: pos,ang=near_route(2.,5.8)
            else: pos,ang=rng.uniform(-HALF+2.,HALF-2.,2),rng.uniform(-np.pi,np.pi)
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
    for prev,nxt in zip(entry,entry[1:]):
        first_free, next_entry = prev[1]+1, nxt[0]
        if (next_entry-first_free)*DT < OPEN_TIME_S: return
        if np.linalg.norm(np.diff(xy[first_free:next_entry+1],axis=0),axis=1).sum()<OPEN_RUN_M: return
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
    return MixedRoute(xy,yaw,speed,rate,minimum,tuple(solids),tuple(portals),modes,tuple(detours),loop_frames)


def new_mixed_route(rng, *, corner_radius=CORNER_RADIUS_M, joint=False):
    if not CORNER_RADIUS_M <= corner_radius <= min(CORNER_LENGTHS_M)*2/math.pi:
        raise ValueError("Radius outside the safe range for 6 m corners")
    if joint and corner_radius not in JOINT_S_TURNS:
        raise ValueError("Unknown joint curriculum level")
    joint_s = JOINT_S_TURNS[corner_radius] if joint else None
    n=int(rng.integers(2,5))
    for _ in range(500):
        plan=_plan(rng,n,corner_radius=corner_radius,joint_s=joint_s)
        if plan is not None:
            r=_placement(rng,plan,corner_radius=corner_radius)
            if r is not None: return r
    raise RuntimeError('Unable to sample a safe mixed RGB route')

