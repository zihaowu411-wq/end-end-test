from clearance_b import b_objective, safety_factor
"""Native four-lane preflight harness, never updates policy weights."""
import numpy as np
from batched_vec import Boundary
from environments.stage_b_score import StageBScore
from simulation.frame_fence import FrameFence

def chw(frame,now):
    if frame.image_stamp_ns!=now or frame.state_stamp_ns!=now:
        raise RuntimeError('Pose/image boundary mismatch')
    return np.moveaxis(frame.rgb,-1,0).copy()

class InboxAll:
    def __init__(self,rigs):self.rigs=rigs
    def wait(self,t,timeout):
        import time
        deadline=time.monotonic()+timeout
        packets=[x.frames.wait(t,max(.003,deadline-time.monotonic())) for x in self.rigs]
        assert all(int(x['time_stamp'])==t for x in packets)
        return {'time_stamp':t,'packets':packets}

class SharedNative:
    def __init__(self,world,rigs,seed=17):
        assert len(rigs)==8
        self.world=world;self.rigs=rigs;self.seed=seed
        self.fence=FrameFence(timeout_s=15)
        self.inbox=InboxAll(rigs)
        self.initial=False
        self.rig_ids=[]
    def _prepare(self,i,rng):
        b=self.rigs[i]
        keys=sorted(b.tracks)
        key=keys[0] if rng is None else keys[int(rng.integers(len(keys)))]
        self.rig_ids[i]=key
        b.track=b.tracks[key]
        b.p=b.track.ref_follower(0);b.q=b.track.target(0);b.step_number=0
        b._set_poses(b.p,b.q)
    def _packet(self,i,z,old):
        b=self.rigs[i]
        return b._packet(z['packets'][i],b.p,b.q,*old)
    def _initial_obs(self,i,z,now):
        b=self.rigs[i]
        f=self._packet(i,z,(b.p,b.q));g=f.geometry
        if f.route_complete or g.collision or g.horizontal_out or g.too_high or g.too_low or not g.line_clear:
            raise RuntimeError(f'reset pose invalid in surveyed route {self.rig_ids[i]}')
        return chw(f,now)
    def reset(self,seeds,options):
        if any(x for x in options):
            raise ValueError('Only the preflight training candidate pools are permitted')
        self.active=list(range(4));self.spare=list(range(4,8));self.needs=set()
        self.rig_ids=['']*8
        self.rng=[np.random.default_rng(self.seed if x is None else x) for x in seeds]
        self.score=[StageBScore() for _ in range(4)]
        for j in range(4):
            self._prepare(self.active[j],self.rng[j]);self._prepare(self.spare[j],self.rng[j])
        self.fence.advance(self.world,self.inbox);z=self.fence.advance(self.world,self.inbox)
        now=int(z['time_stamp'])
        obs=[self._initial_obs(i,z,now) for i in self.active]
        for i in self.spare:self._initial_obs(i,z,now)
        self.initial=True
        return now,np.stack(obs)
    def step(self,actions):
        if not self.initial:raise RuntimeError('reset missing')
        for j in sorted(self.needs):self._prepare(self.spare[j],self.rng[j])
        self.needs.clear()
        old={}
        for j,i in enumerate(self.active):
            b=self.rigs[i];old[i]=(b.p,b.q)
            b.step_number+=1
            b.p=b.p.advance(tuple(float(a) for a in actions[j]));b.q=b.track.target(b.step_number)
            b._set_poses(b.p,b.q)
        z=self.fence.advance(self.world,self.inbox);now=int(z['time_stamp'])
        obs=[];reward=[];done=[];meta=[];resets={}
        for j,i in enumerate(self.active):
            f=self._packet(i,z,old[i])
            score=self.score[j]
            value=score.step(f.observer,f.target,f.geometry,route_complete=f.route_complete)
            measured = None
            rewarded = value.reward
            if value.visible and value.reward >= 0.:
                measured = self.rigs[i].clearance_field.clearance(f.observer)
                rewarded = b_objective(base_reward=value.reward, visible=True, failed=False, clearance_m=measured)
                assert 0. <= rewarded <= value.reward
            obs.append(chw(f,now));reward.append(rewarded);done.append(value.terminated)
            info=dict(episode_steps=score.steps,episode_effective_frames=score.effective_steps,episode_etr=score.etr)
            if measured is not None:
                info.update(preflight_clearance_m=measured,preflight_factor=safety_factor(measured))
            if value.terminated:
                n=self.spare[j]
                resets[j]=(now,self._initial_obs(n,z,now))
                info.update(episode_success=score.success,termination_reasons=score.reasons,completed_route=self.rig_ids[i])
                self.active[j],self.spare[j]=n,i
                self.needs.add(j);self.score[j]=StageBScore()
            meta.append(info)
        return Boundary(now,np.stack(obs),np.asarray(reward,dtype=np.float32),np.asarray(done,dtype=bool),np.zeros(4,bool),tuple(meta),resets)
    def close(self):
        self.initial=False
        for b in self.rigs:b.close()
