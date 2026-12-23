"""Inference/transport validation adapter. No training entry point."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

RGB=(3,144,256)
DT_NS=50_000_000

@dataclass(frozen=True)
class Boundary:
    stamp_ns:int
    terminal_or_active:np.ndarray
    rewards:np.ndarray
    terminated:np.ndarray
    truncated:np.ndarray
    infos:tuple
    resets:dict

class Transport(Protocol):
    def reset(self,seeds,options): ...
    def step(self,actions)->Boundary: ...
    def close(self): ...

class BatchedBVec(VecEnv):
    """Expose only RGB to actor and critic; validate terminal/reset atomically."""
    render_mode=None
    def __init__(self,n,transport:Transport):
        self.transport=transport
        self.pending=None
        self.previous=None
        self.failed=False
        self.closed=False
        super().__init__(n,spaces.Box(0,255,RGB,dtype=np.uint8),
                         spaces.Box(-1.,1.,(4,),dtype=np.float32))

    @staticmethod
    def image(x,shape):
        if not isinstance(x,np.ndarray) or x.shape!=shape or x.dtype!=np.uint8:
            raise TypeError("Expected original CHW RGB8 observation")
        return np.ascontiguousarray(x).copy()

    def reset(self):
        if self.pending is not None or self.closed or self.failed:
            raise RuntimeError("VecEnv not resettable")
        try:
            stamp,obs=self.transport.reset(tuple(self._seeds),tuple(self._options))
            if type(stamp) is not int or stamp<0: raise ValueError("Invalid reset clock")
            out=self.image(obs,(self.num_envs,*RGB))
            self.previous=stamp
            self.reset_infos=[{} for _ in range(self.num_envs)]
            self._reset_seeds()
            self._reset_options()
            return out
        except Exception:
            self.failed=True
            raise

    def step_async(self,actions):
        if self.pending is not None or self.previous is None or self.failed or self.closed:
            raise RuntimeError("VecEnv not ready for a control packet")
        a=np.asarray(actions,dtype=np.float32)
        if a.shape!=(self.num_envs,4) or not np.isfinite(a).all():
            raise ValueError("Malformed action batch")
        self.pending=np.clip(a,-1.,1.).copy()

    def step_wait(self):
        if self.pending is None or self.failed or self.closed:raise RuntimeError("No pending step")
        a=self.pending
        self.pending=None
        try:
            o=self.transport.step(a)
            if type(o.stamp_ns) is not int or o.stamp_ns!=self.previous+DT_NS:
                raise RuntimeError("Stale or skipped shared world boundary")
            obs=self.image(o.terminal_or_active,(self.num_envs,*RGB))
            r=np.asarray(o.rewards,dtype=np.float32)
            term=np.asarray(o.terminated); trunc=np.asarray(o.truncated)
            n=self.num_envs
            if r.shape!=(n,) or not np.isfinite(r).all() or term.shape!=(n,) or trunc.shape!=(n,) or term.dtype!=np.bool_ or trunc.dtype!=np.bool_:
                raise ValueError("Malformed score or episode status")
            if len(o.infos)!=n:raise ValueError("Missing per-lane metadata")
            done=term|trunc
            if set(o.resets)!=set(np.flatnonzero(done)):
                raise RuntimeError("Exactly one reset frame per completed slot is required")
            infos=[]
            for i,m in enumerate(o.infos):
                if {'terminal_observation','TimeLimit.truncated'}&m.keys():
                    raise ValueError("Lifecycle metadata must be produced here")
                one=dict(m)
                one['TimeLimit.truncated']=bool(trunc[i] and not term[i])
                if done[i]:
                    one['terminal_observation']=obs[i].copy()
                    next_stamp,next_rgb=o.resets[i]
                    if type(next_stamp) is not int or next_stamp!=o.stamp_ns:
                        raise RuntimeError("Reset observation is from a different boundary")
                    obs[i]=self.image(next_rgb,RGB)
                    self.reset_infos[i]={}
                infos.append(one)
            self.previous=o.stamp_ns
            return obs,r.copy(),done.copy(),infos
        except Exception:
            self.failed=True
            raise

    def close(self):
        if not self.closed:
            self.closed=True
            self.transport.close()
    def get_attr(self,attr_name,indices=None):
        if attr_name=='render_mode':return [None for _ in self._get_indices(indices)]
        raise AttributeError(attr_name)
    def set_attr(self,attr_name,value,indices=None):raise AttributeError(attr_name)
    def env_method(self,method_name,*args,indices=None,**kwargs):raise AttributeError(method_name)
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
