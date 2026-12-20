"""Compose two checked four-lane worlds into one SB3 optimizer-facing interface."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

class EightLaneVec(VecEnv):
    render_mode=None
    def __init__(self,left,right):
        if any(e.num_envs!=4 for e in (left,right)) or left.observation_space!=right.observation_space or left.action_space!=right.action_space:
            raise ValueError('Expect two matching four-lane RGB environments')
        self.groups=(left,right);self.pending=None;self.initialized=False
        self.failed=False;self.closed=False
        self.pool=ThreadPoolExecutor(max_workers=2,thread_name_prefix='ue-world')
        self.latch=Lock()
        super().__init__(8,left.observation_space,left.action_space)

    def _join(self,fn):
        jobs=[self.pool.submit(fn,g) for g in self.groups]
        values=[None,None];fail=None
        for i,job in enumerate(jobs):
            try:values[i]=job.result()
            except Exception as e:
                if fail is None:fail=e
        if fail is not None:
            self.failed=True
            raise RuntimeError('Eight-lane sample aborted; a peer world may have advanced') from fail
        return values

    def reset(self):
        with self.latch:
            if self.pending is not None or self.failed or self.closed:
                raise RuntimeError('Eight-lane environment not resettable')
            for i,e in enumerate(self.groups):
                e._seeds=list(self._seeds[i*4:(i+1)*4])
                e._options=list(self._options[i*4:(i+1)*4])
            obs=self._join(lambda e:e.reset())
            self.reset_infos=[v for e in self.groups for v in e.reset_infos]
            self.initialized=True
            self._reset_seeds();self._reset_options()
            return np.concatenate(obs,axis=0)

    def step_async(self,actions):
        with self.latch:
            if self.pending is not None or not self.initialized or self.failed or self.closed:
                raise RuntimeError('Eight-lane environment not ready')
            a=np.asarray(actions,dtype=np.float32)
            if a.shape!=(8,4) or not np.isfinite(a).all():
                raise ValueError('Invalid eight-lane actions')
            self.pending=np.clip(a,-1.,1.).copy()

    def step_wait(self):
        with self.latch:
            if self.pending is None or self.failed or self.closed:
                raise RuntimeError('No pending eight-lane actions')
            a=self.pending;self.pending=None
            by_env={id(e):a[4*i:4*i+4] for i,e in enumerate(self.groups)}
            results=self._join(lambda e:e.step(by_env[id(e)]))
            self.reset_infos=[v for e in self.groups for v in e.reset_infos]
            return tuple(np.concatenate([x[j] for x in results],axis=0) for j in range(3)) + ([z for x in results for z in x[3]],)

    def close(self):
        with self.latch:
            if self.closed:return
            self.closed=True;self.pending=None
            try:self._join(lambda e:e.close())
            finally:self.pool.shutdown(wait=True,cancel_futures=False)

    def get_attr(self,attr_name,indices=None):
        jj=self._get_indices(indices)
        if attr_name=='render_mode':return [None for _ in jj]
        raise AttributeError(attr_name)
    def set_attr(self,attr_name,value,indices=None):raise AttributeError(attr_name)
    def env_method(self,method_name,*args,indices=None,**kwargs):raise AttributeError(method_name)
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
