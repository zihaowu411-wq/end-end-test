"""RGB-only curriculum. Run one explicitly selected stage, preserving legacy checkpoints."""
import argparse
from collections import deque
from functools import partial
import json,os,time
from pathlib import Path
import numpy as np
from run_ground import (torch, RecurrentPPO, create_environment, SubprocVecEnv,
                        GroundVehicleTracking, evaluate_model)
from stable_baselines3.common.callbacks import BaseCallback
from corridors import STAGES, REAR_STAGE, OPEN_REAR_STAGE, REAR_STAGES, altitude_for, opening_for
from ground_tracking_env import (MAX_YAW_RATE, REAR_DRONE_SPEED_MPS, ROOF_BACK_M, optical_lead_m,
                                 DISTANCE_WEIGHT, CENTER_WEIGHT, HEADING_WEIGHT, DISTANCE_SCALE_M,
                                 SMOOTH_WEIGHT, VALID_WEIGHT, LOST_PENALTY, FAILURE_REWARD)
from course_sight import TRACK_RADIUS_M, RANGE_METRIC
from corridors import (SECONDS, REAR_SPEED_FACTOR, PROJECTED_TUNNELS, STAGE_3B_RGB, STAGE_3C_RGB,
                       ARC_ANGLE_RAD, ARC_SECTIONS, ARC_JOINT_M)
from run_ground import new_model

UPDATES={OPEN_REAR_STAGE:256,**dict.fromkeys(PROJECTED_TUNNELS,256),'2R':256,'2N':256,REAR_STAGE:256,'3A':192,'3B':256,'3C':320,STAGE_3C_RGB:512}
ENV_COUNT=8
N_STEPS=256
CNN_LR=1e-5
POLICY_LR=3e-5
BATCH=256
TRACK_MIN=.99
OUT_VIS_MIN=.96

def split_adam(model):
    # Use two rates on each optimizer step, keeping original group ordering and
    # Adam buffers for SB3 serialization and for future curriculum stages.
    opt=model.policy.optimizer
    assert isinstance(opt,torch.optim.Adam) and len(opt.param_groups)==1
    group=opt.param_groups[0]
    original=group['params']
    enc={id(p) for p in model.policy.features_extractor.parameters()}
    body=[p for p in original if id(p) not in enc]
    vision=[p for p in original if id(p) in enc]
    assert body and len(vision)==len(enc) and all(p.requires_grad for p in original)
    def before(opt,args,kwargs):
        assert len(opt.param_groups)==1 and abs(group['lr']-POLICY_LR)<1e-11
        group['params']=body
        opt.param_groups.append(dict(group,params=vision,lr=CNN_LR))
    def after(opt,args,kwargs):
        opt.param_groups.pop()
        group['params']=original
    opt.register_step_pre_hook(before)
    opt.register_step_post_hook(after)
    print('Adam CNN',sum(p.numel() for p in vision),CNN_LR,'other',sum(p.numel() for p in body),POLICY_LR,flush=True)

class Progress(BaseCallback):
    def __init__(self,path):
        super().__init__()
        self.path=path
        self.last=deque(maxlen=40)
        self.lst=np.zeros((ENV_COUNT,7))
        self.seen=0

    def _on_training_start(self):
        self.begin=time.monotonic()
        self.zero=self.model.num_timesteps

    def _on_step(self):
        for k,(row,done) in enumerate(zip(self.locals['infos'],self.locals['dones'])):
            clear=row['clear_los']
            self.lst[k]+=(clear,row['visible_los'],row['tracked_los'],row['valid'],not clear,
                          row['delta_v_mps']*(not clear),row['geometric_reward_active'])
            if done:
                o,v,g,valid,occ,change,geo=self.lst[k]
                complete=not row['failed'] and row['episode']['l']==row['episode_duration_steps']
                self.last.append((float(complete),v,g,valid/row['episode_duration_steps'],
                                  float(complete and o>0 and g/o>=TRACK_MIN and v/o>=OUT_VIS_MIN),
                                  occ,change,geo,o))
                self.seen+=1
                self.lst[k]=0
        return True

    def checkpoint(self):
        added=self.model.num_timesteps-self.zero
        if not added:return
        n=added//(ENV_COUNT*N_STEPS)
        name=self.path/f'update-{n:04}.zip'
        tmp=self.path/'saving.zip'
        self.model.save(tmp)
        os.replace(tmp,name)
        rec=dict(update=n,added=added,episodes=self.seen,fps=round(added/(time.monotonic()-self.begin),1))
        if self.last:
            c,v,t,g,p,occ,d,geo,o=np.mean(self.last,axis=0)
            rec.update(complete=c,visibility=v/o if o else None,tracking=t/o if o else None,legacy_valid=g,passed=p,
                       occ_delta=d/occ if occ else None,geometry_steps=geo)
        with (self.path/'progress.jsonl').open('a') as f:
            print(json.dumps(rec),file=f)
        print('COURSE',json.dumps(rec),flush=True)

    def _on_rollout_start(self):self.checkpoint()
    def _on_training_end(self):self.checkpoint()

def init_rear_from_xy(path, env, seed, device):
    # Explicit warm start. Preserve the RGB/LSTM representation and old horizontal
    # outputs. The extra yaw mean starts at zero; use the new model's log_std
    # for yaw exploration. A changed action space requires a new rollout buffer.
    old = RecurrentPPO.load(path, device='cpu')
    if (old.action_space.shape != (2,) or env.action_space.shape != (3,)
            or old.observation_space != env.observation_space):
        raise ValueError('Expected a 2-output ground policy and a matching 3-output RGB environment')
    model = new_model(env, seed, device, N_STEPS, POLICY_LR, BATCH)
    src = old.policy.state_dict()
    dst = model.policy.state_dict()
    if src.keys() != dst.keys():
        raise ValueError('Network architecture mismatch')
    with torch.no_grad():
        for name, param in dst.items():
            previous = src[name]
            if name in ('action_net.weight','action_net.bias','log_std'):
                if param.shape[1:] != previous.shape[1:] or previous.shape[0] != 2 or param.shape[0] != 3:
                    raise ValueError('Unexpected action head: '+name)
                param[:2].copy_(previous)
                if name != 'log_std':
                    param[2].zero_()
            elif param.shape == previous.shape:
                param.copy_(previous)
            else:
                raise ValueError('Unexpected tensor shape: '+name)
    model.policy.load_state_dict(dst, strict=True)
    print('Initialized from RGB XY checkpoint',path,'with fresh Adam and a new yaw output',flush=True)
    return model


def radius_environment(directory, stage, *, joint=False):
    """Train on easier 90-degree curves, with no changes to the evaluation sampler."""
    import gymnasium as gym
    from mixed_course import scheduled_radius, new_mixed_route
    if stage != STAGE_3C_RGB:
        raise ValueError("The radius curriculum is only defined for 3C-rgb")

    class ScheduledCorners(gym.Wrapper):
        def __init__(self, base):
            super().__init__(base)
            self.steps = 0

        def reset(self, **kwargs):
            radius = scheduled_radius(self.steps)
            self.unwrapped.sampler = lambda stage, rng: new_mixed_route(rng, corner_radius=radius, joint=joint)
            result = self.env.reset(**kwargs)
            route = self.unwrapped.route
            portal = route.tunnels[2]
            hit = np.flatnonzero(portal.membership(route.xy))
            record = dict(start=self.steps, radius_m=radius,
                          turn_deg=float(np.degrees(portal.turns[0])),
                          through=bool(len(hit)), length_m=float(portal.width),
                          enter=int(hit[0]) if len(hit) else None,
                          exit=int(hit[-1]+1) if len(hit) else None,
                          clearance_m=float(route.minimum_clearance))
            record["crossings"] = []
            for idx,t in enumerate(route.tunnels):
                frames = np.flatnonzero(t.membership(route.xy))
                if len(frames):
                    record["crossings"].append(dict(slot=idx, kind=t.kind,
                        degrees=float(np.degrees(t.turns[0])), enter=int(frames[0]), exit=int(frames[-1]+1)))
            if joint:
                assert len(hit) and abs(record["turn_deg"]) == 90.
                assert any(c["kind"] == "s" for c in record["crossings"])
            with (directory/'radius.jsonl').open('a') as log:
                print(json.dumps(record),file=log)
            return result

        def step(self, action):
            transition = self.env.step(action)
            self.steps += 1
            return transition

    return ScheduledCorners(create_environment(directory, stage))


def train(a):
    factory = create_environment
    if a.radius_curriculum or a.joint_curriculum:
        factory = partial(radius_environment, joint=a.joint_curriculum)
    env=SubprocVecEnv([partial(factory,a.output/f'sim-{i}',a.stage)
                        for i in range(ENV_COUNT)],start_method='spawn')
    try:
        if a.init_from_xy:
            m=init_rear_from_xy(a.model,env,a.seed,'cuda')
        else:
            m=RecurrentPPO.load(a.model,env=env,seed=a.seed,device='cuda',n_steps=N_STEPS,
                                learning_rate=POLICY_LR,batch_size=BATCH)
        assert m.device.type=='cuda' and m.n_epochs==5 and m.policy.share_features_extractor
        assert m.observation_space.shape==(3,144,256)
        assert m.action_space.shape==((3,) if a.stage in REAR_STAGES else (2,))
        split_adam(m)
        print('from',m.num_timesteps,'steps',m.device,m.observation_space,m.action_space,flush=True)
        m.learn(a.updates*N_STEPS*ENV_COUNT,reset_num_timesteps=False,callback=Progress(a.output))
        m.save(a.output/'final.zip')
    finally:env.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['train','evaluate'])
    parser.add_argument('--stage',choices=STAGES,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--episodes',type=int,default=1)
    parser.add_argument('--updates',type=int)
    parser.add_argument('--init-from-xy',action='store_true',
                        help='Warm start a rear-follow stage from a two-output ground policy (new Adam)')
    schedule=parser.add_mutually_exclusive_group()
    schedule.add_argument('--joint-curriculum',action='store_true',
                          help='3C training only: visit both a 90-degree bend and an S, with increasing difficulty')
    schedule.add_argument('--radius-curriculum',action='store_true',
                        help='3C training only: gradually tighten right-angle tunnels at resets')
    a=parser.parse_args()
    if (a.radius_curriculum or a.joint_curriculum) and (a.mode != 'train' or a.stage != STAGE_3C_RGB):
        parser.error('The corner curricula require train --stage 3C-rgb')
    if a.init_from_xy and (a.mode!='train' or a.stage not in REAR_STAGES):
        parser.error('--init-from-xy is only valid when training a rear-follow stage')
    if not a.model.is_file():parser.error('checkpoint missing')
    a.updates=a.updates or UPDATES[a.stage]
    a.output=a.output.resolve()
    a.output.mkdir(parents=True,exist_ok=False)
    config=dict(vars(a),altitude_m=altitude_for(a.stage),
                opening_m=opening_for(a.stage),
                policy_lr=POLICY_LR,cnn_lr=CNN_LR,batch=BATCH,envs=ENV_COUNT,n_steps=N_STEPS,
                track_min=TRACK_MIN,visibility_min=OUT_VIS_MIN,device='cuda' if a.mode=='train' else 'cpu')
    if a.stage in REAR_STAGES:
        config.update(action_order=['forward','left','yaw_rate'], yaw_rate_max_radps=MAX_YAW_RATE,
                      episode_seconds=SECONDS[a.stage], car_speed_factor=REAR_SPEED_FACTOR,
                      max_horizontal_mps=REAR_DRONE_SPEED_MPS, tracking_metric=RANGE_METRIC,
                      initial_offset_m=0., desired_range_m=optical_lead_m(altitude_for(a.stage))+ROOF_BACK_M,
                      range_tolerance_m=TRACK_RADIUS_M)
        reward=dict(smooth=SMOOTH_WEIGHT, valid=VALID_WEIGHT, distance_scale_m=DISTANCE_SCALE_M,
                    lost=-LOST_PENALTY, failure=FAILURE_REWARD)
        if a.stage == REAR_STAGE:
            reward.update(version="original_rear_and_view", visibility_point="roof",
                          error="max(rear_error_m,view_error_m)", tolerance_m=TRACK_RADIUS_M,
                          continuous_when_invisible=True, tunnel="max_optical_and_rear_inside_only",
                          tunnel_weights=[.6,.4], tunnel_scales_m=[.5,1.],
                          delta_velocity_max_penalty=.10, delta_velocity_scale_mps=.30)
        else:
            reward.update(version="stage1_heading_433", distance=DISTANCE_WEIGHT, center=CENTER_WEIGHT,
                          heading=HEADING_WEIGHT, heading_formula="(1+cos(target_yaw-yaw))/2",
                          delta_velocity_max_penalty=.10, delta_velocity_scale_mps=.30,
                          center_formula="max(0,1-hypot(camera_u,camera_v))", tunnel=None)
        if a.stage in PROJECTED_TUNNELS:
            config.update(tunnel_lengths_m=PROJECTED_TUNNELS[a.stage], tunnels_traversed=[1,2])
            if a.stage == STAGE_3C_RGB:
                from mixed_course import config as mixed_config
                config.update(mixed_config())
                if a.radius_curriculum or a.joint_curriculum:
                    from mixed_course import RADIUS_SCHEDULE, JOINT_S_TURNS
                    config.update(radius_schedule_steps_m=RADIUS_SCHEDULE,
                                  radius_switch="per_env_next_episode",
                                  evaluation_radius_m=RADIUS_SCHEDULE[-1][1])
                    if a.joint_curriculum:
                        config.update(required_crossings=["quarter_circle","s"],right_angle_probability=1.,
                                      s_half_turn_deg_by_radius=JOINT_S_TURNS,
                                      training_levels=[dict(start=start,radius_m=r,s_half_turn_deg=JOINT_S_TURNS[r])
                                                       for start,r in RADIUS_SCHEDULE])
                        config["bends_deg"]=[0,[30,60],[90,90],"scheduled","scheduled"]
            if a.stage == STAGE_3B_RGB:
                config.update(tunnel_kind='arc', tunnel_angle_rad=ARC_ANGLE_RAD,
                              tunnel_bends=['left','right'], sections_per_arc=ARC_SECTIONS,
                              joint_overlap_m=ARC_JOINT_M, solid_obstacles=7)
            reward.update(version="stage2a_heading_433", visibility_gate="body_in_fov_ignore_occlusion",
                          center_point="roof", valid_condition="in_fov_and_horizontal_range", tunnel=None)
        config.update(reward=reward)
    (a.output/'config.json').write_text(json.dumps(config,default=str,indent=2))
    torch.set_num_threads(2 if a.mode=='train' else 1)
    torch.set_num_interop_threads(1)
    if a.mode=='train':train(a)
    else:
        evaluate_model(a)
        from course_metrics import aggregate
        report=aggregate([a.output/'trace.csv'], a.stage)
        (a.output/'summary.json').write_text(json.dumps(report,indent=2))
        print('Line of sight metrics',report['summary'])
