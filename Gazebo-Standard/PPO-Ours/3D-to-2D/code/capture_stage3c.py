"""Record unannotated, policy-input RGB and ground truth for the first 3C passage."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from corridors import STAGE_3C_RGB
from mixed_course import config
from run_ground import GroundVehicleTracking, RecurrentPPO, torch
from scene import DT
from preview_stage3c import box


def export(env, model, seed, dest):
    obs,info=env.reset(seed=seed)
    r=env.route
    timing=[]
    for idx,t in enumerate(r.tunnels):
        frames=np.flatnonzero(t.membership(r.xy))
        table=dict(slot=idx,kind=t.kind,mode=r.tunnel_modes[idx],length=t.width,
                   turns=np.degrees(t.turns).tolist(),line=t.line.tolist(),
                   geometry=[box(b) for b in t.components()])
        if len(frames):
            table.update(entry=int(frames[0]),exit=int(frames[-1]+1))
        timing.append(table)
    first=min((v for v in timing if 'entry' in v),key=lambda v:v['entry'])
    start=first['entry']
    end=first['exit']
    lo,hi=max(0,start-45),min(env.duration-1,end+55)
    assert np.array_equal(np.flatnonzero(env.portal_ids==first['slot']),np.arange(start,end))
    output=dest/str(seed)
    output.mkdir()
    layout=dict(stage=STAGE_3C_RGB,seed=seed,dt=DT,arena=env.arena_size,xy=r.xy.tolist(),
                yaw=r.yaw.tolist(),solids=[box(s) for s in r.solids],detours=r.detours,
                loops=r.loops,portals=timing,minimum_clearance_m=r.minimum_clearance,
                frames=[lo,hi],first=first['slot'],geometry=config())
    (output/'layout.json').write_text(json.dumps(layout,default=float))
    flags=np.ones(1,dtype=bool)
    state=None
    rows=[]
    for k in range(hi+1):
        assert obs.shape==(3,144,256) and obs.dtype==np.uint8
        rgb=obs.transpose(1,2,0)
        assert np.array_equal(rgb,env.front_frame)
        if k>=lo:
            assert np.isclose(info['time'],k*DT)
            f=output/f'{k:04d}.png'
            Image.fromarray(rgb).save(f,compress_level=3)
            assert np.array_equal(np.asarray(Image.open(f)),rgb)
            row=dict(frame=k,sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                     **{key:info[key] for key in 'time image_stamp_ns target_x target_y target_yaw target_in_tunnel portal_id x y z yaw visible_los tracked_los reward_in_fov clear_los distance'.split()})
            rows.append(row)
        action,state=model.predict(obs,state=state,episode_start=flags,deterministic=True)
        flags[:]=False
        if k==hi:break
        obs,_,terminated,truncated,info=env.step(action)
        if terminated or truncated:
            raise RuntimeError((seed,k,info))
    assert len(rows)==hi-lo+1 and len({x['image_stamp_ns'] for x in rows})==len(rows)
    with (output/'frames.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-framerate',str(round(1/DT)),
                    '-start_number',str(lo),'-i',str(output/'%04d.png'),'-frames:v',str(len(rows)),
                    '-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','12','-movflags',
                    '+faststart',str(output/'rgb.mp4')],check=True)
    print('Verified',seed,start,end,first['turns'],len(rows),'frames',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True)
    args=parser.parse_args()
    dest=args.output
    dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=RecurrentPPO.load(args.model,device='cpu')
    print('model',args.model,hashlib.sha256(args.model.read_bytes()).hexdigest(),flush=True)
    env=GroundVehicleTracking(dest/f'sim-{args.seed}',stage=STAGE_3C_RGB,record=False)
    try:
        assert model.observation_space==env.observation_space and model.action_space==env.action_space
        export(env, model, args.seed, dest)
    finally:
        env.close()


if __name__=='__main__':main()
