import copy,json,math,time,subprocess,sys
from pathlib import Path
import numpy as np
import torch
from projectairsim import ProjectAirSimClient,World,Drone
from projectairsim.types import Pose as S
from simulation.scene import write_scene,CAMERA_ID
from simulation.preflight import FrameSync
from simulation.frame_fence import FrameFence
from environments.live_b_backend import BTrack
from open_pilot_backend_1 import OpenPilotBackend
from dataclasses import dataclass
from PIL import Image

@dataclass(frozen=True)
class OpenTrack(BTrack):
    terrain_datum_m: float
from overlap_survey import OverlapSurvey
from geometry.local_broadphase import Cube,LocalGeometry
from sb3_contrib import RecurrentPPO
from recurrent_visual import StageBPPOPlan
from batched_vec import BatchedBVec
from real_shared_transport_clearance_1 import SharedNative
from clearance_b import ClearanceField

from contextlib import ExitStack
from combine_worlds import EightLaneVec

def create_group(world_i,outdir,stack):
    r=Path('reports'); assert world_i in (0,1)
    ports=(8989+2*world_i,8990+2*world_i)
    root=outdir/str(world_i);root.mkdir()
    import hashlib
    ledger=r/'cityenviron-b-open-pilot-candidate-ledger-1'/'manifest.json'
    assert hashlib.sha256(ledger.read_bytes()).hexdigest()==ledger.with_suffix('.sha256').read_text().split()[0]
    qualified=json.loads(ledger.read_text())
    assert len(qualified['groups']['train'])==128
    scout=json.loads((r/'cityenviron-b-geographic-scout-1'/'summary.json').read_text())
    gs={x['tile']:x for x in scout['tiles']}
    tiles=tuple(qualified['train_tiles'])
    assert len(set(tiles))==8
    tracks={t:{} for t in tiles}
    for entry in qualified['groups']['train']:
        a=entry['candidate']; o=BTrack.from_draft(a)
        assert a['terrain_datum_m']==o.up-3.45 or abs(a['terrain_datum_m']-(o.up-3.45))<1e-8
        tracks[entry['tile']][a['id']]=OpenTrack(**vars(o),terrain_datum_m=a['terrain_datum_m'])
    assert all(len(v)>=2 for v in tracks.values())
    voxels={};fields={}
    survey_dir=r/'cityenviron-b-extended-clearance-survey-1'
    survey=json.loads((survey_dir/'report.json').read_text())
    assert survey['complete'] and len(survey['cubes'])==176
    for t in tiles:
     cubes=[]
     for x in survey['cubes']:
      if x['tile']!=t:continue
      with np.load(survey_dir/x['name'],allow_pickle=False) as f:
       cubes.append(Cube(tuple(map(float,f['center_eun'])),float(f['res_m'][0]),f['occ']))
     assert len(cubes)==16
     voxels[t]=OverlapSurvey(cubes)
     fields[t]=ClearanceField(cubes)
    def route0(t):return tracks[t][min(tracks[t])]
    one=route0(tiles[0])
    fn=write_scene(root,one.ref_follower(0),one.target(0),frame_fence=FrameFence())
    cfgpath=root/fn;cfg=json.loads(cfgpath.read_text());templates=cfg['actors'];cfg['actors']=[]
    target=root/'target.jsonc';qcfg=json.loads(target.read_text());del qcfg['links'][0]['visual'];target.write_text(json.dumps(qcfg))
    for i,t in enumerate(tiles):
     b=route0(t)
     for j,p in enumerate((b.ref_follower(0),b.target(0))):
      g=copy.deepcopy(templates[j]);g['name']=('Pursuer' if j==0 else 'Target')+str(i)
      g['origin']={'xyz':f'{p.north} {p.east} {-p.up}','rpy-deg':f'0 0 {math.degrees(p.yaw)}'}
      cfg['actors'].append(g)
    cfgpath.write_text(json.dumps(cfg))
    ids=set()
    for file in ('/proc/net/tcp','/proc/net/tcp6'):
     for line in Path(file).read_text().splitlines()[1:]:
      cols=line.split();addr,port=cols[1].split(':');port=int(port,16)
      if port in ports and cols[3]=='0A':
       assert addr=='0100007F';ids.add(port)
    assert ids==set(ports)
    client=ProjectAirSimClient(address='127.0.0.1',port_topics=ports[0],port_services=ports[1])
    asset=(r/'cityenviron-x3-glb-probe-2'/'x3-red.glb').read_bytes()
    client.connect();stack.callback(client.disconnect);world=World(client,fn,delay_after_load_sec=2,sim_config_path=str(root));world.pause()
    rigs=[]
    for i,t in enumerate(tiles):
     p=Drone(client,world,f'Pursuer{i}');q=Drone(client,world,f'Target{i}')
     fs=FrameSync();client.subscribe(p.sensors[CAMERA_ID]['scene_camera'],fs.callback)
     name=f'ActualBProbeX3_{i}'
     assert world.spawn_object_from_file(name,'gltf',asset,True,S(route0(t).target(0).sdk()),[1.]*3,False)==name
     n,e=gs[t]['center_ne']
     rigs.append(OpenPilotBackend(world,p,q,name,fs,tracks[t],voxels[t],(n-13.5,n+13.5,e-13.5,e+13.5)))
     rigs[-1].clearance_field=fields[t]
    runtime=SharedNative(world,rigs)
    env=BatchedBVec(4,runtime)
    return env,runtime,rigs,world
