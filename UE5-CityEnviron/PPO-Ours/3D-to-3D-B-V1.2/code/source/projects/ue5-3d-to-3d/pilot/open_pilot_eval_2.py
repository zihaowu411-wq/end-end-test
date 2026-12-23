"""Stage B RGB evaluation and separate deterministic reference preflight."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
from PIL import Image
from projectairsim import ProjectAirSimClient,World,Drone
from projectairsim.types import Pose as SDKPose
from environments.live_b_backend import BTrack
from environments.stage_b_score import StageBScore,project,HALF_HORIZONTAL_FOV
from open_pilot_backend_1 import OpenPilotBackend
from geometry.local_broadphase import Cube
from overlap_survey import OverlapSurvey
from clearance_b import ClearanceField
from real_shared_transport_clearance_1 import chw
from simulation.frame_fence import FrameFence
from simulation.scene import write_scene,CAMERA_ID
from simulation.preflight import FrameSync

@dataclass(frozen=True)
class EvalTrack(BTrack):
    terrain_datum_m:float

class Evaluator:
    def __init__(self,out,ports,ledger):
        self.out=out;self.out.mkdir(exist_ok=False);self.groups=ledger['groups'];self.cache={}
        self.root=Path('reports')
        self.dir=self.root/'cityenviron-b-extended-clearance-survey-1'
        self.info=json.loads((self.dir/'report.json').read_text())
        self.hashes=ledger['geometry_sha256']
        scout=json.loads((self.root/'cityenviron-b-geographic-scout-1'/'summary.json').read_text())
        self.centers={x['tile']:x['center_ne'] for x in scout['tiles']}
        self._validate_ports(ports)
        self.client=ProjectAirSimClient(address='127.0.0.1',port_topics=ports[0],port_services=ports[1])
        self.client.connect()
        try:
            initial=self._track(self.groups['model_screen'][0])
            cfg=write_scene(out,initial.ref_follower(0),initial.target(0),frame_fence=FrameFence())
            q=out/'target.jsonc';c=json.loads(q.read_text());del c['links'][0]['visual'];q.write_text(json.dumps(c))
            self.world=World(self.client,cfg,delay_after_load_sec=2,sim_config_path=str(out));self.world.pause()
            self.p=Drone(self.client,self.world,'Pursuer');self.q=Drone(self.client,self.world,'Target')
            self.frames=FrameSync();self.client.subscribe(self.p.sensors[CAMERA_ID]['scene_camera'],self.frames.callback)
            self.visual='OpenPilotEvalRedX3'
            bs=(self.root/'cityenviron-x3-glb-probe-2'/'x3-red.glb').read_bytes()
            assert self.world.spawn_object_from_file(self.visual,'gltf',bs,True,SDKPose(initial.target(0).sdk()),[1.]*3,False)==self.visual
        except BaseException:
            self.client.disconnect()
            raise

    @staticmethod
    def _validate_ports(ports):
        got=set()
        for f in ('/proc/net/tcp','/proc/net/tcp6'):
            for line in Path(f).read_text().splitlines()[1:]:
                c=line.split()
                address,p=c[1].split(':');p=int(p,16)
                if c[3]=='0A' and p in ports:
                    assert address=='0100007F'
                    got.add(p)
        assert got==set(ports)

    @staticmethod
    def _track(entry):
        row=entry['candidate']; t=BTrack.from_draft({**row,'region':'train'})
        assert abs(t.up-row['terrain_datum_m']-3.45)<1e-8
        return EvalTrack(**vars(t),terrain_datum_m=row['terrain_datum_m'])

    def _geometry(self,tile):
        if tile not in self.cache:
            cubes=[]
            for row in self.info['cubes']:
                if row['tile']!=tile:continue
                p=self.dir/row['name']; assert hashlib.sha256(p.read_bytes()).hexdigest()==self.hashes[row['name']]
                with np.load(p,allow_pickle=False) as z:
                    cubes.append(Cube(tuple(map(float,z['center_eun'])),float(z['res_m'][0]),z['occ']))
            assert len(cubes)==16
            self.cache[tile]=OverlapSurvey(cubes),ClearanceField(cubes)
        return self.cache[tile]

    def run_episode(self,entry,model=None,capture_dir=None):
        row=entry['candidate']; tr=self._track(entry);tile=row['tile'];n,e=self.centers[tile];geom,field=self._geometry(tile)
        b=OpenPilotBackend(self.world,self.p,self.q,self.visual,self.frames,{row['id']:tr},geom,(n-13.5,n+13.5,e-13.5,e+13.5))
        f=b.reset(seed=row['scene_seed'],route_id=row['id'])
        assert f.geometry.line_clear and not any((f.geometry.collision,f.geometry.horizontal_out,f.geometry.too_high,f.geometry.too_low))
        obs=chw(f,f.state_stamp_ns)
        state=None;start=np.ones(1,bool);score=StageBScore();clearances=[];errors=[];vertical_errors=[];distance_errors=[];latencies=[];visible_steps=0;distmiss=verticalmiss=horizmiss=0
        while not score.terminated:
            action=tr.reference_command(score.steps) if model is None else None
            if model is not None:
                import time
                t0=time.perf_counter()
                action,state=model.predict(obs,state=state,episode_start=start,deterministic=True)
                latencies.append((time.perf_counter()-t0)*1000.)
                start[:]=False
            u=tuple(float(x) for x in np.clip(action,-1,1))
            f=b.advance(u);obs=chw(f,f.state_stamp_ns)
            q=project(f.observer,f.target)
            score.step(f.observer,f.target,f.geometry,route_complete=f.route_complete)
            distance_errors.append(abs(q.distance_m-2.0))
            distmiss+=not (1.5<=q.distance_m<=2.5)
            horizmiss+=abs(q.horizontal_error_rad)>HALF_HORIZONTAL_FOV
            verticalmiss+=abs(q.vertical_error_normalized)>1
            if f.geometry.collision:
                clearances.append(0.)
            elif not any((f.geometry.horizontal_out,f.geometry.too_high,f.geometry.too_low)):
                clearances.append(field.clearance(f.observer))
            if f.geometry.line_clear and q.inside_fov:
                visible_steps+=1
                errors.append(abs(q.horizontal_error_rad)/HALF_HORIZONTAL_FOV)
                vertical_errors.append(abs(q.vertical_error_normalized))
            if capture_dir is not None and score.steps in (1,60,120,180,240):
                Image.fromarray(obs.transpose(1,2,0),'RGB').save(capture_dir/f"{row['id']}-frame-{score.steps:03d}.png")
        b.close()
        return dict(id=row['id'],scene_seed=row['scene_seed'],tile=tile,success=score.success,reasons=list(score.reasons),etr=score.etr,valid_steps=score.effective_steps,steps=score.steps,clearance_min_m=min(clearances,default=0.),median_horizontal_error=float(np.median(errors)) if errors else None,horizontal_center_error=float(np.mean(errors)) if errors else 1.0,vertical_center_error=float(np.mean(vertical_errors)) if vertical_errors else 1.0,distance_mae_m=float(np.mean(distance_errors)),visible_steps=visible_steps,mean_inference_ms=float(np.mean(latencies)) if latencies else None,distance_out_steps=int(distmiss),vertical_out_steps=int(verticalmiss),horizontal_out_steps=int(horizmiss))

    def close(self):
        try:self.world.destroy_object(self.visual)
        finally:self.client.disconnect()

def load_ledger():
    p=Path('reports/cityenviron-b-open-pilot-candidate-ledger-1/manifest.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==p.with_suffix('.sha256').read_text().split()[0]
    return json.loads(p.read_text())

if __name__=='__main__':
    output=Path(sys.argv[1])
    a=Evaluator(output,(8989,8990),load_ledger())
    out={'stage_b_ready':False,'mode':'scripted RGB reference only; no model','rows':[]}
    try:
        for group in ('model_screen','model_review','independent_acceptance'):
            by={}
            for e in a.groups[group]:by.setdefault(e['tile'],e)
            for e in by.values():
                q=a.run_episode(e,capture_dir=output)
                q['group']=group;out['rows'].append(q)
                assert q['success'] and q['valid_steps']==240 and q['clearance_min_m']==2.0,q
        out['passed']=True
    except Exception as exc:
        out['error']=repr(exc)
        raise
    finally:
        out['duplicate_stamps']=a.frames.duplicate_stamps
        (output/'report.json').write_text(json.dumps(out,indent=2))
        a.close()
        print(json.dumps(out),flush=True)
