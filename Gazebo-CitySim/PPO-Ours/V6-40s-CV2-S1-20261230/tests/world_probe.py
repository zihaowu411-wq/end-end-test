"""Gazebo checks on train routes, all commands scripted. No policy or optimizer."""
import json,time
from pathlib import Path
import numpy as np
from world_s1 import WorldS1, scene_boxes, camera_label
from city_c import CWorld
from geometry_s1 import generate_labels
from design import route, actions


def play(env,i,cmd,collect=False):
    x,prev=env.reset(seed=int(env.bank['seeds'][i]),options={'route_id':i})
    assert x.shape==(3,224,224) and x.dtype==np.uint8 and x.std()>3
    out=[]; seen=0; gaps=0; masked=0; hits=[]
    for k,u in enumerate(cmd):
        if env.teacher:
            _,p,q=env.poses[-1]
            dx,dy,dz=q.x-p.x,q.y-p.y,q.z-p.z
            depth=dx*np.cos(p.yaw)+dy*np.sin(p.yaw)-env.camera_x
            left=-dx*np.sin(p.yaw)+dy*np.cos(p.yaw)
            expected=np.array([-left/depth,-dz/depth,1.]) if prev['visible'] else np.zeros(3)
        x,r,te,tr,inf=env.step(u)
        if env.teacher:
            uv=inf['_target_only']
            assert np.allclose(uv,expected,atol=5e-5),(k,uv,expected)
            aux=inf['_label_only']
            assert np.allclose(aux[:4],[p.x,p.y,p.yaw,p.z])
            assert np.allclose(aux[5:9],env.path[k+1])
            seen+=int(uv[2]); masked+=int(not uv[2])
            gaps+=int(uv[2] and inf['visible'] and abs(uv[0]+np.tan(inf['bearing']))>1.e-5)
            if collect: hits.append(aux)
        else:
            assert '_label_only' not in inf and '_target_only' not in inf
        out.append([r,te,tr,inf['valid'],inf['visible'],inf['collision'],inf['boundary']])
        prev=inf
        if te or tr:break
    return np.asarray(out),dict(n=len(out),seen=seen,masked=masked,changed=gaps),hits


def main():
    p=Path('checks')/f'gazebo-{time.time_ns()}'
    e=WorldS1(p/'s1','train',teacher=True)
    baseline=CWorld(p/'control','train',teacher=False)
    rows=[]
    def compare(i,tag,cmd,collect=False):
        z,info,hits=play(e,i,cmd,collect)
        ref,_,_=play(baseline,i,cmd)
        assert z.shape==ref.shape and np.all(z[:,1:]==ref[:,1:])
        diff=float(abs(z[:,0]-ref[:,0]).max())
        assert diff<1.e-6
        result=dict(route=int(i),type=e.route_label,case=tag,**info,max_abs_error=diff,
                    terminal_reward=float(z[-1,0]),collision=bool(z[-1,5]),boundary=bool(z[-1,6]))
        rows.append(result);print(result,flush=True)
        return z,hits
    try:
        for building in (False,True):
            i=int(np.flatnonzero((e.bank['params'][:,4]==90)==building)[0])
            a=e.bank['params'][i]
            t,v,_=route(int(a[0]),*a[1:])
            assert np.allclose(t,e.bank['poses'][i])
            cmd=actions(v).astype('f')
            traj,hits=compare(i,'reference',cmd,True)
            assert len(traj)==800 and traj[-1,2] and not traj[-1,1] and traj[:,3].all()
            ca=np.array([[u,l,0,0] for u in (-1.,0.,1.) for l in (-1.,0.,1.)],dtype='f')
            lab,_=generate_labels(np.array(hits),np.tile(ca[None],(800,1,1)),scene_boxes())
            idx=np.argwhere((lab[:,:,0]==0)&(lab[:,:,1]==1))
            assert len(idx)
            k,j=idx[0]
            traj,_=compare(i,'contact',np.concatenate([cmd[:k],np.tile(ca[j],(20,1))]))
            assert traj[-1,5] and traj[-1,0]==-5.
            traj,_=compare(i,'out-of-bounds',np.tile(np.array([-1.,0,1.,1.],'f'),(150,1)))
            assert traj[-1,6] and traj[-1,0]==-5. and not traj[-1,5]
    finally:
        e.close();baseline.close()
    assert sum(r['masked'] for r in rows)>0
    (p/'results.json').write_text(json.dumps(rows,indent=2))
    print('GAZEBO_PASS',p,sum(r['n'] for r in rows))
if __name__=='__main__':main()
