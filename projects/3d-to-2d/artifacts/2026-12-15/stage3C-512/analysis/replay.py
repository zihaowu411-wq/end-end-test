"""Reproduce one scored episode with the original RGB policy and a Gazebo overhead camera."""
import argparse,csv,hashlib,json,math,subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from course_sight import sight
from corridors import altitude_for
from scene import DT
from run_ground import GroundVehicleTracking,RecurrentPPO,torch

def font(sz,bold=False):
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',sz)
title=font(26,True)
label=font(16,True)
body=font(17)
num=font(23,True)
muted='#acbdce'
white='#f2f6fb'
cyan='#62d6f3'

def record(report,out,seed,update):
    report=json.loads(Path(report).read_text())
    weights=Path(report['model'])
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==report['sha256']
    episode=next(x for x in report['episodes'] if x['seed']==seed)
    ref=[]
    for name in report['files']:
        with open(name) as f:
            ref.extend(x for x in csv.DictReader(f) if int(x['seed'])==seed)
        if ref:break
    assert len(ref)==episode['steps']
    import itertools
    blocks=[list(g) for f,g in itertools.groupby(range(len(ref)),lambda j:ref[j]['clear_los']=='False') if f]
    assert episode['plan']==2000
    route=json.loads((Path(__file__).parent/'routes.json').read_text())[str(seed)]
    def tag(ev):
        turn='L' if ev['deg']>0 else 'R'
        if ev['group']=='line':return 'Straight'
        if ev['group']=='s':return f"S {abs(ev['deg']):.0f}°"
        return f"{turn} {abs(ev['deg']):.0f}°"
    turns={int(ev['portal']):tag(ev) for ev in route}
    passed=episode['passed']
    result="PASS" if passed else "FAIL"
    name=f"3C-{result.lower()}-u{update:03d}-{seed}-2x.mp4"
    missed=[]
    for failure,group in itertools.groupby(range(len(ref)),lambda j:ref[j]['clear_los']=='True' and ref[j]['tracked_los']=='False'):
        if failure:
            idx=list(group)
            missed.append((idx[0],idx[-1]))
    skew=[]
    team=np.array([[float(r[k]) for k in ['x','y','target_x','target_y']] for r in ref])
    points=team.reshape(-1,2)
    cx,cy=(points.max(0)+points.min(0))/2
    ground_width=max(24.,np.ptp(points[:,0])+3.35,(np.ptp(points[:,1])+3.7)*720/600)
    height=100.
    hfov=2*math.atan(ground_width/(2*(height-altitude_for(report['stage']))))
    class Overhead(GroundVehicleTracking):
        def build_world(self,template,output,rtf):
            super().build_world(template,output,rtf)
            tree=ET.parse(output)
            cam=tree.getroot().find("world/model[@name='overview']")
            cam.find("pose").text=f'{cx} {cy} {height} 0 {math.pi/2} {math.pi/2}'
            cam.find('link/sensor/camera/image/width').text='720'
            cam.find('link/sensor/camera/image/height').text='600'
            cam.find('link/sensor/camera/horizontal_fov').text=str(hfov)
            cam.find('link/sensor/camera/clip/near').text='1'
            cam.find('link/sensor/camera/clip/far').text='180'
            tree.write(output,encoding='utf-8',xml_declaration=True)
    out.mkdir(exist_ok=False,parents=True)
    model=RecurrentPPO.load(weights,device='cpu')
    env=Overhead(out/'sim',stage=report['stage'],record=True)
    output=out/name
    enc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1440x740','-r','40','-i','-','-c:v','libx264','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    rows=[];seen=0;good=0;outside=0;largest=0.
    try:
        obs,info=env.reset(seed=seed)
        state=None
        duration_s = env.duration * DT
        for i in range(env.duration):
            a,state=model.predict(obs,state=state,deterministic=True)
            obs,reward,done,tr,info=env.step(a)
            rows.append(info)
            clear,visible,tracked=sight(info,env.obstacles)
            outside+=int(clear);seen+=int(visible);good+=int(tracked)
            if i<len(ref):
                largest=max(largest,max(abs(float(ref[i][k])-info[k]) for k in ('x','y','target_x','target_y','vx_mps','vy_mps','yaw','target_yaw','distance','time')))
            assert (clear,visible,tracked)==tuple(ref[i][k]=='True' for k in ['clear_los','visible_los','tracked_los'])
            assert np.array_equal(obs.transpose(1,2,0),env.front_frame)
            with env.condition:
                stamp=next(ts for ts,im in env.overhead if im is env.overhead_frame)
            skew.append(abs(stamp-env.image_stamp))
            canvas=Image.new('RGB',(1440,740),'#0e1926')
            g=ImageDraw.Draw(canvas)
            g.text((24,20),"Stage 3C    /    RGB ground tracking",font=title,fill=white)
            flagcolor='#80e8bd' if passed else '#ffad92'
            g.rounded_rectangle((553,17,664,53),radius=8,fill='#203742' if passed else '#402e35')
            g.text((609,34),result,font=label,anchor='mm',fill=flagcolor)
            g.text((1416,25),f"2x speed    |    Update {update}    |    Seed {seed}    |    {info['time']:05.2f} / {duration_s:.2f} s",font=body,fill=muted,anchor='ra')
            g.text((24,71),'ONBOARD RGB',font=label,fill=cyan)
            g.text((696,71),'GAZEBO    /    TOP VIEW',font=label,fill=cyan)
            canvas.paste(Image.fromarray(obs.transpose(1,2,0)).resize((640,360),getattr(Image,"Resampling",Image).BILINEAR),(24,100))
            canvas.paste(Image.fromarray(env.overhead_frame),(696,100))
            # Mark the small aircraft and the previous 1.5 s of executed motion.
            # This overlay is applied only to the overhead video after prediction.
            recent=[(1056+(q['x']-cx)*720/ground_width,400-(q['y']-cy)*720/ground_width) for q in rows[-31:]]
            if len(recent)>1:
                g.line(recent,fill='#12405d',width=4)
                g.line(recent,fill='#7aeeff',width=2)
            px,py=recent[-1]
            for radius,color,width in [(13,'#153d57',4),(12,'#80eeff',2)]:
                g.ellipse((px-radius,py-radius,px+radius,py+radius),outline=color,width=width)
            if 'yaw' in info:
                yaw=info['yaw']
                g.line((px,py,px+26*math.cos(yaw),py-26*math.sin(yaw)),fill='#064966',width=5)
                g.line((px,py,px+26*math.cos(yaw),py-26*math.sin(yaw)),fill=cyan,width=2)
            g.text((1416,71),'UAV    /    1.5 s trail',font=body,fill=cyan,anchor='ra')
            back=any(0<i-b[-1]<=28 for b in blocks)
            status='Occluded' if not clear else 'Reacquired' if back and tracked else 'Visible' if visible else 'Out of view'
            if info['outside']:status='Boundary'
            elif info['collision']:status='Collision'
            elif visible and not tracked:status='Range error'
            def rate(k,n):return f'{100*k/n:.1f}%' if n else '--'
            for k,(name,val) in enumerate([('Target LOS',status),('Car speed',f"{info['target_v_mps']:.2f} m/s"),
                 ('UAV speed',f"{math.hypot(info['vx_mps'],info['vy_mps']):.2f} m/s"),
                 ('Tunnel',f"{turns[int(info['portal_id'])]}   {info['portal_length_m']:g} m" if info['target_in_tunnel'] else 'Outside'),
                 ('Horizontal gap',f"{info['distance']:.2f} m"),('Tracked / clear',rate(good,outside))]):
                x=24+(k%3)*216;y=478+(k//3)*94
                g.rounded_rectangle((x,y,x+207,y+84),radius=8,fill='#1b2c40')
                g.text((x+12,y+10),name,font=body,fill=muted)
                g.text((x+12,y+39),val,font=num,fill=white if k else '#80e8bd' if visible else '#ffbe72')
            for b in blocks:
                g.rectangle((24+640*b[0]/env.duration,676,24+640*(b[-1]+1)/env.duration,686),fill='#eaaf5e')
            for a,z in missed:
                g.rectangle((24+640*a/env.duration,676,24+640*(z+1)/env.duration,686),fill='#f96269')
            g.line((24,691,664,691),fill='#415772',width=3)
            g.line((24,691,24+640*(i+1)/env.duration,691),fill=cyan,width=4)
            g.text((24,699),'Amber   Blocked view        Red   Tracking error        Cyan   Progress',font=body,fill=muted)
            if i in {0,len(ref)//2,len(ref)-1,*[(b[0]+b[-1])//2 for b in blocks if len(b)>25]}:
                canvas.resize((1008,518),getattr(Image,'Resampling',Image).LANCZOS).save(out/f'preview-{i:03}.jpg',quality=93)
            if (i+1)%100==0:print(seed,i+1,largest,max(skew),flush=True)
            enc.stdin.write(canvas.tobytes())
            if done or tr:break
    finally:
        enc.stdin.close();rc=enc.wait();env.close()
    assert (outside,seen,good)==(episode["clear"],episode["visible"],episode["tracked"])
    match=rc==0 and len(rows)==len(ref) and largest<1e-5 and all(x['valid']==(y['valid']=='True') for x,y in zip(rows,ref))
    stats=dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),model=report['sha256'],skew=max(skew),times=[(b[0]/40,(b[-1]+1)/40) for b in blocks],seed=seed,update=update,match=match,delta=largest,frames=len(rows),episode=episode)
    print('record',seed,update,match,largest,len(rows),max(skew),flush=True)
    stats['loss_times_video_s']=[(a/40,(b+1)/40) for a,b in missed]
    (out/'record.json').write_text(json.dumps(stats,indent=2))
    assert match
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report');p.add_argument('out',type=Path);p.add_argument('seed',type=int);p.add_argument('update',type=int)
    a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    record(a.report,a.out,a.seed,a.update)
