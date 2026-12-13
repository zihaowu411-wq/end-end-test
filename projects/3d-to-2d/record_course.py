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
    team=np.array([[float(r[k]) for k in ['x','y','target_x','target_y']] for r in ref])
    points=team.reshape(-1,2)
    cx,cy=(points.max(0)+points.min(0))/2
    ground_width=max(17,np.ptp(points[:,0])+7,(np.ptp(points[:,1])+7)*720/600)
    height=ground_width/(2*math.tan(1.22/2))+altitude_for(report['stage'])
    class Overhead(GroundVehicleTracking):
        def build_world(self,template,output,rtf):
            super().build_world(template,output,rtf)
            tree=ET.parse(output)
            cam=tree.getroot().find("world/model[@name='overview']")
            cam.find("pose").text=f'{cx} {cy} {height} 0 {math.pi/2} {math.pi/2}'
            cam.find('link/sensor/camera/image/width').text='720'
            cam.find('link/sensor/camera/image/height').text='600'
            tree.write(output,encoding='utf-8',xml_declaration=True)
    out.mkdir(exist_ok=False,parents=True)
    model=RecurrentPPO.load(weights,device='cpu')
    env=Overhead(out/'sim',stage=report['stage'],record=True)
    output=out/f"stage{report['stage']}-update{update}-seed{seed}.mp4"
    enc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1440x740','-r','20','-i','-','-c:v','libx264','-preset','fast','-threads','2','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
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
                largest=max(largest,max(abs(float(ref[i][k])-info[k]) for k in ('x','y','target_x','target_y','vx_mps','vy_mps')))
            canvas=Image.new('RGB',(1440,740),'#0e1926')
            g=ImageDraw.Draw(canvas)
            g.text((24,20),f"Stage {report['stage']}   /   RGB ground tracking",font=title,fill=white)
            g.text((1416,25),f"Update {update}    |    Seed {seed}    |    {info['time']:05.2f} / {duration_s:.2f} s",font=body,fill=muted,anchor='ra')
            g.text((24,71),'ONBOARD RGB',font=label,fill=cyan)
            g.text((696,71),'GAZEBO    /    TOP VIEW',font=label,fill=cyan)
            canvas.paste(Image.fromarray(env.front_frame).resize((640,360),getattr(Image,"Resampling",Image).BILINEAR),(24,100))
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
            status='Occluded' if not clear else 'Visible' if visible else 'Out of view'
            def rate(k,n):return f'{100*k/n:.1f}%' if n else '--'
            for k,(name,val) in enumerate([('Target',status),('Car speed',f"{info['target_v_mps']:.2f} m/s"),
                 ('UAV speed',f"{math.hypot(info['vx_mps'],info['vy_mps']):.2f} m/s"),
                 ('Tunnel status','Inside' if info['target_in_tunnel'] else 'Outside'),
                 ('Visible / clear',rate(seen,outside)),('Tracked / clear',rate(good,outside))]):
                x=24+(k%3)*216;y=478+(k//3)*94
                g.rounded_rectangle((x,y,x+207,y+84),radius=8,fill='#1b2c40')
                g.text((x+12,y+10),name,font=body,fill=muted)
                g.text((x+12,y+39),val,font=num,fill=white if k else '#80e8bd' if visible else '#ffbe72')
            for event in episode['passages']:
                g.rectangle((24+640*event['enter']/duration_s,676,24+640*event['exit']/duration_s,686),fill='#eaaf5e')
            g.line((24,691,664,691),fill='#415772',width=3)
            g.line((24,691,24+640*(i+1)/env.duration,691),fill=cyan,width=4)
            g.text((24,699),'Amber intervals indicate tunnel travel',font=body,fill=muted)
            if i==min(95,len(ref)-1):canvas.resize((864,444)).save(out/'preview.png')
            enc.stdin.write(canvas.tobytes())
            if done or tr:break
    finally:
        enc.stdin.close();rc=enc.wait();env.close()
    assert (outside,seen,good)==(episode["clear"],episode["visible"],episode["tracked"])
    match=rc==0 and len(rows)==len(ref) and largest<1e-5 and all(x['valid']==(y['valid']=='True') for x,y in zip(rows,ref))
    stats=dict(path=str(output),seed=seed,update=update,match=match,delta=largest,frames=len(rows),episode=episode)
    print(stats,flush=True)
    (out/'record.json').write_text(json.dumps(stats,indent=2))
    assert match
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report');p.add_argument('out',type=Path);p.add_argument('seed',type=int);p.add_argument('update',type=int)
    a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    record(a.report,a.out,a.seed,a.update)
