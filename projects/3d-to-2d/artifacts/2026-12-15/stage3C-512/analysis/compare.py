import json, subprocess as sp, hashlib, time, csv, math, sys
from pathlib import Path
p=Path(__file__).resolve().parent
deliver=p/'deliver'
by_seed={s['seed']:s for s in json.loads((p/'film-results.json').read_text())}
route=json.loads((p/'routes.json').read_text())
cases=[(48078,48026,2,2),(48083,48011,2,2),(48092,48037,4,4)]
args=['ffmpeg','-nostdin','-v','error','-xerror','-filter_complex_threads','3']
filters=[]
for i,(a,b,x,y) in enumerate(cases):
 for j,(s,k) in enumerate([(a,x),(b,y)]):
  item=by_seed[s]
  assert item['match'] and item['episode']['passed']==(j==0)
  f=Path(item['path'])
  event=next(q for q in route[str(s)] if q['portal']==k)
  e=event['end']
  assert e-240>=0 and e+160<=item['frames']
  assert any(v['portal']==k and v['success']==(j==0) for v in item['episode']['passages'])
  label='S-bend' if k>2 else 'Left' if event['deg']>0 else 'Right'
  caption=f"0{i+1}   /   {label}   {abs(event['deg']):.1f}\u00b0    {event['m']:g} m"
  args+=['-threads','1','-i',str(f)]
  filters.append(f"[{2*i+j}:v]trim=start_frame={e-240}:end_frame={e+160},setpts=PTS-STARTPTS,drawbox=x=0:y=0:w=546:h=62:c=0x0e1926:t=fill,drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:text='{caption}':fontcolor=white:fontsize=26:x=24:y=24[v{2*i+j}]")
 filters.append(f'[v{2*i}][v{2*i+1}]vstack,drawbox=x=0:y=738:w=iw:h=4:c=0x64859a:t=fill[p{i}]')
filters.append('[p0][p1][p2]concat=n=3:v=1:a=0[v]')
draft=p/'paired.mp4'
args+=['-filter_complex',';'.join(filters),'-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p','-r','40','-threads','5','-crf','17','-preset','veryfast','-movflags','+faststart','-y',str(draft)]
sp.run(args,check=True)
meta=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(draft)]))['streams'][0]
assert int(meta['nb_frames'])==1200 and float(meta['duration'])==30 and meta['width']==1440 and meta['height']==1480
sp.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(draft),'-f','null','-'],check=True)
sp.run(['ffmpeg','-nostdin','-v','error','-ss','6.5','-i',str(draft),'-frames:v','1','-vf','scale=864:888','-y',str(p/'paired-preview.jpg')],check=True)
draft.replace(deliver/'3C-u008-exits-2x.mp4')
paths=sorted([*deliver.glob('*.mp4'),*deliver.glob('*.csv')])
assert len(paths)==9
def digest(q):return hashlib.sha256(q.read_bytes()).hexdigest()
(deliver/'SHA256SUMS.txt').write_text(''.join(digest(q)+'  '+q.name+'\n' for q in paths))
print(time.strftime('%T'),'OK verified comparison and files',len(paths),flush=True)

