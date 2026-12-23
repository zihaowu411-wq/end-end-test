import os,sys,shutil,hashlib,json,csv
from pathlib import Path as P
sys.path.insert(0,os.environ['ADIR']+'/pdfdeps')
import fitz
from PIL import Image
z=P('plots'); out=z/'share';out.mkdir(exist_ok=True)
doc=fitz.open()
for k in ['overview','pair1','pair2','pair3']:
 name='CitySim_V5_'+k
 with fitz.open(z/(name+'.pdf')) as one:doc.insert_pdf(one)
 f=z/(name+'.png');im=Image.open(f);im.verify()
 shutil.copy2(f,out/f.name)
doc.set_metadata({'title':'CitySim V5 · 40 秒目标飞行路径','subject':'Six separate Gazebo training routes with altitude profiles'})
doc.save(out/'CitySim_V5_paths.pdf',garbage=4,deflate=True)
doc.close()
doc=fitz.open(out/'CitySim_V5_paths.pdf');assert len(doc)==4
for p in doc:
 assert len(p.get_text())>50 and p.get_pixmap(matrix=fitz.Matrix(.25,.25)).width>200
print('PDF pages',len(doc))
r=[json.loads(f.read_text()) for f in P('checks').glob('probe-*.json')]
assert len(r)==14 and all(row['steps']==800 and row['seconds']==40 and row['target_pose_error_max']<1e-5 and not row['contacts'] for row in r)
assert set(json.loads((z/'selection.json').read_text())).issubset({q['route'] for q in r if q['split']=='train'})
print('contact runs',len(r))
shutil.copy2(z/'six_routes.csv',out/'six_routes.csv')
with (out/'SHA256SUMS.txt').open('w') as fp:
 for f in sorted(out.glob('*')):
  if f.suffix in ('.csv','.png','.pdf'):fp.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n')
