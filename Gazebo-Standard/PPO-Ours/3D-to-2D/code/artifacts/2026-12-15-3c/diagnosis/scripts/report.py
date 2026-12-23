import json,os,statistics as st
from pathlib import Path
p=Path(os.environ['DIAG'])
x=[]
for f in sorted(p.glob('cross*.json')):
 for r in json.loads(f.read_text()):
  x.append(dict(r,test=f"{r['cnn']}-{r['body']}"))
for f in sorted(p.glob('center*.json')):
 for r in json.loads(f.read_text()):
  x.append(dict(r,test="center"))
out={}
for test in ('8-8','30-30','8-30','30-8','center'):
 a=[r for r in x if r['test']==test]
 if not a:continue
 out[test]={}
 for key,sign in [('R',-1),('L',1)]:
  b=[r for r in a if sign*r["turn"]>0]
  if not b:continue
  out[test][key]=dict(n=len(b),regain=sum(r["caught"] for r in b),yaw=round(st.mean(r["yaw"] for r in b),3),left=round(st.mean(r["left"] for r in b),3),off=sum(r['off'] for r in b))
 print(test,out[test])
(p/'flight-report.json').write_text(json.dumps(dict(summary=out,details=x),indent=2))

