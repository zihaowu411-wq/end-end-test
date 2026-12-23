import os,math,json,numpy as np
from pathlib import Path
d=Path(os.environ['DIAG'])
job=Path(os.environ['JOB'])
a=np.load(d/'actions.npz')
delta=[]
rows=np.zeros((32,6),int)
for f in sorted((job/'train').glob("sim-*/radius.jsonl")):
 ep=list(map(json.loads,f.read_text().splitlines()))
 for v,nxt in zip(ep,ep[1:]+[dict(start=7680)]):
  for t in v['crossings']:
   for i in range(v['start']+t['enter'],min(v['start']+t['exit'],nxt['start'])):
    u=(i-1)//256+1
    k=0 if t['slot']==2 else 2 if t['kind']=='s' else 4 if t['kind']=="arc" else None
    if k!=None:rows[u,k+int(t['degrees']<0)]+=1
def vals(n):
 m=a["turn"];v=a["J"+str(n)][0,:,:,2]*180/np.pi*1.5
 return np.array([y[w].mean() for y,w in zip(v,m)])
for n in range(1,31):
 y=vals(n)
 delta.append(float((y-vals(n-1)).mean()))
 print(n,round(float(y[:4].mean()),2),round(float(y[4:].mean()),2),round(delta[-1],2),*rows[n])
for n,m in [(1,8),(9,16),(17,30),(1,30)]:print(n,m,rows[n:m+1].sum(axis=0))
print('corr frame diff vs change',np.corrcoef(rows[1:31,::2].sum(axis=1)-rows[1:31,1::2].sum(axis=1),delta)[0,1])

