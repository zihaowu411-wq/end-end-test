import csv,glob,os,io,itertools,json
from pathlib import Path
from statistics import mean
root=Path(os.environ['JOB'])
failed={}
for f in sorted((root/'eval').glob("batch-*/trace.csv")):
 lines=f.read_bytes().splitlines(keepends=True)
 if not lines:continue
 for s,rr in itertools.groupby(csv.DictReader(io.StringIO(b''.join(t for t in lines if t.endswith(b'\n')).decode())),lambda r:r["seed"]):
  rows=list(rr)
  if rows[-1]['failed']=='False' and len(rows)<2000:continue
  j=next((i for i,x in enumerate(rows) if x['reward_in_fov']=='False'),None)
  if j==None:continue
  seq=[r for r in rows[j:] if r["reward_in_fov"]=="False" and r["failed"]=="False"]
  def show(sub):
   if not sub:return None
   return {key:round(mean(float(r[key]) for r in sub),4) for key in ['view_error_m','distance','smooth_penalty']}|{'gain':round(mean(float(r["reward"])+float(r['smooth_penalty'])+.15 for r in sub),5)}
  failed[s]=dict(t=rows[j]['time'],out=rows[-1]['outside'],first=show(seq[:20]),after5=show(seq[100:120]),end=show(seq[-20:]))
print(json.dumps(failed,ensure_ascii=False))
(root/'loss-diagnostics.json').write_text(json.dumps(failed,indent=2))

