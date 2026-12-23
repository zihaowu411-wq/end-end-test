import ast
import hashlib
from pathlib import Path
root=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
src=root/"evaluate_frozen_parity.py"
before=hashlib.sha256(src.read_bytes()).hexdigest()
s=src.read_text()
def replace_once(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace_once("def trial(e,policy,kind,i):","def trial(e,policy,kind,i,trace):")
replace_once("            R=rotation(e.flight.attitude)","            R=rotation(e.flight.attitude)\n            trace.append((delta@R).copy())")
replace_once("            r=trial(e,obj,kind,i)","            trace=[]\n            r=trial(e,obj,kind,i,trace)\n            a=np.asarray(trace,dtype=np.float64)\n            assert a.shape==(r['steps'],3) and np.isfinite(a).all()\n            np.save(folder/'traces'/f'route-{i:03d}.npy',a,allow_pickle=False)")
replace_once('    folder.mkdir()\n    obj=', '    folder.mkdir()\n    (folder/"traces").mkdir()\n    obj=')
replace_once('    dump(out/"protocol.json",meta)','    meta.update(trace_schema="one row per actual step, body-centered relative XYZ in metres; same delta and attitude as existing evaluator; no extra state/action input", trace_reference="existing audited D-VAT relative body-position convention")\n    dump(out/"protocol.json",meta)')
ast.parse(s)
q=root/"evaluate_frozen_paper_capture.py"
with q.open("x") as f:f.write(s)
offline='''"""Offline descriptive scoring only. No model, simulator, or policy imports."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
BASE=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA")
sys.path.insert(0,str(BASE))
from metrics_lib import paper_scores
ROOT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    d=a.capture.resolve(); out=a.output.resolve()
    assert d.is_relative_to(ROOT) and out.is_relative_to(ROOT) and not out.exists()
    meta=json.loads((d/"protocol.json").read_text())
    report=json.loads((d/"episodes/report.json").read_text())
    complete=json.loads((d/"SUMMARY.json").read_text())
    n=int(meta["planned_steps"]); assert n in (240,300)
    rows=report["rows"]
    assert report["count"]==complete["count"]==len(rows)==100
    assert report["model_sha256"]==meta["actor_sha256"]==complete["model_sha256"]
    assert len(set(r["scenario_sha256"] for r in rows))==100
    rec=[]
    for i,r in enumerate(rows):
        f=d/"episodes/traces"/f"route-{i:03d}.npy"
        x=np.load(f,allow_pickle=False)
        assert r["route_id"]==i and r["planned_steps"]==n
        assert x.shape==(r["steps"],3) and 0<len(x)<=n and np.isfinite(x).all()
        v=paper_scores(*x.T,dr=2.,half_angle=45.)
        rec.append(dict(route_id=i,scenario_sha256=r["scenario_sha256"],route_seed=r["route_seed"],actual_steps=len(x),planned_steps=n,trace_sha256=sha(f),planned=(v.sum(axis=0)/n).tolist(),executed=v.mean(axis=0).tolist()))
    result=dict(dataset=meta["dataset"],model_sha256=meta["actor_sha256"],bank_sha256=meta["bank_sha256"],count=100,metric_order=["Ptheta","Pphi","Prho","Pc"],planned=np.mean([r["planned"] for r in rec],axis=0).tolist(),executed=np.mean([r["executed"] for r in rec],axis=0).tolist(),scorer_sha256=sha(BASE/"metrics_lib.py"),planned_rule="early missing frames score zero; equal route weighting",executed_rule="equal route weighting",rows=rec)
    with out.open("x") as f:json.dump(result,f,indent=2);f.write("\\n")
if __name__=="__main__":main()
'''
ast.parse(offline)
p=root/"score_frozen_paper_offline.py"
with p.open("x") as f:f.write(offline)
assert before==hashlib.sha256(src.read_bytes()).hexdigest()
print("STATIC_ONLY",before)
print(q.name,hashlib.sha256(q.read_bytes()).hexdigest())
print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
