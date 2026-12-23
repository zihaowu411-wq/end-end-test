"""Offline descriptive scoring only. No model, simulator, or policy imports."""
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
    with out.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
if __name__=="__main__":main()
