from pathlib import Path
p=Path("/root/autodl-tmp/citysim-b-dvat-official-parity-20261222")
base=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA")
src=base/"input/citysim-b/evaluate_cityb.py"
old=src.read_text()
s=old[:old.index("def main():")]
s=s.replace("from cityb import make, Pose, blocked, ROOT","from cityb import Pose, blocked, CityBCore\nimport cityb\nfrom parity_city import CityVisualParity, S\nfrom dvat.config import WIDTH, HEIGHT")
s=s.replace("    assert e.active_id==i and e.duration==240","    horizon=len(b)-1\n    assert horizon in (240,300) and e.active_id==i and e.duration==horizon")
s=s.replace("math.radians(35)","math.radians(45)").replace("range(1,241)","range(1,horizon+1)").replace("j<240","j<horizon").replace("j==240","j==horizon").replace("eff>=228","eff>=math.ceil(.95*horizon)").replace("/240","/horizon").replace("*144/256","*HEIGHT/WIDTH")
s=s.replace("steps=j,success=","steps=j,planned_steps=horizon,success=")
s=s.replace("    return dict(route_id=", "    return dict(route_id=")
assert "range(1,horizon+1)" in s and "planned_steps=horizon" in s and "math.radians(45)" in s
s += '''
ROOT=Path(__file__).resolve().parent
BASE=Path("/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA")
class FrozenVisualParityEval(CityVisualParity):
    def tracking_start(self,rng):
        initial=CityBCore.tracking_start(self,rng)
        self.duration=len(self.path)-1
        assert self.duration in (240,300)
        return initial
def main():
    p=argparse.ArgumentParser(description="Frozen final model descriptive academic simulation; never trains.")
    p.add_argument("--dataset",required=True,choices=("independent15","historical12"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    a=p.parse_args()
    assert (ROOT/"FORMAL_FINISHED").is_file(), "Training completion marker required"
    weights=ROOT/"formal/step-0001048560/actor.pt"
    assert weights.is_file(), "Final frozen actor missing"
    bankroot=ROOT/"scenes" if a.dataset=="independent15" else BASE/"input/citysim-b"
    horizon=300 if a.dataset=="independent15" else 240
    with np.load(bankroot/"test.npz",allow_pickle=False) as f:
        assert f["poses"].shape==(100,horizon+1,4)
        assert len(np.unique(f["seeds"]))==100
    cityb.ROOT=bankroot
    out=a.output.resolve()
    assert out.is_relative_to(ROOT) and not out.exists()
    out.mkdir()
    meta={"dataset":a.dataset,"bank_sha256":digest(bankroot/"test.npz"),"actor_sha256":digest(weights),"planned_steps":horizon,"camera_width":WIDTH,"camera_height":HEIGHT,"horizontal_fov_deg":90,"native_camera_metrics":True,"historical_note":"Historical12 uses same frozen route identities, but a different observation configuration than archived original models. This is descriptive, not strictly matched protocol.","selection":"final only; frozen before testing"}
    dump(out/"protocol.json",meta)
    torch.set_num_threads(1)
    env=FrozenVisualParityEval(S.parent/"one_pillar.sdf",out/"sim",stage="B",rtf=30,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(WIDTH,HEIGHT),split="test")
    try:
        result=evaluate(env,weights,"dvat",a.device,out/"episodes",100)
        assert all(r["planned_steps"]==horizon for r in result["rows"])
        dump(out/"SUMMARY.json",dict(protocol=meta,count=100,summary=result["summary"],model_sha256=result["model_sha256"]))
    finally:
        env.close()
if __name__=="__main__":
    main()
'''
import ast
ast.parse(s)
out=p/"evaluate_frozen_parity.py"
with out.open("x") as f: f.write(s)
print("STATIC_ONLY",out)
