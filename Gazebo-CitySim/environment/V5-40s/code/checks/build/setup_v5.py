from pathlib import Path as P
p=P('parity_city.py')
s=p.read_text().replace('import math','import math, json\nfrom dvat.archive import digest')
s=s.replace('    def tracking_start', '''    def __init__(self,*args,**kwargs):
        split=kwargs.get("split","train")
        meta=json.loads((ROOT/'scenes/MANIFEST.json').read_text())['files'][split]
        if digest(ROOT/'scenes'/(split+'.npz'))!=meta['sha256']:
            raise ValueError("Route bank hash mismatch")
        super().__init__(*args,**kwargs)
        if self.bank['poses'].shape!=(meta['count'],801,4):
            raise ValueError("Expected a 40 second route bank")
    def tracking_start''')
p.write_text(s)
p=P("native_train.py");s=p.read_text().replace('frame_order="oldest-first",','frame_order="oldest-first", bank_version="V5",horizon=800,episode_seconds=40,route_bank_sha256=digest(Path(__file__).parent/"scenes/train.npz"),');p.write_text(s)
p=P('evaluate_v5.py');s=p.read_text().replace("horizon in (240,300)","horizon == 800")
s=s[:s.index('BASE=Path(')]+'''def main():
    p=argparse.ArgumentParser(description="CitySim V5 frozen-policy evaluation at 20 Hz, 40 seconds")
    p.add_argument("--dataset",choices=("val","test"),required=True)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--device",default="cuda",choices=("cpu","cuda"))
    args=p.parse_args()
    w=args.weights.resolve()
    count=128 if args.dataset=="val" else 100
    bank=ROOT/"scenes"/(args.dataset+".npz")
    output=args.output.resolve()
    if not w.is_file():raise FileNotFoundError(w)
    output.mkdir(parents=True,exist_ok=False)
    meta=dict(dataset=args.dataset,bank_sha256=digest(bank),actor_sha256=digest(w),planned_steps=800,camera_width=WIDTH,camera_height=HEIGHT,horizontal_fov_deg=90,native_camera_metrics=True,trace_schema="relative body coordinates X Y Z metres",count=count)
    dump(output/"protocol.json",meta)
    torch.set_num_threads(1)
    e=CityVisualParity(S.parent/"one_pillar.sdf",output/"sim",stage="B",rtf=30,tracking_reward="safe-effective-tracking",target_gap_m=2.,camera_resolution=(WIDTH,HEIGHT),split=args.dataset)
    try:
        result=evaluate(e,w,"dvat",args.device,output/"episodes",count)
        assert all(r["planned_steps"]==800 for r in result["rows"])
        dump(output/"SUMMARY.json",dict(protocol=meta,count=count,summary=result["summary"],model_sha256=result["model_sha256"]))
    finally:e.close()
if __name__=="__main__":main()
'''
p.write_text(s)
p=P('score_v5.py');s=p.read_text().replace('assert d.is_relative_to(ROOT) and out.is_relative_to(ROOT) and not out.exists()', 'assert not out.exists()').replace('assert n in (240,300)','assert n==800; count={"val":128,"test":100}[meta["dataset"]]').replace('==100','==count');p.write_text(s)
