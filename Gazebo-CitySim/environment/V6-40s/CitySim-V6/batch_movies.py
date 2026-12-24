"""Render one file per recorded collision. Use after, or alongside, frozen validation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,sys,subprocess
root=Path(__file__).resolve().parent
def work(i):
    folder=root/"scratch/films"/f"v{i}"
    d=json.loads((folder/"video.json").read_text())
    if not d["collision"]:
        print("clear",i,flush=True)
        return
    name=f"V6-{i:02d}"
    if (root/"videos"/(name+".json")).exists():return
    subprocess.run([sys.executable,"compose.py",str(i),str(folder),name],check=True,cwd=root)
def main():
    pending=set(range(32))
    deadline=time.time()+1100
    jobs=[]
    with ThreadPoolExecutor(2) as pool:
        while pending and time.time()<deadline:
            for i in sorted(pending):
                folder=root/"scratch/films"/f"v{i}"
                if (folder/"video.json").exists() and list(root.glob(f"runs/frozen?/{i}.json")):
                    pending.remove(i)
                    jobs.append(pool.submit(work,i))
            if pending:time.sleep(2)
            if len(list(root.glob("logs/frozen?.exit")))==5 and pending:break
        for f in jobs:f.result()
    if pending:raise RuntimeError(sorted(pending))
    print("All selected collisions rendered",flush=True)
if __name__=="__main__":main()
