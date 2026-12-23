#!/bin/bash
set -eu
R="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$R"
date -Is
sha256sum -c --quiet bcc-control/code.sha256
df -h .
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv
cat /sys/fs/cgroup/memory.events
for pid in bcc8*.driver-pid;do
 test -f "$pid" || continue
 name=$(basename "$pid" .driver-pid)
 echo "$name"
 if [ -f "$name.exit" ]; then echo "exit=$(cat "$name.exit")";else ps -o pid,ppid,state,etime,comm -p "$(cat "$pid")" --ppid "$(cat "$pid")" || true;fi
 if [ "$name" != "bcc8-check" ] || [ ! -d bcc8 ];then
   tail -n 3 "$name.log" |cut -c1-480
   tail -n 1 "$name-resources.csv"
 fi
 for f in "$name"/training/transition-*.json "$name"/training/status.json "$name"/aggregate/metrics.json "$name"/complete.json; do
    if [ -f "$f" ] && [ "$name" != bcc8-check ];then cat "$f";echo;fi
 done
 if [ -f "$name/aggregate/evaluation/counts.jsonl" ];then wc -l "$name/aggregate/evaluation/counts.jsonl";fi
done
"$R/venv/bin/python" -B - <<'PY'
from pathlib import Path
import hashlib,json
def read(p):return json.loads(p.read_bytes())
def verify(p,v):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=v:raise ValueError("SHA-256 mismatch: "+str(p))
for d in sorted(Path('.').glob('bcc8*/training')):
    if d.parent.name.startswith('bcc8-check') and Path('bcc8').exists():continue
    for s in ['B','C1','C2']:
        if not (d/s).exists():continue
        worlds=list((d/s).glob('sim-*/world-check.json'))
        print(s,"worlds",len(worlds))
        if (d/s/'updates.jsonl').exists():
            r=json.loads((d/s/'updates.jsonl').read_text().splitlines()[-1])
            print(s,"round",r['round'],"steps",r['steps'],"cumulative",r['cumulative_steps'])
    if (d/'latest.json').exists():
        m=read(d/'latest.json');f=d/'checkpoints'/m['folder']/'training.pt'
        verify(f,m["training_sha256"])
        print(d,m['folder'],'SHA256 OK')
    actors=list((d/'checkpoints').glob('C2-*/actor.pt'))
    for p in actors:verify(p,read(p.with_name('meta.json'))["actor_sha256"])
    print('candidates verified',len(actors))
for p in Path('.').glob('bcc8*/selection/selection.json'):
    m=read(p)['selected']
    verify(p.with_name("locked-actor.pt"),m["sha256"])
    print(p,'locked C2 step',m['steps'],'SHA256 OK')
PY
