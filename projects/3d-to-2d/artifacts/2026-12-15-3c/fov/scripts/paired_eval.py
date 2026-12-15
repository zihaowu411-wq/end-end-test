import os, time, json
from pathlib import Path
from course_select import run
root=Path(os.environ["JOB"])
status=root/"status"
while status.read_text().strip()=='training':
    time.sleep(2)
assert status.read_text().strip()=='trained'
print('evaluating',time.ctime(),flush=True)
summary=run(root,"3C-rgb",root/"train/final.zip",root/"eval",48000,16,8,recover_fov=True)
print('finished',time.ctime(),summary,flush=True)
