import argparse, os, time, sys, traceback
import torch
from v5ppo import CityV5PPO, checked, source,S,H,MIN_FRAMES,emit,RecurrentPPO,UNIT
from score40 import trial
def run(n,rank,size):
 torch.set_num_threads(1)
 folder=S/f'val-{n:04d}';folder.mkdir(exist_ok=True)
 sha=checked(n);assert n in range(1024,1537,16)
 todo=[i for i in range(100) if i%size==rank and not (folder/f'episode-{i:03d}.json').exists()]
 if not todo:return
 model=RecurrentPPO.load(source(n),device='cuda')
 assert model.num_timesteps==n*UNIT
 time.sleep(1.2*rank)
 env=CityV5PPO(folder/f'sim-{rank}-{os.getpid()}','val')
 try:
  print('V5 VAL100',n,rank,len(todo),'horizon',H,'bank',env.bank_sha256,flush=True)
  for i in todo:
   r=trial(env,model,i)
   assert r['success']==(r['safe_complete'] and round(H*r['etr'])>=MIN_FRAMES)
   r.update(model_sha256=sha,bank_sha256=env.bank_sha256,round=n)
   emit(folder/f'episode-{i:03d}.json',r)
   print(n,'VAL',i,r['route_mode'],r['steps'],int(r['success']),round(r['etr'],4),flush=True)
 finally:env.close()
if __name__=='__main__':run(*map(int,sys.argv[1:]))
