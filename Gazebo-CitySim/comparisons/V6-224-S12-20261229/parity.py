from run import *
e=PP(P("sim/parity").resolve())
try:
 model=loadmodel("ppo",e)
 trial(e,'ppo',model,74,P('logs/replay.npz'),False)
 a=np.load('logs/replay.npz');b=np.load('results/ppo-C-val/74.npz')
 print(a['trace'].shape,b['trace'].shape,'maxdelta',np.max(abs(a['trace']-b['trace'])), 'identical clock',np.array_equal(a['tim'],b['tim']))
finally:e.close()
