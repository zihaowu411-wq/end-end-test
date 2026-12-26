from pathlib import Path
import os,sys,torch,train,stable_baselines3,sb3_contrib,gymnasium,cityb,tracking_env,quad_tracking_env
g=Path.cwd()
print('RUNTIME',g,torch.__version__,stable_baselines3.__version__,sb3_contrib.__version__,gymnasium.__version__)
assert stable_baselines3.__version__=='2.7.1' and gymnasium.__version__=='1.2.2' and sb3_contrib.__version__=='2.9.0'
for m in [stable_baselines3,gymnasium,train,cityb,tracking_env,quad_tracking_env]:
    assert Path(m.__file__).resolve().is_relative_to(g),m.__file__
assert not any('dvat' in f.lower() for f in sys.path)
assert Path(os.environ['work'])==g/'assets' and Path(os.environ['runroot'])==g
assert not any(p.is_symlink() for p in g.rglob('*'))
print('ISOLATED',os.environ['PYTHONPATH'])
