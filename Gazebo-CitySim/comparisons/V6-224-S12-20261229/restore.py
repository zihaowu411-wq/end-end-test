"""Restore selected lossless data bundles in a trusted copy of this experiment."""
import hashlib,json,os,subprocess,tarfile,sys
from pathlib import Path as P
import numpy as np
os.chdir(P(__file__).resolve().parent)
def check(b,sha):
 if hashlib.sha256(b).hexdigest()!=sha:raise ValueError('data integrity check failed')
def verify():
 for p,d in json.loads(P('MANIFEST.json').read_text())['files'].items():
  h=hashlib.sha256()
  with open(p,'rb') as f:
   for b in iter(lambda:f.read(1048576),b''):h.update(b)
  if h.hexdigest()!=d['sha256']:raise ValueError(p+' checksum mismatch, check Git LFS')
 print('All archive hashes verified.')
def restore(src):
 with tarfile.open(src,'r:*') as t:
  frames=json.load(t.extractfile('index.json')) if src.name.startswith('rgb-') else {}
  for m in t:
   if m.name=='index.json':continue
   f=P(m.name)
   if not m.isfile() or f.is_absolute() or '..' in f.parts or f.parts[0] not in {'rgb','depth','intervene','features','attention','counterfactual'}:raise ValueError(m.name)
   b=t.extractfile(m).read()
   if f.suffix=='.h264':
    f=f.with_suffix('')
    pixels=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','h264','-i','-','-f','rawvideo','-pix_fmt','rgb24','-'],input=b,capture_output=True,check=True).stdout
    b=np.frombuffer(pixels,np.uint8).reshape(frames[str(f)]['frames'],224,224,3).transpose(0,3,1,2).tobytes()
    check(b,frames[str(f)]['sha256'])
   f.parent.mkdir(parents=True,exist_ok=True)
   if f.exists():check(f.read_bytes(),hashlib.sha256(b).hexdigest())
   else:f.write_bytes(b)
 print('Restored',src)
if __name__=='__main__':
 verify()
 if '--extract' in sys.argv:
  for a in sorted(P('raw').glob('*.tar*')):restore(a)

