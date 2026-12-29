from pathlib import Path as P
import tarfile,os,hashlib,json,time,numpy as np,subprocess as sp,io
root=P('archive/raw')
def sha(b):return hashlib.sha256(b).hexdigest()
def register(out):
 print(out.name,out.stat().st_size,sha(out.read_bytes()),flush=True)
def add(tar,name,b):
 h=tarfile.TarInfo(name);h.size=len(b);h.mode=0o644;tar.addfile(h,io.BytesIO(b))
def pack(name,items,mode='w'):
 out=root/name
 if out.exists():return register(out)
 f=out.with_suffix('.tmp')
 with tarfile.open(f,mode,**({'compresslevel':3} if mode=='w:gz' else {})) as tar:
  for k,b in items:add(tar,k,b)
 f.rename(out);register(out)
def raw(files):
 return ((str(f),f.read_bytes()) for f in files)
def enc(files):
 idx={}
 for f in files:
  b=f.read_bytes()
  data=np.frombuffer(b,np.uint8).reshape(-1,3,224,224).transpose(0,2,3,1).tobytes()
  ff=['ffmpeg','-hide_banner','-loglevel','error','-threads','1']
  payload=sp.run(ff+['-f','rawvideo','-pix_fmt','rgb24','-s','224x224','-r','20','-i','-','-c:v','libx264rgb','-crf','0','-threads','1','-preset','veryfast','-f','h264','-'],input=data,stdout=sp.PIPE,check=True).stdout
  dec=sp.run(ff+['-f','h264','-i','-','-f','rawvideo','-threads','1','-pix_fmt','rgb24','-'],input=payload,stdout=sp.PIPE,check=True).stdout
  assert dec==data
  idx[str(f)]={'sha256':sha(b),'frames':len(b)//150528}
  yield str(f)+'.h264',payload
 yield 'index.json',json.dumps(idx).encode()
pack('depth.tar',raw(sorted(P('depth').glob('*.npz'))))
pack('heatmaps.tar.gz',raw(sorted(P('attention').glob('*npz'))),'w:gz')
pack('intervene.tar.gz',raw(sorted(P('intervene').glob('*npz'))),'w:gz')
for i in range(0,100,20):
 files=[P('counterfactual')/(str(k)+'.npz') for k in sorted(int(f.stem) for f in P('counterfactual').glob('*.npz'))[i:i+20]]
 pack('counterfactual-%02d.tar.gz'%(1+i//20),raw(files),'w:gz')
for split in ['train','val']:
 files=sorted(P('features').glob(split+'-*.npz'))
 pack('features-'+split+'.tar.gz',raw(files),'w:gz')
 files=sorted(P('rgb').glob(split+'-*.dat'))
 for j in range(0,len(files),8):
  pack('rgb-%s-%02d.tar'%(split,j//8+1),enc(files[j:j+8]))
print('DONE',flush=True)
