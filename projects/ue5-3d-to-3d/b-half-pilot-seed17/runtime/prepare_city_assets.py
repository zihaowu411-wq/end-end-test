from pathlib import Path
import hashlib, stat, zipfile, shutil, subprocess
p=Path('/root/autodl-tmp/ue5-3d-to-3d-v1.2')
assets=p/'packages'
dest=Path('/tmp/ue5-cityenviron-v12-p48259')/'cityenviron'
expected=[
('CityEnviron-Linux-1.1.0.zip.001',1887436800,'fb4d1db03e38a13dab0403c606509724da630de63073948ebbe921aba1bc611a'),
('CityEnviron-Linux-1.1.0.zip.002',1592614383,'813e870b51fb50a835ec1c7d0a817ab98a86b765cfc43fa46cf3f9f0494101e8')]
def digest(f):
 h=hashlib.sha256()
 with f.open('rb') as s:
  while b:=s.read(8*1024**2):h.update(b)
 return h.hexdigest()
for n,size,sha in expected:
 f=assets/n
 if f.stat().st_size!=size or digest(f)!=sha:raise RuntimeError('Invalid asset: '+n)
 print('verified',n,flush=True)
if dest.exists():raise RuntimeError('Extraction directory already exists; inspect before retrying')
combined=assets/'cityenviron-verified-combined.zip'
if combined.exists(): raise RuntimeError('Combined zip already exists; verify before retrying')
with combined.open('xb') as out:
 for n,*_ in expected:
  with (assets/n).open('rb') as inp:shutil.copyfileobj(inp,out,length=8*1024**2)
with zipfile.ZipFile(combined) as z:
 names=z.infolist()
 assert names, 'Empty archive'
 for v in names:
  path=Path(v.filename)
  if path.is_absolute() or '..' in path.parts or '\\' in v.filename or stat.S_ISLNK(v.external_attr>>16):
   raise RuntimeError('Unexpected unsafe path in verified archive: '+str(v.filename))
 needed=sum(v.file_size for v in names)
 if shutil.disk_usage(dest.parent).free < needed + 1024**3:raise RuntimeError('Not enough extraction space')
 print('validated archive entries',len(names),'extract bytes',needed,flush=True)
dest.mkdir(mode=0o755)
subprocess.run(['/usr/bin/unzip','-q',str(combined),'-d',str(dest)],check=True)
shell=[str(x) for x in sorted(dest.rglob('*.sh')) if 'cityenviron' in x.name.lower()]
print('candidate launch scripts',*shell,sep='\n',flush=True)
if not shell: raise RuntimeError('No launch script matching CityEnviron; inspect package layout')
(p/'reports'/'cityenviron-extracted.txt').write_text('\n'.join(shell)+'\n')
