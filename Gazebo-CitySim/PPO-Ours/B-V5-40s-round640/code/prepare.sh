#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
test "$(hostname)" = autodl-container-8a2a41bee2-bac29367
echo 'dc83c71b08e709636ab8fcf8b5b86dd8ca8186651aeaf14db13b9cba997829e7  uploads/ppo-github.tgz' | sha256sum -c -
echo '8431ca82cf9d1cde00f09012c26ed1dd5784d6bca9c6e866eeb924a3438d5dd3  uploads/extra.tar.gz' | sha256sum -c -
echo '379034bd25f65da65865ad02258701fb0b082b2d021d454c6a4dc340cbc7e4b1  uploads/v5.tar' | sha256sum -c -
mkdir v5 restored
tar -xf uploads/v5.tar -C v5 --no-same-owner
(cd v5 && sha256sum --quiet -c checks/V5-SHA256SUMS)
echo 'V5 frozen data and code OK'
cd restored
tar -xzf ../uploads/ppo-github.tgz --no-same-owner
tar -xzf ../uploads/extra.tar.gz --no-same-owner
sha256sum --quiet -c extra-SHA256SUMS
base="$PWD/results/gz-f5-zeroshot-2KITAM"
for p in preview test_jde.py F5.sdf;do ln -s "$base/$p" "citysim-source/$p"; done
ln -s "$base/urban/delivery" citysim-source/urban/delivery
cd ..
. ./env.sh
cd "$baseB"
sed "s|/root/autodl-tmp/results/gz-f5-zeroshot-2KITAM|$work|g" PROVENANCE.sha256 | sha256sum -c -
sha256sum -c CITY_B_FROZEN_ATTEMPT2.sha256
echo '2802f8cbbab855f9c88cab736ad2263399102a03a97376b7af00e79d84be4a1f  train-ppo/final.zip' | sha256sum -c -
cd "$runroot"
"$py" -B - <<'PY'
import sys,os,hashlib,json,zipfile
from pathlib import Path
base=Path("restored")
index=json.loads((base/'SHA256-INDEX.json').read_text())
n=0
for k,rec in index.items():
 f=base/k
 if f.is_file():
  assert hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256'],k
  n+=1
print('Files checked',n)
with zipfile.ZipFile(base/'citysim-b/train-ppo/final.zip') as z:
 assert 'policy.optimizer.pth' in z.namelist()
 meta=json.loads(z.read('data'))
 print({k:meta[k] for k in ['num_timesteps','n_envs','n_steps','learning_rate','_n_updates','batch_size','n_epochs','target_kl']})
 assert meta['num_timesteps']==1048576 and meta['n_envs']==8 and meta['learning_rate']==.0001
import cityb,train,torch,sb3_contrib
assert torch.cuda.is_available()
print('Runtime:',torch.__version__,sb3_contrib.__version__,torch.cuda.get_device_name(0))
print('READY')
PY
