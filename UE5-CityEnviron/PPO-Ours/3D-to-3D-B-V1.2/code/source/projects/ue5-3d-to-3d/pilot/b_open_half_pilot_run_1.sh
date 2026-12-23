set -eu
cd /root/autodl-tmp/ue5-3d-to-3d-v1.2
d=runtime/stage-b-interface-draft-2
t=/tmp/ue5-cityenviron-v12-p48259
r=reports/cityenviron-b-open-half-pilot-seed17-run-1
bin="$t/cityenviron/CityEnviron-Linux-1.1.0/CityEnviron/Binaries/Linux/CityEnviron-Linux-Shipping"
test -x "$bin"
test -r "$1"
[[ "$1" == reports/cityenviron-b-open-half-release-1/permit.json ]]
if ps -eo comm | grep -q '^CityEnviron'; then exit 13; fi
python3 -c 'import socket; a=[socket.socket() for _ in range(6)]; [s.bind(("0.0.0.0",p)) for s,p in zip(a,range(8989,8995))]'
mkdir "$r"
pids=()
trap 'for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done' EXIT
for i in 0 1 2; do
 h="$t/open-pilot-half-run-home-1-$i"; x="$t/open-pilot-half-run-xdg-1-$i"
 mkdir "$h" "$x"
 chown nobody:nogroup "$h" "$x"
 chmod 700 "$h" "$x"
 timeout --kill-after=10s 42h runuser -u nobody -- env HOME="$h" XDG_RUNTIME_DIR="$x" VK_ICD_FILENAMES="$t/nvidia_egl_icd.json" LD_PRELOAD="$t/ue_bind_local.so" "$bin" CityEnviron -RenderOffScreen -nosound -NoVSync -windowed -ResX=320 -ResY=180 -ForceRes -topicsport="$((8989+2*i))" -servicesport="$((8990+2*i))" -stdout >"$r/boot-$i.log" 2>&1 &
 pids+=("$!")
done
export PYTHONPATH="$PWD/runtime/stage-b-policy-inference-1:$PWD/runtime/stage-b-vector-interface-1:$PWD/$d:$PWD/runtime/deployed-d466da1-verified-files/projects/ue5-3d-to-3d"
for i in $(seq 1 40); do
 if grep -q '0100007F:231E .* 0A' /proc/net/tcp && grep -q '0100007F:2320 .* 0A' /proc/net/tcp && grep -q '0100007F:2322 .* 0A' /proc/net/tcp; then break; fi
 for pid in "${pids[@]}"; do kill -0 "$pid"; done
 sleep 1
done
test -r "$1"
timeout --kill-after=20s 40h runtime/venv-stage-b-v1/bin/python -B runtime/stage-b-vector-interface-1/open_pilot_train_3.py "$r" "$1" >"$r/train.log" 2>&1
