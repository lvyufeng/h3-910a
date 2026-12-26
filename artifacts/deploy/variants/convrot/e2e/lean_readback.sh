#!/bin/bash
# C141/C142/C143 post-run read-back: fetch gate, receipt, walks/steps, optional clip,
# then run the offline lean review. Never launches.
set -eu
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
KEY=${1:?usage: lean_readback.sh c141|c142|c143}
case "$KEY" in
  c141) N=3 ;;
  c142) N=49 ;;
  c143) N=49 ;;
  *) echo "unknown key $KEY" >&2; exit 2 ;;
esac
R=ts58_${KEY}_20261210.json
ROOT=/home/h3-convrot-i8-e2e20261210${KEY}
D=${KEY}_readback_20261226
for _ in $(seq 1 156); do
  [ -f "$R" ] && break
  sleep 5
done
echo "receipt_present=$([ -f "$R" ] && echo yes || echo no) at $(date -u +%H:%M:%SZ)"
mkdir -m 700 -p "$D"
EXTRA=""
if [ "$KEY" = c142 ] || [ "$KEY" = c143 ]; then EXTRA="clip.mp4 cache-receipt.json"; fi
FILES="execution-gate.json attempt.json private-error.txt receipt.json $EXTRA $(for i in $(seq 0 $N); do printf 'walk-%s.json complete-step-%s.json ' "$i" "$i"; done)"
if [ -f "$R" ]; then
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tar -czf - \$(for f in $FILES; do test -f \"\$f\" && test ! -L \"\$f\" && printf '%s ' \"\$f\"; done)" | tar -C "$D" --no-same-owner --no-same-permissions -xzf -
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && if test -f log/native.log && test ! -L log/native.log && test \$(stat -c %s log/native.log) -lt 8388608; then /bin/cat log/native.log; fi" > "$D/native.log" || true
  ls -l "$D" | head -20
  sha256sum "$D"/execution-gate.json "$D"/receipt.json "$D"/walk-*.json "$D"/complete-step-*.json 2>/dev/null || true
  sha256sum "$R"
  PYTHONPATH="$PWD:$PWD/.." python3 -B -S - "$KEY" <<'PY'
import hashlib, json, pathlib, sys
key = sys.argv[1]
import c141_receipt as v
D = pathlib.Path(key + '_readback_20261226')
receipt = pathlib.Path('ts58_' + key + '_20261210.json').read_bytes()
clip = D / 'clip.mp4'
summary = v.validate(key, D, 'ts58_' + key + '_20261210.json', clip_path=clip if clip.is_file() else None)
print('VALIDATED', json.dumps(summary, sort_keys=True))
PY
else
  echo '--- remote log tail ---'
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tail -c 20000 log/native.log" | tail -60
fi
echo "readback done $(date -u +%H:%M:%SZ)"
