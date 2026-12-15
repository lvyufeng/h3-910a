#!/bin/bash
# C124 post-run read-back: fetch the four originals the launcher does not pull,
# then run the offline C128 review. Never launches anything.
set -eu
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
R=ts58_c124_20261210.json
ROOT=/home/h3-convrot-i8-e2e20261210c124
D=c124_readback_20261215
for _ in $(seq 1 156); do
  [ -f "$R" ] && break
  sleep 5
done
echo "receipt_present=$([ -f "$R" ] && echo yes || echo no) at $(date -u +%H:%M:%SZ)"
mkdir -m 700 -p "$D"
if [ -f "$R" ]; then
  for f in execution-gate.json walk-0.json walk-1.json walk-2.json; do
    size=$(ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && test -f $f && test ! -L $f && stat -c %s $f")
    ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && /bin/cat $f" > "$D/$f"
    got=$(stat -c %s "$D/$f")
    echo "$f remote=$size local=$got"
    test "$size" = "$got"
  done
  sha256sum "$D"/execution-gate.json "$D"/walk-*.json "$R"
  python3 -B -S - <<'PY'
import hashlib, json, pathlib, sys
sys.path.insert(0, '.')
import c128_receipt as v
D = pathlib.Path('c124_readback_20261215')
gate = (D / 'execution-gate.json').read_bytes()
walks = [(D / f'walk-{i}.json').read_bytes() for i in range(3)]
receipt = pathlib.Path('ts58_c124_20261210.json').read_bytes()
pin = lambda b: hashlib.sha256(b).hexdigest()
diag = v.validate(gate, receipt, walks, gate_pin=pin(gate), receipt_pin=pin(receipt))
r = json.loads(receipt)
print('VALIDATED', json.dumps({k: r.get(k) for k in
      ('run_id', 'completed', 'phase', 'disposition', 'wall_s', 'error')}))
print('all_bounds_within_limit', diag.get('all_bounds_within_limit'))
print('diagnostic_keys', sorted(diag))
PY
else
  echo '--- remote log tail ---'
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tail -c 20000 log/native.log" | tail -60
fi
echo "readback done $(date -u +%H:%M:%SZ)"
