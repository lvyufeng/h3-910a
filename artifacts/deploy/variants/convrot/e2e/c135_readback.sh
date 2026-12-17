#!/bin/bash
# C135 post-run read-back: fetch the originals the launcher does not pull, then run the
# offline C135 review. Never launches anything.
set -eu
cd /home/lvyufeng/Project/h3-910a/.agents/worktrees/dsh-f6ba9715-28a0/artifacts/deploy/variants/convrot/e2e
R=ts58_c135_20261210.json
ROOT=/home/h3-convrot-i8-e2e20261210c135
D=c135_readback_20261217
for _ in $(seq 1 156); do
  [ -f "$R" ] && break
  sleep 5
done
echo "receipt_present=$([ -f "$R" ] && echo yes || echo no) at $(date -u +%H:%M:%SZ)"
mkdir -m 700 -p "$D"
if [ -f "$R" ]; then
  for f in execution-gate.json walk-0.json walk-1.json walk-2.json walk-3.json \
           complete-step-0.json complete-step-1.json complete-step-2.json complete-step-3.json \
           attempt.json private-error.txt; do
    info=$(ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && if test -f $f && test ! -L $f; then stat -c %s $f; else echo missing; fi")
    if [ "$info" = missing ]; then
      echo "$f missing (optional or error)"
      continue
    fi
    ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && /bin/cat $f" > "$D/$f"
    got=$(stat -c %s "$D/$f")
    echo "$f remote=$info local=$got"
    test "$info" = "$got"
  done
  sha256sum "$D"/execution-gate.json "$D"/walk-*.json "$R"
  PYTHONPATH="$PWD:$PWD/.." python3 -B -S - <<'PY'
import hashlib, json, pathlib
D = pathlib.Path('c135_readback_20261217')
import c135_receipt as v
gate = (D / 'execution-gate.json').read_bytes()
receipt = pathlib.Path('ts58_c135_20261210.json').read_bytes()
walks = [(D / f'walk-{i}.json').read_bytes() for i in range(4)]
steps = [(D / f'complete-step-{i}.json').read_bytes() for i in range(4)]
pin = lambda b: hashlib.sha256(b).hexdigest()
summary = v.validate(gate, receipt, walks, steps, gate_pin=pin(gate), receipt_pin=pin(receipt),
                     walk_pins=[pin(x) for x in walks])
print('VALIDATED', json.dumps(summary, sort_keys=True))
PY
else
  echo '--- remote log tail ---'
  ssh -o BatchMode=yes -o ConnectTimeout=12 ts-58 "cd $ROOT && tail -c 20000 log/native.log" | tail -60
fi
echo "readback done $(date -u +%H:%M:%SZ)"
