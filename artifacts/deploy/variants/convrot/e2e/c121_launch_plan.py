"""Controller-only packaging of the C119 negative + C113 positive recovery case.

No target access, execution, lease creation or model import. Direct parents
remain immutable; only the flat registry changes per case. The target separately
checks original receipt/gate bytes and original on-device objects before loading.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
if __package__:
    from . import c112_launch_plan as source
else:
    import c112_launch_plan as source

FIXED='fa2449a35c4de41166a03b3d5c83249450634a8a78b3561b43a15624cc8d1db8'
OLD='9e06eccea41ee48af582d5998c497046673650bc7e3e9e7a6b6ef786bb0b8925'
QUAL='8f2a71b402c44ab704d74fe1950cf98779b3aeb188dbd2abc54dc903b09c6240'
ADMISSION='209439e8d8464a709bd0c499db74b9cd3b1c9e0aeec62b537f23285e0f62cc40'
WORKER='c121_request_fused_steps.py'

def prepare(cases,root,worker_pin):
    root=Path(root);p=source.validate(cases,root);expected=set(cases.files('c119'))|set(cases.files('c113'));names=expected|{WORKER,'c121-admission.json'};source.need(len(expected)==86 and len(names)==88 and set(cases.files('c121'))==names and len(cases.files('c121'))==len(names),'C121 needs exact case union')
    source.need((cases.parent('c121'),cases.CASES['c121'][:3])==('e2e20261210c121',('c121_request_fused_steps',2100,2240)) and cases.comment('c121').isdecimal() and cases.comment('c121') not in {cases.comment(k) for k in cases.CASES if k!='c121'},'incorrect C121 registration')
    hashes={n:source.sha(source._read(source.source_path(root,n),131072)) for n in sorted(names)};fixed={n:hashes[n] for n in expected if n!='round43_cases.py'};h=source.sha((json.dumps(fixed,sort_keys=True,separators=(',',':'))+'\n').encode());source.need(h==FIXED and all(hashes[n]==v for n,v in p['sources'].items()) and hashes[WORKER]==worker_pin and hashes['c121-admission.json']==ADMISSION,'changed inherited code, plan, or C121 worker')
    for key,pin in (('c119',OLD),('c113',QUAL)):
        b=source._read(root/('ts58_'+key+'_20261210.json'),262144);source.need(hashlib.sha256(b).hexdigest()==pin,'changed original '+key);doc=source._object(b)
        if key=='c119':source.need(doc['completed'] is False and doc['actual_positive_model_returns']==doc['sampler_updates']==1 and doc['phase']=='prefix' and doc['error']=='layer-specific tree oracle failed' and doc['steps'][1]['walk']['layers'][-1]['index']==37,'not the original numerical rejection')
        else:source.need(doc['completed'] is True and doc['actual_full_returns']==4 and doc['phase']=='two_audits_two_matched_single_observations','wrong historical fusion control')
    return hashes, frozenset(n for n in names if n.endswith('.json')),source.extras(root)
