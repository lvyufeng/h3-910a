"""Read-only closure for the first persistent-store native request prefix.

Inherits C121's fully pinned transport and producer environment. Match its *real*
success, distinct returned state and quarantine before packaging four-step code.
The worker must still verify the original gate on the leased target.
"""
from pathlib import Path
if __package__:
    from . import c121_launch_plan as prior
else:
    import c121_launch_plan as prior

WORKER='c123_native_prefix.py'
PLAN='c123-admission.json'
PLAN_SHA='2a169e53110b15a96470def6d171d83c5114eea6af44948e37aea78cd7e19d08'
C121='dab4b857c3ab4b51d42bf10ad5a92441b1c9c2ceb62fcbe7086127bed19ea44b'
C121_GATE='49dd0a0c13023056621d04796140c4b7f7faf0e66d713b8c7272bccf0cc93cd1'
C121_WORKER='6864c983241cbaac6384f18d054b6c82fe7fb9758bdd0966a458204e5feef3f2'
source=prior.source


def prepare(cases,root,worker_pin):
    root=Path(root);parent,metadata,env=prior.prepare(cases,root,C121_WORKER)
    entry='c123'; names=(*parent,WORKER,PLAN)
    source.need(len(names)==len(set(names))==90 and set(names)==set(cases.files(entry)) and len(cases.files(entry))==90,'wrong persistent-store manifest')
    source.need(cases.CASES[entry][:3]==('c123_native_prefix',2100,2240) and cases.parent(entry)=='e2e20261210c123' and cases.comment(entry).isdecimal() and cases.comment(entry) not in {cases.comment(k) for k in cases.CASES if k!=entry},'C123 must have a distinct preregistration')
    az=source._read(root/PLAN,4096);pw=source.sha(source._read(root/WORKER,131072));doc=source._object(az)
    source.need(pw==worker_pin and source.sha(az)==PLAN_SHA and doc['c121_original']=={'receipt':C121,'gate':C121_GATE} and (doc['steps'],doc['replay_steps'],doc['store'])==(4,2,'one-10-plus-1'),'wrong C123 source or plan')
    receipt=source._read(root/'ts58_c121_20261210.json',262144);source.need(source.sha(receipt)==C121,'unbound C121 evidence');r=source._object(receipt)
    source.need(r['request_sha256']==doc['request_sha256'] and r['completed'] is True and r['actual_positive_model_returns']==r['sampler_updates']==2 and r['generation_nfe'] is None and r['runtime']['process_math_modes_restored'] is True and not r['full_clip'],'not the accepted C121 prefix');z=r['steps'][1];w=z['walk'];source.need(z['next_step_index']==2 and (w['raw_c79_consumed'],w['raw_c79_quarantined'],w['raw_c109_consumed'],w['raw_c109_poison'],w['int8_launches'])==(37,1,13,13,2600),'incomplete second evaluation');return {**parent,PLAN:PLAN_SHA,WORKER:pw}, metadata|{PLAN}, env
