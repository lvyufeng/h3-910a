"""Controller checks for the C124 observation, never a lease or launch by itself."""
from pathlib import Path

if __package__:
    from . import c123_launch_plan as parent, c124_readonly_site as site
else:
    import c123_launch_plan as parent, c124_readonly_site as site

source=parent.source
C123='f290e258a29dd12797dcbcd0120048faad26a982c5df660ca845fa708c187294'
PINS={
    'c124_abs_envelope.py':'aff8fed7bf61ca47ec2ee2d9d68c602d81068c68ce9434b8834fd136870bdd3b',
    'c124_readonly_site.py':'f236bd0a5b1158c9101f9e0eadd9e773b1d30308dc95967ce7327af4ff971c4a',
    'c124_probe.py':'aadebaabd38b06dc60ad7d59c5d471271291cac1013c1097d995b76463f71ab4',
}
P194B='2ef237889b61f321cad0624ebdc2a707f631f2f18a7132afbaa421b724eea801'


def prepare(cases,root):
    root=Path(root)
    need=source.need
    entry=cases.CASES['c124']
    need(cases.parent('c124')==site.RUN=='e2e20261210c124' and
         cases.comment('c124')==site.COMMENT=='7648325508' and
         site.COMMENT not in {cases.comment(k) for k in cases.CASES if k!='c124'} and
         entry[:3]==('c124_probe',2100,2240),'C124 registration')
    base,metadata,env=parent.prepare(cases,root,C123)
    def read(name):
        return source._read(root/name,131072)
    gate,_,_=site.history(read('execution-gate.json'),read('ts58_c123_20261210.json'),
                          [read('walk-%d.json'%i) for i in range(3)])
    need(set(gate['sources'])==set(base) and all(base[n]==pin for n,pin in gate['sources'].items()
         if n!='round43_cases.py'),'different C123 execution dependencies')
    # This is a prerequisite for investigating the math only. Neither its
    # PremiumA worker nor any host credentials/results enter the payload.
    stress=site.original(read('ts194_p194b_20261212.json'),P194B)
    need(stress['completed'] is True and not stress['model_loaded'] and
         stress['sources']['c124_abs_envelope.py']==PINS['c124_abs_envelope.py'] and
         stress['cases']['cancel_last']['legs']['B']['passed'] is False,'wrong stress control')
    need(all(source.sha(read(name))==pin for name,pin in PINS.items()),'modified C124 source')
    result={**base,**PINS}
    files=tuple(cases.files('c124'))
    need(len(result)==len(files)==93 and set(files)==set(result) and
         len(entry[3])==len(set(entry[3]))==82 and
         set(entry[3])=={n[:-3] for n in result if n.endswith('.py')} and
         metadata=={n for n in result if n.endswith('.json')},'C124 manifest mismatch')
    return result,metadata,env
