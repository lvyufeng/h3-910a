"""C124: read-only inspection of the precise C123 pre-attention refusal.

Never a replacement for domain(), never returns a tensor, never launches FA.
The signed scores can falsify an envelope but cannot certify a partial sum.
All 56 heads are visited, even if a previous head cannot be certified.
"""
from hashlib import sha256
import json
import math
import time

if __package__:
    from . import c124_abs_envelope as env
else:
    import c124_abs_envelope as env

need = env.need
RUN = 'e2e20261210c124'
COMMENT = '7648325508'
MODEL = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
REQUEST = '868ff31c3f8a699d43aaa91e0f7199c651ec858538a4b0dad61c3c4c6b3cafb1'
ENTRY = 'f091ef2fce982cde3e72f966075445bf6c6f4ea395f6b84b0d7e63ccbd941bb5'
OLD_GATE = '7c7ffd0133fa42d78a7e7015702280b7574bf490c5afb2548b21a6ca0e4dff31'
OLD_RECEIPT = '202c0e3a4cd0cd0eb31bac1df1aa848fe3ca1545a33eaafb2d98764a25fafc68'
OLD_WALKS = ('306f79c4b2e544634f167abfd54ca9eb4492a64de5f838967f7acf4e635cca7f',
             '53a9f3915bb0f83346e9016352b777d77b4e193e8942fdd4835bccf28361040e',
             'c5d7598e6b419bbfa3daffbf9b8a7f356720c49427d02f121db317baeea9a509')
ERROR = 'uncertified C79 domain before raw launch: head=11 query_tile=8 key_tile=7 upper=17785.81717553994 limit=16384'
TOTAL_SIGNED = 56 * 12992 * 12990


def original(data, pin):
    need(type(data) is bytes and sha256(data).hexdigest() == pin, 'C123 original bytes changed')
    return json.loads(data)


def history(gate, receipt, walks):
    """Pin the negative and the two full plus one partial walks, not activations."""
    g = original(gate, OLD_GATE)
    r = original(receipt, OLD_RECEIPT)
    ws = [original(data, pin) for data, pin in zip(walks, OLD_WALKS, strict=True)]
    need(g['run_id'] == r['run_id'] == 'e2e20261210c123' and g['scope']=='convrot_ts58_card0_c123'
         and len(g['sources'])==90 and r['model_hash']==MODEL and r['request_sha256']==REQUEST
         and r['completed'] is False and r['completed_clips']==0 and r['generation_nfe'] is None
         and r['runtime']['process_math_modes_restored'] is True and r['error']==ERROR
         and r['actual_positive_model_returns']==r['sampler_updates']==2, 'wrong C123 negative')
    for i,(step,walk) in enumerate(zip(r['steps'],ws,strict=True)):
        key = 'partial_walk_sha256' if i==2 else 'walk_sha256'
        need(step['index']==i and step[key]==OLD_WALKS[i] and len(walk['layers'])==50, 'walk lineage')
    last=ws[2]['layers']
    need(last[48]['output_sha256']==last[49]['input_sha256']==ENTRY and last[49]['index']==49 and
         set(last[49])=={'index','input_sha256','domain'} and last[49]['domain']['certified'] is False,
         'wrong refusal coordinate')
    return g, r, ws


def refusal(cert,t,scaled,k,guard,expected):
    """Only consume the exact, originally observed negative. No blanket fallback."""
    report={}
    try:
        cert.certify(t,scaled,k,guard,report,live=env.LIVE)
    except ValueError as exc:
        if str(exc)!=ERROR or report!=expected or report.get('certified') is not False:
            raise
        return report
    raise ValueError('C92 negative not reproduced')


def signed_scan(read, check, head):
    """Reduce every score slab to two scalars; don't drop either padded query."""
    ranges=[]
    witness=None
    for start,end in env.TILES:
        check()
        focus = head==11 and start==8*env.TILE
        lo,hi,part = read(start,end,focus)
        need(all(type(x) is float and math.isfinite(x) for x in (lo,hi)) and lo<=hi,'bad signed extrema')
        if focus:
            need(type(part) is list and len(part)==2 and all(type(x) is float for x in part)
                 and lo<=part[0]<=part[1]<=hi,'missing original tile pair')
            witness=part
        else:
            need(part is None,'unexpected tile pair')
        ranges.append([lo,hi])
    check()
    return dict(tiles=len(ranges),minimum=min(x[0] for x in ranges),maximum=max(x[1] for x in ranges),
                extrema_sha256=sha256(json.dumps(ranges,allow_nan=False).encode()).hexdigest(),tile_8_7=witness)


def audit_heads(inspect_head,check):
    rows=[]
    for i in range(env.HEADS):
        check()
        row=inspect_head(i)
        need(type(row['head']) is int and row['head']==i and row['signed']['tiles']==13,'head coverage')
        lo,hi=row['signed']['minimum'],row['signed']['maximum']
        bound=row['proof']
        need(math.isfinite(lo) and math.isfinite(hi) and lo<=hi and
             math.isfinite(bound['upper']) and 0<=bound['upper'] and
             max(abs(lo),abs(hi))<=bound['upper'],'measured score contradicts proof')
        need(bound['passed'] is (bound['upper']<=env.LIMIT),'inconsistent proof decision')
        need(row['proof']['rows']==env.N and row['proof']['live']==env.LIVE,'incomplete geometry')
        rows.append(row)
    check()
    signed_calls=sum(x['signed']['tiles'] for x in rows)
    need(len(rows)==56 and signed_calls==728 and len(rows)*env.N*env.LIVE==TOTAL_SIGNED,
         'incomplete all-head signed scan')
    failed=[x['head'] for x in rows if x['proof']['passed'] is not True]
    return dict(heads=rows,unresolved=failed,all_bounds_within_limit=not failed,
                absolute_mm=sum(len(x['proof']['reductions']) for x in rows),signed_mm=signed_calls,
                signed_elements=TOTAL_SIGNED,limit=env.LIMIT,minimum=min(x['signed']['minimum'] for x in rows),
                maximum=max(x['signed']['maximum'] for x in rows),
                largest_upper=max(x['proof']['upper'] for x in rows),
                extra_channel_extrema_bytes=2*env.HEADS*env.D*4)


def inspect(t,op,q,k,v,pad,expected,previous,deadline):
    """Only called in the checked singleton runtime at the pinned QKV boundary."""
    cert=previous.fused.base
    wide=previous.fused.q100.wide
    need((cert.LIMIT_QK,cert.D,cert.TILE,cert.UNIT,cert.OPS)==(16384,128,1024,1<<24,272), 'C92 constants')
    wide._runtime(t,op.guard)
    def check():
        need(op.guard() is True and time.monotonic()<deadline-15 and t.npu.current_device()==0 and
             int(t.npu.current_stream().npu_stream)==op.stream, 'expired or changed stream')
    check()
    need(pad==2 and all(tuple(z.shape)==(1,56,12992,128) and z.is_contiguous() and z.dtype==t.float16 and
                         z.device==t.device('npu:0') and bool(z.isfinite().all()) for z in (q,k,v)), 'bad QKV')
    mem=previous.ls._memory(t,512<<20,previous.ref.RESERVE,previous.ref.LIMIT)
    scaled=(q*previous.core.raw.q65.SCALE).contiguous()
    need(scaled.dtype==t.float16 and scaled.device==q.device and bool(scaled.isfinite().all()),'scaled Q')
    t.npu.synchronize()
    start=time.monotonic()
    negative=refusal(cert,t,scaled,k,op.guard,expected)
    t.npu.synchronize(); begin=time.monotonic()

    def per_head(i):
        qh=scaled[0,i]; kh=k[0,i,:env.LIVE]
        cq=cert.maxima(qh,env.N); ck=cert.maxima(kh,env.LIVE)
        exact=cert.channel_total(cq,ck)
        coarse=cert.cube_bound(exact)
        if i==11:
            need(cert.upfloat(coarse)==negative['head_channel_upper_seen'],'changed head 11 maxima')
        kt=kh.T.contiguous()
        def signed(a,b,focus):
            scores=wide._mm(t,qh[a:b],kt)
            need(bool(scores.isfinite().all()),'non-finite signed score')
            pair=None
            if focus:
                part=scores[:,7*env.TILE:8*env.TILE]
                pair=[float(part.amin().item()),float(part.amax().item())]
            return float(scores.amin().item()),float(scores.amax().item()),pair
        actual=signed_scan(signed,check,i)
        if coarse<=env.LIMIT:
            proof=dict(method='channel',upper=cert.upfloat(coarse),passed=True,rows=env.N,live=env.LIVE,
                       reductions=[],query_tiles=0)
        else:
            a=qh.abs(); bt=kt.abs()
            def largest(left,right):
                z=wide._mm(t,left,right)
                need(bool(z.isfinite().all()) and bool((z>=0).all()),'invalid absolute product')
                return float(z.amax().item())
            def one(side):
                if side=='q':
                    return largest(a,bt.amax(dim=1,keepdim=True).repeat(1,16).contiguous())
                return largest(a.amax(dim=0,keepdim=True).repeat(16,1).contiguous(),bt)
            proof=env.refine(float(max(cq)),float(max(ck)),one,lambda u,w:largest(a[u:w],bt),check)
        return dict(head=i,channel_units2=str(exact),qmax=float(max(cq)),kmax=float(max(ck)),
                    proof=proof,signed=actual)

    report=audit_heads(per_head,check)
    t.npu.synchronize(); stop=time.monotonic()
    restored=refusal(cert,t,scaled,k,op.guard,expected)
    t.npu.synchronize(); end=time.monotonic(); check(); wide._runtime(t,op.guard)
    need(restored==negative and t.npu.max_memory_reserved(0)<=previous.ref.LIMIT,'restoration or memory')
    report.update(original=negative,restored=restored,original_negative_s=begin-start,
                  audit_s=stop-begin,restored_negative_s=end-stop,memory_before=mem,
                  peak_reserved_walk=t.npu.max_memory_reserved(0),attention_enqueued=False)
    return report
