"""C56: source-only private single-card attempt; no retry or published weights."""
import argparse,ctypes,hashlib,json,os,signal,sys,time,traceback
from pathlib import Path
if __package__:
    from . import c52_encoder_probe as gate
else:
    import c52_encoder_probe as gate

RUN='e2e20261210c56';ROOT=Path('/home/h3-convrot-i8-'+RUN)
P52='e32381752c08f33531f90e1c41a98d47949953dd99d6fd75f82fcd4293bf3b48'
P53='8b0a9db93c9ee0ddef5ffbc08c7aef06bc27529239213ffac0383de3fe3cf6dd'

def control(raw52,raw53,p52,p53):
    gate.need(p52==P52 and p53==P53 and hashlib.sha256(raw53).hexdigest()==P53,'prior control identities');gate.check_prior(raw52,p52);r=json.loads(raw53)
    gate.need(r['c52_receipt_sha256']==P52 and r['run_id']=='e2e20261210c53' and r['completed'] is False and r['hidden_states_available'] is False and r['error']=='tensor model parallel group is not initialized' and r['phase']=='real_encoder' and r['callback_location'][-1].startswith('parallel_state.py:get_tp_group:'),'unexpected C53 failure signature')

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',required=True,action='store_true');p.parse_args()
    import run_i8_micro as c
    c.check_private_runtime_root(ROOT,__file__);gate.need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong launch marker');c.write_new(ROOT/'attempt.json',gate.packed({'run_id':RUN,'pid':os.getpid()}));signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='lease',scope='private TP1 plain allocation and original Qwen implementation with FP16 diagnostic storage; not stock CUDA, no distributed group or persistent activation',runtime={},hidden_states_available=False,payloads_verified=False,production_admitted=False,cuda_compared=False,full_clip=False);st=time.perf_counter()
    try:
        from round43_guard import verified
        guard=verified(ROOT,'c56');gate.need(guard() is True,'invalid lease');r['phase']='control_receipts';root53=Path('/home/h3-convrot-i8-e2e20261210c53');gate.need(c.private_dir(gate.ROOT52) and c.private_dir(root53),'prior control root');control(c.read_small(gate.ROOT52/'receipt.json',1<<20,private=True),c.read_small(root53/'receipt.json',1<<20,private=True),os.environ.get('H3_C52_RECEIPT_SHA256'),os.environ.get('H3_C53_RECEIPT_SHA256'));r.update(c52_receipt_sha256=P52,c53_receipt_sha256=P53,caps=dict(gate.CAPS))
        r['phase']='source_audit';r['source_sha256']={}
        for file,pin in {**gate.SOURCES,'c52_encoder_probe.py':'8afc9e599a5ee0714a06ac09bad67f0141e96f3ae76428ca65e7eea694ee4210','plain_tp1_encoder.py':'c0306e5ee5cdb8ad6f01d8a0ffaa3be27ddef86ee183b101957cd8cfd7a57694'}.items():
            h=c.digest(c.read_small(ROOT/file,1<<20,private=True));r['source_sha256'][file]=h;gate.need(h==pin,'unexpected source '+file)
        r['phase']='runtime';so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';gate.need(c.digest(c.read_small(so,4<<20))==gate.GOMP,'libgomp identity');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        def case(t,*args):
            import plain_tp1_encoder as plain
            try:
                gate.need(guard() is True,'expired handoff');t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});plain.execute(t,guard,r,gate.CAPS)
            except BaseException as exc:
                r.update(callback_error_type=type(exc).__name__,callback_error=str(exc)[:700],callback_location=[f'{Path(frame.filename).name}:{frame.name}:{frame.lineno}' for frame in traceback.extract_tb(exc.__traceback__)[-9:]]);raise
        c.with_checked_runtime(r['runtime'],c.SDK.resolve(strict=True),case);gate.need(guard() is True and r['runtime'].get('process_math_modes_restored') is True,'restoration/lease failed');r.update(completed=True,phase='verified_diagnostic_hidden')
    except Exception as exc:
        r.update(error_type=r.get('callback_error_type',type(exc).__name__),error=r.get('callback_error',str(exc)[:700]));c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    r['elapsed_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',gate.packed(r));return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
