"""C72: recheck full-key reference stability before C68's unchanged candidate.
C68 stopped before the candidate. Its original receipt and C65 are immutable.
Only synthetic cases use the analytic population reference instead of demanding
bit-identical FP32 reduction words across processes. Two same-run references
must be bitwise identical in EVERY case. Real rows must still match C65 exactly.
No real arrays cross the host boundary. No kernel builds or learned changes.
"""
import argparse,ctypes,hashlib,json,os,signal,sys,time,traceback
from pathlib import Path
from contextlib import contextmanager
if __package__:from . import c68_wide_global as p
else:import c68_wide_global as p
o,c,need=p.o,p.c,p.need
RUN='e2e20261210c72';ROOT=Path('/home/h3-convrot-i8-'+RUN)
OLD='e0708d4adc7bfd2e75ebef6390a41eb22d0f6cd0b1db4ce8f39720ecd6416cbc'

def verify_old(raw):
    need(hashlib.sha256(raw).hexdigest()==OLD,'missing C68 reject');r=json.loads(raw);u=r['synthetic']['uniform'];need(r['completed'] is False and r['phase']=='synthetic_uniform' and r['error']=='C65 full-key independent reference drift' and r['wide_cube']['negative_tiny']==-2**-16 and u['reference_sha256']!=u['c65_reference_sha256'] and 'real_passes' not in r,'unexpected C68 residue')

def adjudicate(np,case,a,b,prior,rr,formula=None):
    need(a.dtype==b.dtype==np.float32 and a.shape==b.shape==(len(o.ANCHORS),o.D),'invalid bounded reference shape');h=hashlib.sha256(a).hexdigest();delta=np.abs(a-b);finite=bool(np.isfinite(a).all() and np.isfinite(b).all());rr.update(reference_sha256=h,c65_reference_sha256=prior,reference_repeat_sha256=hashlib.sha256(b).hexdigest(),repeat_wrong_f32_words=int((a.view('<u4')!=b.view('<u4')).sum()),repeat_max_abs=float(delta.max()) if finite else None,compared_valid_keys=o.L,reference_rows=len(o.ANCHORS),matches_c65_reference=(h==prior));
    if formula is not None:
        err=np.abs(a-formula);rr['independent_formula_max_abs']=float(err.max()) if finite else None;rr['strict_matches_analytic']=bool(finite and np.isfinite(err).all() and (err<=.0005+.0005*np.abs(formula)).all())
    need(finite and rr['repeat_wrong_f32_words']==0,'independent FP32 reference not repeatable');
    if case==p.KEY:need(formula is None and h==prior,'real C65 independent reference drift');return a
    need(formula is not None and rr['strict_matches_analytic'],'synthetic independent reference not analytic');return formula

def independent(t,np,q,k,v,case,old,row):
    def one():
        t.npu.synchronize();z=o.reference_rows(t,q,k,v);t.npu.synchronize();return o.transfer(t,z,False).copy()
    return adjudicate(np,case,one(),one(),old['cases'][case]['reference_sha256'],row,None if case==p.KEY else o.analytic(np,case))

@contextmanager
def scope():
    old=(p.ROOT,p.independent);p.ROOT,p.independent=ROOT,independent
    try:yield
    finally:p.ROOT,p.independent=old

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'pid':os.getpid(),'run_id':RUN}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,cuda_accepted=False,built_kernels=False);st=time.perf_counter()
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c72');need(auth(),'expired');verify_old(c.read_generated(p.ROOT/'receipt.json',131072,root=p.ROOT));r['c68_receipt_sha256']=OLD;so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==p.ref.OMP,'libgomp');gomp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        with scope():c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,pt,k,l,lib:p.measure(t,n,lib,auth,r))
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    r['attempt_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
