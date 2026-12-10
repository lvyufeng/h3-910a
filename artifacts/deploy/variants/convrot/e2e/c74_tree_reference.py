"""Reproducible FP32 row oracle: fixed pairwise addition order, not an FA kernel.
C74 repeats it and also checks the original reduction independently, including
all 12990 keys. No CPU GEMM or output used as its own reference. No deployment.
"""
import argparse,ctypes,hashlib,json,os,signal,sys,time,traceback
from pathlib import Path
if __package__:from . import c72_stable_reference as s
else:import c72_stable_reference as s
p,o,c,need=s.p,s.o,s.c,s.need
RUN='e2e20261210c74';ROOT=Path('/home/h3-convrot-i8-'+RUN);C72='595599ad9a62d57bad478318717364103d7543e0e522fcde80fd1fc0bd95d1b7'

def tree(t,x,axis):
    need(x.dtype==t.float32 and x.shape[axis]>0,'invalid tree operand');z=x.movedim(axis,-1).contiguous();n=z.shape[-1];pad=(1<<(n-1).bit_length())-n
    if pad:z=t.cat((z,z.new_zeros((*z.shape[:-1],pad))),-1)
    while z.shape[-1]>1:
        v=z.reshape(*z.shape[:-1],z.shape[-1]//2,2);z=v[...,0]+v[...,1]
    return z[...,0]

def fixed(t,q,k,v,anchors,live,scale):
    res=[]
    for h,i in anchors:
        qs=(q[0,h,i]*scale).float();kk=k[0,h,:live].float();vv=v[0,h,:live].float();score=tree(t,kk*qs,1);wt=(score-score.max()).exp();wt=wt/tree(t,wt,0);res.append(tree(t,vv*wt[:,None],0))
    return t.stack(res).contiguous()

def independent(t,np,q,k,v,case,old,row):
    def one(which):
        t.npu.synchronize();z=which(t,q,k,v,o.ANCHORS,o.L,o.SCALE);t.npu.synchronize();return o.transfer(t,z,False).copy()
    a=one(fixed);b=one(fixed);stock=one(o.reference_rows);real=case==p.KEY;calc=None if real else o.analytic(np,case);bad=np.abs(a-stock);rep=np.abs(a-b);finite=bool(np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(stock).all());row.update(reference_sha256=hashlib.sha256(a).hexdigest(),reference_repeat_sha256=hashlib.sha256(b).hexdigest(),c65_reference_sha256=old['cases'][case]['reference_sha256'],c65_same_implementation_new_run_sha256=hashlib.sha256(stock).hexdigest(),repeat_wrong_f32_words=int((a.view('<u4')!=b.view('<u4')).sum()),repeat_max_abs=float(rep.max()) if finite else None,tree_vs_reduction_max_abs=float(bad.max()) if finite else None,tree_vs_reduction_violations=int(np.count_nonzero(bad>1e-5+2e-5*np.abs(stock))),reference_rows=len(o.ANCHORS),compared_valid_keys=o.L)
    if calc is not None:
        err=np.abs(a-calc);row.update(independent_formula_max_abs=float(err.max()) if finite else None,strict_matches_analytic=bool(finite and (err<=.0005+.0005*np.abs(calc)).all()))
    need(finite and row['repeat_wrong_f32_words']==0 and row['tree_vs_reduction_violations']==0 and row.get('strict_matches_analytic',True),'fixed-tree crosscheck or repeat failed');return a if real else calc

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--diagnostic',required=True,action='store_true');ap.parse_args();c.check_private_runtime_root(ROOT,__file__);need(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'marker');c.write_new(ROOT/'attempt.json',json.dumps({'pid':os.getpid(),'run_id':RUN}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,phase='gate',full_clip=False,cuda_accepted=False,built_kernels=False);st=time.perf_counter();orig=p.ROOT,p.independent
    try:
        from round43_guard import verified
        auth=verified(ROOT,'c74');need(auth(),'expired');s.verify_old(c.read_generated(p.ROOT/'receipt.json',131072,root=p.ROOT));raw=c.read_generated(s.ROOT/'receipt.json',131072,root=s.ROOT);need(hashlib.sha256(raw).hexdigest()==C72 and json.loads(raw)['synthetic']['uniform']['repeat_wrong_f32_words']==1088,'wrong C72 evidence');r['c72_receipt_sha256']=C72;so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';need(c.digest(c.read_small(so,4<<20))==p.ref.OMP,'libgomp');gomp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'));p.ROOT,p.independent=ROOT,independent;c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,pt,k,l,lib:p.measure(t,n,lib,auth,r))
    except Exception as e:r.update(error_type=type(e).__name__,error=str(e)[:650]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-8000:].encode())
    finally:p.ROOT,p.independent=orig
    r['attempt_s']=time.perf_counter()-st;c.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode());return int(not r['completed'])

if __name__=='__main__':raise SystemExit(main())
