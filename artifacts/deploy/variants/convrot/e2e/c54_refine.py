"""Standalone two-BF16-block diagnostic, not a real Qwen run or denoise pass."""
import argparse,json,os,signal,time
from pathlib import Path
import chain_c43 as chain, text_refiner as ref, round43_guard as guards
c=chain.common;RUN='e2e20261210c54';ROOT=Path('/home/h3-convrot-i8-'+RUN)

def measure(t,n,auth,r):
    bp=chain.ls.bp;bp._runtime_guard(t);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});fa=chain.configure_fa(ROOT);t.npu.reset_peak_memory_stats(0)
    r['phase']='verify_checkpoint';r['refiner']={};begin=time.perf_counter();free,total=t.npu.mem_get_info(0);c.require(free>=4<<30 and t.npu.memory_reserved(0)+4*(1<<30)<=12<<30,'insufficient refiner headroom')
    with bp.trusted_checkpoint() as ck:
        r['phase']='refine';x=ref.diagnose(t,ck,auth,fa.flash_attention_910a,r['refiner'],rows=734);t.npu.synchronize();rr=r['refiner'];c.require(tuple(x.shape)==(734,5376) and len(rr['tensors'])==19 and len(rr['linear_gates'])==9 and rr['completed'] and all(g['poisoned_tail_exact'] for g in rr['attention_gates'].values()),'incomplete refiner');c.require(auth(),'lease expired');del x
    r.update(phase='refiner_fixture_verified',peak_allocated=t.npu.max_memory_allocated(0),peak_reserved=t.npu.max_memory_reserved(0),reported_wall_s=time.perf_counter()-begin)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostic',required=True,action='store_true');parser.parse_args();c.check_private_runtime_root(ROOT,__file__);c.require(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'bad marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,scope='actual serialized BF16 condition_proj and two text refiner blocks, synthetic 734 rows',full_clip=False,cuda_compared=False,phase='gate')
    try:
        auth=guards.verified(ROOT,'c54');c.require(auth(),'lease');c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:measure(t,n,auth,r));r['completed']=True
    except Exception as e:
        import traceback;r.update(error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    c.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
