"""C47: source-pinned FL2VA two-keyframe/text preparation in a private process.
Only device-local conditioned CPU tensors and bounded metadata; no encoder LM,
flow, final clip, parity, raw ids, pixels or activation transfer. No service.
"""
import argparse,ctypes,hashlib,json,os,signal,sys,time
from pathlib import Path
import run_i8_micro as c,lease_guard as lg
RUN='e2e20261210c47'; ROOT=Path('/home/h3-convrot-i8-'+RUN)

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args()
    c.check_private_runtime_root(ROOT,__file__);c.require(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term)
    r=dict(run_id=RUN,completed=False,phase='handoff',scope='C31 diagnostic PNGs + frozen benchmark text, no ts133 identity or Qwen hidden, no noise augmentation, decoder or clip',full_clip=False,cuda_compared=False)
    try:
        auth=lg.c47_guard(ROOT);c.require(auth(),'gate');start=time.perf_counter()
        so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';c.require(c.digest(c.read_small(so,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','runtime openmp pin');gomp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL)
        sys.path.insert(1,str(c.RUNTIME/'omni'));import conditioning as con
        r['phase']='prepare_text';kwargs,tags,probe=con.prepare_c31_text(authorize=auth);r['tokenizer']=probe
        rows=len(kwargs['input_ids']);c.require(rows==len(tags)==probe['text_len'] and rows>0,'bad text length');r['tag_runs']=[]
        for i,tag in enumerate(tags.tolist()):
            if i and tag==r['tag_runs'][-1][2]:r['tag_runs'][-1][1]=i+1
            else:r['tag_runs'].append([i,i+1,tag])
        del kwargs,tags
        r['phase']='encode_frames';
        def encode(t,n,p,k,l,lib):
            t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'}); first,last,rep=con.encode_c31_pair(authorize=auth);r['frame_encoding']=rep;c.require((len(first),len(last))==(350,350),'keyframe extents');r['total_pre_noise_condition_rows']=700;del first,last
        c.with_checked_runtime(r,c.SDK.resolve(strict=True),encode);c.require(auth(),'expired');r.update(completed=True,phase='preprocessed_conditioning_only',elapsed_s=time.perf_counter()-start)
    except Exception as e:
        import traceback;r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
