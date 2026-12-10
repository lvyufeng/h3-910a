"""C49: authorize only the independently identified, decoder-only-diff wrapper.
The archived R124 source plus the single a/vllm_omni/.../vae.py hunk of
artifacts/deploy/fasth3/pdd_port.patch reconstructs this exact staged SHA. See
pdd_port_manifest.json. With encode_only=True the modified branch is unreachable.
C47 remains a rejected different wrapper, not a replay or a relaxed allow-list.
"""
import argparse,ctypes,json,os,signal,sys,time
from pathlib import Path
import run_i8_micro as c, lease_guard, conditioning as con
RUN='e2e20261210c49';ROOT=Path('/home/h3-convrot-i8-'+RUN);STAGED='b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9'

def encode(t,guard,r):
    import torch_npu
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE as VAE
    from packed_fl2va import prepare
    con._target(guard);t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'});dev=t.device('npu:0');con._check_source(VAE,STAGED)
    kwargs,tags,proof=con.prepare_c31_text(authorize=guard);plan=prepare(t,kwargs['input_ids'],tags,proof);r['tokenizer']=proof;r['packing']=plan.receipt();c.require(plan.layout.n==12992 and plan.layout.pad==2 and plan.layout.text==734 and proof['input_ids_sha256']=='507e8055b7cb3d599e5643c1ce6319bb9bd2358ba2235313ef078a28ffa09043','C47 token provenance');del kwargs,tags
    comp=con.MODEL/'video_vae';ck=comp/'source/model.safetensors';c.require(con._sha(con._small(comp/'config.json',1<<20))==con.VAE_CFG,'unexpected VAE config');r['phase']='verify_vae_payload';st=time.perf_counter();stamp=con._weight_stamp(ck,con.VAE_WEIGHT,guard);r['weight_hash_s']=time.perf_counter()-st;r['vae_weight_sha256']=con.VAE_WEIGHT[1]
    r['phase']='cpu_load';con._permit(guard);st=time.perf_counter();vae=VAE(str(comp),device=dev,load_device=t.device('cpu'),encode_only=True,trust_remote_code=True)
    try:
        c.require(not hasattr(vae.model,'decoder') and con._stamp(ck.stat())==stamp and sum(p.nbytes for p in vae.parameters())==721351552 and all(p.device.type=='cpu' and p.dtype==t.float32 for p in vae.parameters()),'encode-only configuration');r['cpu_load_s']=time.perf_counter()-st;r['parameter_bytes']=721351552;r['source_sha256']=STAGED;r['decoder_present']=False
        r['phase']='encoder_to_910a';con._permit(guard);st=time.perf_counter();vae.encoder_component.load_to_device();t.npu.synchronize();r['stage_s']=time.perf_counter()-st;c.require(all(p.device==dev and p.dtype==t.float32 for p in vae.parameters()),'staging failed');r['frames']=[];rows=[]
        for key in ('first','last'):
            r['phase']='encode_'+key;con._permit(guard)
            with con._rgb(key) as image:
                st=time.perf_counter();val=vae.encode_image(image);t.npu.synchronize();dt=time.perf_counter()-st
            h=con._check_rows(t,key,val);r['frames'].append(dict(role=key,image_sha256=con.INPUT[key],rows_sha256=h,shape=list(val.shape),encode_s=dt));rows.append(val)
        r['pre_noise_pair_sha256']=con._tensor_sha(t.cat(rows));c.require(plan.layout.cond==sum(len(q) for q in rows)==700 and con._stamp(ck.stat())==stamp,'condition geometry');del rows
    finally:
        vae.encoder_component.offload_to_cpu();t.npu.synchronize()
    con._permit(guard);r['phase']='verified_pair_and_packing'

def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',action='store_true',required=True);p.parse_args();c.check_private_runtime_root(ROOT,__file__);c.require(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'wrong marker');c.write_new(ROOT/'attempt.json',json.dumps({'run_id':RUN,'pid':os.getpid()}).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,full_clip=False,cuda_compared=False,scope='pre-augmentation keyframe rows, actual text presentation and derived packing, no Qwen/refiner/DiT/sampling/decode');st=time.perf_counter()
    try:
        guard=lease_guard.c49_guard(ROOT);con._permit(guard);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';c.require(c.digest(c.read_small(so,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','runtime openmp pin');omp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);sys.path.insert(1,str(c.RUNTIME/'omni'))
        c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:encode(t,guard,r));r.update(completed=True,elapsed_s=time.perf_counter()-st)
    except Exception as e:
        import traceback;r.update(completed=False,error_type=type(e).__name__,error=str(e)[:550]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    c.write_new(ROOT/'receipt.json',(json.dumps(r,allow_nan=False,sort_keys=True,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
