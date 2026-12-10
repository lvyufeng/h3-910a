"""Separate C38-style VAE worker: no DiT precision override and no cached activations.
A small cancellation witness distinguishes one exact FP32 result from FP16 input
rounding on this conv3d shape. It does not prove every model convolution's mode.
"""
import argparse,ctypes,json,os,signal,sys,time
from pathlib import Path
import run_i8_micro as c, conditioning as con, round43_guard as guards
RUN='e2e20261210c50'; ROOT=Path('/home/h3-convrot-i8-'+RUN); STAGED='b890a0e9a5558dbdaa8d3cc37ae2a6d4e4dc22305509b017c57043c20625eaf9'

def witness(t,dev):
    x=t.zeros((1,16,2,4,4),dtype=t.float32);x[:,0].fill_(1.+2.**-12);x[:,1].fill_(1.)
    w=t.zeros((16,16,1,1,1),dtype=t.float32);w[:,0].fill_(1.);w[:,1].fill_(-1.);y=t.nn.functional.conv3d(x.to(dev),w.to(dev));t.npu.synchronize();z=y.detach().cpu();v=float(z.flatten()[0]);c.require(bool(z.isfinite().all()) and bool((z==v).all()),'probe inconsistent across identical cells');return dict(shape=list(y.shape),result=v,fp32_exact=2.**-12,fp16_operands=0.,matches_fp32=v==2.**-12,matches_narrowed=v==0.,applies_only_to_this_shape=True)

def pair(t,auth,r):
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE as VAE
    dev=t.device('npu:0');con._target(auth);con._check_source(VAE,STAGED);r['acl_precision_option_set_by_this_worker']=False
    try:r['inherited_acl_precision_mode']=str(t.npu.get_option('ACL_PRECISION_MODE'))[:150]
    except (AttributeError,RuntimeError,TypeError) as ex:r['inherited_acl_precision_mode']='not observable via torch.npu.get_option: '+type(ex).__name__
    r['phase']='conv3d_precision_witness';r['conv3d_witness']=witness(t,dev); comp=con.MODEL/'video_vae';ck=comp/'source/model.safetensors';c.require(con._sha(con._small(comp/'config.json',1<<20))==con.VAE_CFG,'wrong config');r['phase']='verify_weights';stamp=con._weight_stamp(ck,con.VAE_WEIGHT,auth);r['verified_sha256']=con.VAE_WEIGHT[1];r['wrapper_sha256']=STAGED
    begin=time.perf_counter();r['phase']='load_encoder';vae=VAE(str(comp),device=dev,load_device=t.device('cpu'),encode_only=True,trust_remote_code=True)
    try:
        c.require(not hasattr(vae.model,'decoder') and con._stamp(ck.stat())==stamp and all(p.device.type=='cpu' and p.dtype==t.float32 for p in vae.parameters()) and sum(p.nbytes for p in vae.parameters())==721351552,'unexpected encoder');r['cpu_load_s']=time.perf_counter()-begin;con._permit(auth);vae.encoder_component.load_to_device();t.npu.synchronize();c.require(all(p.device==dev and p.dtype==t.float32 for p in vae.parameters()),'staging');r['frames']=[];out=[]
        for key in ('first','last','first'):
            r['phase']='encode_'+key;con._permit(auth)
            with con._rgb(key) as im:
                start=time.perf_counter();v=vae.encode_image(im);t.npu.synchronize();elapsed=time.perf_counter()-start
            digest=con._check_rows(t,key,v);r['frames'].append(dict(key=key,encode_s=elapsed,sha256=digest,shape=list(v.shape),input_sha256=con.INPUT[key]));out.append(v)
        c.require(t.equal(out[0],out[2]) and con._stamp(ck.stat())==stamp,'unstable source or output');r.update(pre_noise_pair_sha256=con._tensor_sha(t.cat(out[:2])),phase='three_encodes_verified');return out[0],out[1]
    finally:vae.encoder_component.offload_to_cpu();t.npu.synchronize()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--diagnostic',action='store_true',required=True);parser.parse_args();c.check_private_runtime_root(ROOT,__file__);c.require(c.read_small(ROOT/'launcher-started',64,private=True)==(RUN+'\n').encode(),'bad marker');c.write_new(ROOT/'attempt.json',json.dumps(dict(pid=os.getpid(),run_id=RUN)).encode());signal.signal(signal.SIGTERM,c.stop_on_term);r=dict(run_id=RUN,completed=False,full_clip=False,cuda_compared=False,phase='gate',precision_parity_proven=False,scope='C31 PNGs, FP32 encoder parameters, C38 process precision recipe only; no proof of all-FP32 arithmetic, no cross-device claims');st=time.perf_counter()
    try:
        auth=guards.verified(ROOT,'c50');con._permit(auth);so=c.RUNTIME/'site/sentencepiece.libs/libgomp-dcaa4144.so.1.0.0';c.require(c.digest(c.read_small(so,4<<20))=='611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43','openmp');gomp=ctypes.CDLL(str(so),mode=ctypes.RTLD_GLOBAL);c.with_checked_runtime(r,c.SDK.resolve(strict=True),lambda t,n,p,k,l,lib:pair(t,auth,r));r.update(completed=True,total_s=time.perf_counter()-st)
    except Exception as e:
        import traceback;r.update(error_type=type(e).__name__,error=str(e)[:600]);c.write_new(ROOT/'private-error.txt',traceback.format_exc()[-9000:].encode())
    c.write_new(ROOT/'receipt.json',(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n').encode());return int(not r['completed'])
if __name__=='__main__':raise SystemExit(main())
