"""C40 diagnosis of rejected C36. Reuse the sealed device objects, do not rebuild.
No weights or actual words exported. Cross-check the TWO actual bit patterns,
audit two fresh sentinels, inspect ND storage and hash inputs before/after.
"""
import ctypes,json,os,sys,warnings
from contextlib import ExitStack
from pathlib import Path
import run_i8_micro as common
import run_resident_qkv as old
import bench_fused_c36 as c36
from static_weight_pack import pack_static_weight
import activation_lane as ai
from activation910a import frozen_c02_input

ROOT=Path('/home/h3-convrot-i8-e2e20261210c40'); RUN='e2e20261210c40'; OLD=Path('/home/h3-convrot-i8-e2e20261210c36')
R={'run_id':RUN,'completed':False,'scope':'untimed resident real QKV output differences, source operands and four boundary probes; no raw words exported','witnesses':{}}

def diff(got,expected):
    import numpy as np
    a,b=got.reshape(-1),expected.reshape(-1); bad=a!=b; a=a[bad]; b=b[bad];zero=((a&32767)==0)&((b&32767)==0);mag=np.abs((a&32767).astype(np.int32)-(b&32767).astype(np.int32));sign=((a^b)&32768)!=0
    return dict(total_words=bad.size,differing_words=int(bad.sum()),only_signed_zero=int(zero.sum()),sign_diff_except_zero=int((sign&~zero).sum()),same_sign_mag_one=int(((~sign)&(mag==1)).sum()),max_mag_word_diff=int(mag.max()) if len(a) else 0,unexpected_nonfinite=int(((a&0x7f80)==0x7f80).sum()),actual_sha256=c36.digest(got),expected_sha256=c36.digest(expected))

def run(t,npu,plat,tik,llvm,lib):
    import numpy as np
    from packed_epilogue import _scaled
    warnings.filterwarnings('error',message=r'(?i).*(fallback|fall back).*CPU.*'); t.npu.set_option({'ACL_PRECISION_MODE':'must_keep_origin_dtype'})
    p,rq=old.p,old.rq; M,N,K=old.M,old.N,old.K;dev='npu:0'
    stem=old.OLD/'build-prod/kernel_meta'/old.NAME;ename='h3_convrot_epi_m1024_n21504_r16c256_b24'; estem=OLD/'build-m1024/kernel_meta'/ename
    with ExitStack() as stack:
        def obj(stem,base,pin,name,label,meta_pin=None):
            ob=common.read_generated(stem.with_suffix('.o'),2<<20,root=base);meta=common.read_generated(stem.with_suffix('.json'),65536,root=base);assert c36.digest(ob)==pin and (meta_pin is None or c36.digest(meta)==meta_pin);return stack.enter_context(c36.registered(common,lib,ob,meta,name,R.setdefault(label,{})))
        gh,gs=obj(stem,old.OLD,old.OBJ,old.NAME,'gemm',old.META);eh,es=obj(estem,OLD,'bdbce2d161a70173fd17233ba40164b35830a4ac9decd26c05e2b48e8246de23',ename,'epilogue')
        with rq.checked_file(p.WEIGHTS_PATH,p._check_file) as (fd,st):
            header,off,_=rq.read_header(fd,st.st_size,expected_length=p.HEADER_SIZE,expected_sha=p.HEADER_SHA);(wn,wmeta),(sn,smeta)=rq.locate_qkv(rq.tensor_table(header,off,st.st_size));wb,sb=rq.read_range(fd,wmeta),rq.read_range(fd,smeta)
        assert (wn,sn)==(p.WEIGHT_NAME,p.SCALE_NAME) and (c36.digest(wb),c36.digest(sb))==(p.WEIGHT_SHA,p.SCALE_SHA);wp=pack_static_weight(wb,N,K);del wb;assert c36.digest(wp)==old.SHA_PACK
        w=t.frombuffer(wp,dtype=t.int8).view(N//64,K//32,64,32).to(dev);ws=t.frombuffer(bytearray(sb),dtype=t.float32).to(dev);aux=[t.full((32,),v,dtype=t.int8,device=dev) for v in (17,-19)]
        x=frozen_c02_input().to(dev).repeat(64,1);q,s=ai.ck_activation_i8(x);a=q.view(M,K//32,32).transpose(0,1).contiguous();y=t.empty((N//16,M,16),device=dev,dtype=t.int32);gm=(a,w,*aux,y);stream=ctypes.c_void_p(t.npu.current_stream().npu_stream);common.exact_gm_operands(t,npu,gm,((K//32,M,32),(N//64,K//32,64,32),(32,),(32,),(N//16,M,16)))
        t.npu.synchronize();c36.launch(lib,gh,gs,stream,gm);assert lib.fa910a_sync(stream)==0
        ac=y.transpose(0,1).contiguous().view(M,N);gold=t.empty((M,N),dtype=t.int16,device=dev);gold.copy_(ai.word_store(t,_scaled(ac,s[:,None],ws,None,t.float32)));gold_host=c36.host(gold).view('<u2'); assert all(c36.digest(chunk)==old.GOLD['bf16'] for chunk in np.split(gold_host,64)); R['baseline_word_sha_16']=old.GOLD['bf16']
        R['phase']='mismatch_diagnosis'; orig=tuple(c36.digest(c36.host(u)) for u in (y,s,ws));scb=c36.host(s); wsb=c36.host(ws); acb=c36.host(ac)
        R['scale_info']={ 'row_zero':int((scb==0).sum()),'col_zero':int((wsb==0).sum()),'row_subnormal':int(((np.abs(scb)>0)&(np.abs(scb)<np.finfo(np.float32).tiny)).sum()),'col_subnormal':int(((np.abs(wsb)>0)&(np.abs(wsb)<np.finfo(np.float32).tiny)).sum()),'zero_accumulators':int((acb==0).sum()) }
        for label,rows,cols in [('original_sentinel_A',s,ws),('original_sentinel_B',s,ws),('row_ones',t.ones_like(s),ws),('channel_ones',s,t.ones_like(ws)),('both_ones',t.ones_like(s),t.ones_like(ws))]:
            z=t.empty_like(gold);z.fill_(13117 if label.endswith('A') else -14928);t.npu.synchronize(); ops=(y,rows,cols,aux[0],z);c36.validate_epi(t,npu,ops,M); c36.launch(lib,eh,es,stream,ops);assert lib.fa910a_sync(stream)==0
            actual=c36.host(z).view('<u2'); expected=gold_host if label.startswith('original') else c36.host(ai.word_store(t,_scaled(ac,rows[:,None],cols,None,t.float32))).view('<u2');result=diff(actual,expected);bad=actual!=expected
            result.update(modified_i32_or_scales=tuple(c36.digest(c36.host(u)) for u in (y,s,ws))!=orig,affected_rows=int(bad.any(1).sum()),affected_channels=int(bad.any(0).sum()),mismatches_on_zero_acc=int((bad & (acb==0)).sum()),on_nonzero_acc=int((bad & (acb!=0)).sum()),unchanged_sentinel=int((actual[bad]==(13117 if label.endswith('A') else 65536-14928)).sum()))
            R['witnesses'][label]=result;assert not result['modified_i32_or_scales']; del z,actual,bad
    R.update(phase='classified',completed=True)

def main():
    common.check_private_runtime_root(ROOT,__file__); assert (ROOT/'launcher-started').read_text().strip()==RUN;assert common.digest(common.read_small(common.BRIDGE,4<<20))==common.BRIDGE_SHA
    try:common.with_checked_runtime(R,common.SDK.resolve(strict=True),run)
    except Exception as e:R.update(error_type=type(e).__name__,error=str(e)[:400],completed=False)
    common.write_new(ROOT/'receipt.json',(json.dumps(R,indent=2,sort_keys=True)+'\n').encode());return int(not R['completed'])
if __name__=='__main__': sys.exit(main())
