"""Private source-only C36 candidate: one kernel scales blocked I32 then stores
logical dense BF16 words. No device compile, numerical admission or times yet.
No bias (explicit +0); finite C02 domain only. Never call from production.
"""


def _round_bf16(t, src, parity, pf, bias, mask, clear, width):
    # Same finite-word RNE as R58; source is disposable and stays in UB.
    r = width // 64
    u = src.reinterpret_cast_to('uint16'); s = src.reinterpret_cast_to('int32')
    t.vand(128, parity.reinterpret_cast_to('uint16'), u, mask.reinterpret_cast_to('uint16'), r, 1,1,1,8,8,0)
    t.vconv(64,'none',pf,parity,r,1,1,8,8)
    t.vmuls(64,pf,pf,1./65536,r,1,1,8,8)
    t.vconv(64,'round',parity,pf,r,1,1,8,8)
    t.vadd(64,s,s,bias,r,1,1,1,8,8,0)
    t.vadd(64,s,s,parity,r,1,1,1,8,8,8)
    t.vand(128,u,u,clear.reinterpret_cast_to('uint16'),r,1,1,1,8,8,0)


def emit_kernel(tik,plat,m):
    if type(m) is not int or m not in (16,1024): raise ValueError('M')
    if (plat.get_soc_spec('FULL_SOC_VERSION'),plat.get_soc_spec('Compiler_arch'))!=('Ascend910A','dav-c100') or int(plat.get_soc_spec('UB_SIZE'))<131072 or int(plat.get_soc_spec('CORE_NUM'))<24: raise ValueError('wrong target')
    for x in ('s322f32','f322s32r'):
        if not plat.intrinsic_check_support('Intrinsic_vconv',x): raise ValueError('unsupported '+x)
    t=tik.Tik(disable_debug=True); n=21504; C=256; R=16; T=C*R; G=C//16
    def gm(dt,s,lab): return t.Tensor(dt,s,name=lab,scope=tik.scope_gm)
    def ub(dt,n,lab): return t.Tensor(dt,(n,),name=lab,scope=tik.scope_ubuf)
    a=gm('int32',(n//16,m,16),'epi_acc_gm'); rows=gm('float32',(m,),'epi_rows_gm'); cols=gm('float32',(n,),'epi_cols_gm'); aux=gm('int8',(32,),'epi_aux_gm'); out=gm('uint16',(m,n),'epi_words_gm')
    name='h3_convrot_epi_m%d_n21504_r16c256_b24'%m; tiles=m//R*(n//C)
    with t.for_range(0,24,block_num=24) as core:
        ai=ub('int32',T,'ub_ai'); f=ub('float32',T,'ub_f'); parity=ub('int32',T,'ub_parity'); pf=ub('float32',T,'ub_pf'); mask=ub('int32',64,'ub_lsb'); bias=ub('int32',64,'ub_bias'); clear=ub('int32',64,'ub_clear'); z=ub('float32',64,'ub_zero'); rs=ub('float32',R,'ub_rs'); cs=ub('float32',C,'ub_cs'); rb=ub('float32',R*16,'ub_rb'); tr=ub('uint16',T,'ub_tr'); low=ub('uint16',T,'ub_low'); dense=ub('uint16',T,'ub_dense')
        for u,v in ((mask,65536),(bias,32767),(clear,-65536),(z,0.0)): t.vector_dup(64,u,v,1,1,8)
        with t.for_range(0,(tiles+23)//24) as step:
            tid=step*24+core
            with t.if_scope(tid<tiles):
                r=tid//(n//C)*R; c=tid%(n//C)*C
                t.data_move(ai,a[c//16,r,0],0,G,R*2,(m-R)*2,0); t.data_move(rs,rows[r],0,1,R//8,0,0); t.data_move(cs,cols[c],0,1,C//8,0,0)
                for j in range(R):
                    s=t.Scalar('float32'); s.set_as(rs[j]); t.vector_dup(16,rb[j*16],s,1,1,8)
                t.vconv(64,'none',f,ai,T//64,1,1,8,8)
                with t.for_range(0,G) as g:
                    q=g*R*16; t.vmul(64,f[q],f[q],rb,R//4,1,1,1,8,8,8); t.vmul(16,f[q],f[q],cs[g*16],R,1,1,1,2,2,0)
                t.vadd(64,f,f,z,T//64,1,1,1,8,8,0)
                _round_bf16(t,f,parity,pf,bias,mask,clear,T)
                fh=f.reinterpret_cast_to('uint16')
                for h in (0,1):
                    dst=[]
                    for i in range(8):
                        k=(h*8+i)*16; dst.extend([low[k],tr[k]])
                    t.vnchwconv(False,False,dst,[fh[i*32+h*16] for i in range(R)],G,16,32)
                t.vnchwconv(False,False,[dense[j*C] for j in range(R)],[tr[j*16] for j in range(R)],G,1,16)
                t.data_move(out[r,c],dense,0,R,C//16,0,(n-C)//16)
    return t,name,(a,rows,cols,aux),(out,)
