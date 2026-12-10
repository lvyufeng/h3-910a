"""C90 exact half-word domain scan on Ascend910A; no local TBE import or build.

Inputs are ND raw Half Q, identically scaled Half Q, K and V. No FP16 numeric
reductions, no NaN propagation assumptions, no clipping or exponent-based
shortcut. Fold the unsigned 15-bit magnitude codes, including signaling NaNs
and subnormals. FP32 represents each magnitude code exactly. Each positive
high-lane code*65536 is also exactly representable; its signed integer source
is nonnegative after the sign mask. The 5 output maxima are reduced on device.
"""
H,N,D,L=56,12992,128,12990
CORES,ROWS,LANES=28,64,64
NAME='h3_fp16_exact_domain_qskv_h56_n12992_l12990_r64_b28'

def fold(t,a,start,pairs,acc):
    """Fold arbitrary 64-aligned slices without masked-off or double counted tails."""
    if pairs%LANES or start%LANES or not 0<pairs<=ROWS*D//2:raise ValueError('invalid pair span')
    n=pairs//LANES;power=1<<(n.bit_length()-1);r=n-power
    if r:t.vmax(64,a[start],a[start],a[start+64*power],r,1,1,1,8,8,8)
    while power>1:
        power//=2;t.vmax(64,a[start],a[start],a[start+power*64],power,1,1,1,8,8,8)
    t.vmax(64,acc,acc,a[start],1,1,1,1,8,8,8)

def emit(tik,plat):
    if (plat.get_soc_spec('FULL_SOC_VERSION'),plat.get_soc_spec('Compiler_arch'))!=('Ascend910A','dav-c100') or int(plat.get_soc_spec('CORE_NUM'))<CORES or int(plat.get_soc_spec('UB_SIZE'))<128*1024:raise ValueError('wrong physical target')
    if not all(plat.intrinsic_check_support('Intrinsic_'+op,ty) for op,ty in [('vand','uint16'),('vconv','s322f32'),('vmax','float32')]):raise ValueError('required AI-core integer/FP32 conversion missing')
    t=tik.Tik(disable_debug=True);new=lambda dtype,n,name:t.Tensor(dtype,(n,),name=name,scope=tik.scope_ubuf);gm=[t.Tensor('float16',(H,N,D),name=x,scope=tik.scope_gm) for x in ('q','scaled','k','v')];out=t.Tensor('float32',(H,5,64),name='maxcodes',scope=tik.scope_gm);pairs=ROWS*D//2;tiles=N//ROWS;need=tiles*ROWS==N and (L-(tiles-1)*ROWS)==62 and H==2*CORES
    if not need:raise ValueError('unbound C90 geometry')
    with t.for_range(0,CORES,block_num=CORES) as core:
        bits=new('int32',pairs,'bits');word=new('int32',pairs,'word');ev=new('float32',pairs,'even_codes');od=new('float32',pairs,'odd_codes');ml=new('int32',64,'low_mask');mh=new('int32',64,'high_mask');ac=new('float32',5*64,'accumulators')
        t.vector_dup(64,ml,0x7fff,1,1,8);t.vector_dup(64,mh,0x7fff0000,1,1,8);dst=word.reinterpret_cast_to('uint16');src=bits.reinterpret_cast_to('uint16')
        with t.for_range(0,2) as ix:
            hd=core*2+ix;t.vector_dup(64,ac,0.,5,1,8)
            with t.for_range(0,tiles) as ti:
                for j,arg in enumerate(gm):
                    t.data_move(bits.reinterpret_cast_to('float16'),arg[hd,ti*ROWS,0],0,1,ROWS*D//16,0,0)
                    t.vand(128,dst,src,ml.reinterpret_cast_to('uint16'),pairs//64,1,1,1,8,8,0);t.vconv(64,'none',ev,word,pairs//64,1,1,8,8)
                    t.vand(128,dst,src,mh.reinterpret_cast_to('uint16'),pairs//64,1,1,1,8,8,0);t.vconv(64,'none',od,word,pairs//64,1,1,8,8);t.vmuls(64,od,od,1./65536,pairs//64,1,1,8,8);t.vmax(64,ev,ev,od,pairs//64,1,1,1,8,8,8)
                    if j==2:
                        with t.if_scope(ti==tiles-1):
                            cut=(ROWS-2)*D//2;fold(t,ev,0,cut,ac[2*64]);fold(t,ev,cut,pairs-cut,ac[3*64])
                        with t.else_scope():fold(t,ev,0,pairs,ac[2*64])
                    else:fold(t,ev,0,pairs,ac[(4 if j==3 else j)*64])
            t.data_move(out[hd,0,0],ac,0,1,5*64//8,0,0)
    return t,NAME,gm,[out]
