"""Offline staging/control tests. No real checkpoint, remote access, or device compilation."""
import json
import math
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from . import layer_staging as ls


def header_fixture():
    # Metadata only, with interleaved tensors from different blocks. No payloads.
    table={}; cursor=8+ls.bp.pins.HEADER_SIZE
    def add(name,dtype,shape):
        nonlocal cursor
        end=cursor+ls.SIZES[dtype]*math.prod(shape)
        table[name]=dict(dtype=dtype,shape=list(shape),begin=cursor,end=end); cursor=end
    for suffix,(dtype,shape) in ls._expected().items():
        for i in range(ls.BLOCKS): add(f'blocks.{i}.{suffix}',dtype,shape)
    for name,(dtype,shape,_) in ls.GLOBALS.items(): add(name,dtype,shape)
    return table


class TestLayerStaging(unittest.TestCase):
    def test_exact_50_block_contract_matches_frozen_metadata_receipt(self):
        table=header_fixture(); layers,glob=ls.layout(table)
        receipt=json.loads((Path(ls.bp.__file__).resolve().parents[1]/'weight_layout_20261208.json').read_bytes())
        self.assertEqual(len(layers),50); self.assertEqual(set(glob),set(ls.GLOBALS))
        for layer in layers:
            self.assertEqual(len(layer),18)
            self.assertEqual(sum(s.size for s in layer.values()),receipt['verified']['block_bytes'])
            self.assertEqual(sum(s.size for s in layer.values() if s.dtype!='U8'),387359232)
        self.assertEqual(ls._gm_shape('mlp.fc1.weight',layers[49]['mlp.fc1.weight']), (448,168,64,32))
        self.assertEqual(ls.STORE_PAYLOAD_BYTES,11*387359232+1025*8*4+16*4+64)
        self.assertNotEqual(layers[10]['mlp.fc1.weight'].begin,layers[11]['mlp.fc1.weight'].begin)

    def test_foreign_or_missing_tensor_offset_dtype_or_alias_fails_closed(self):
        key='blocks.49.mlp.fc2.weight'; table=header_fixture()
        for meta in ({'dtype':'F16'}, {'begin':3}, {'end':ls.bp.pins.FILE_SIZE+1}, {'shape':[14336,5376]}):
            with self.subTest(meta=meta),self.assertRaises(ValueError): ls.layout({**table,key:{**table[key],**meta}})
        with self.assertRaises(ValueError): ls.layout({**table,'blocks.50.norm1.weight':table['blocks.0.norm1.weight']})
        t=dict(table); del t[key]
        with self.assertRaises(ValueError): ls.layout(t)
        with self.assertRaises(ValueError): ls.layout({**table, key:table['blocks.5.mlp.fc2.weight']})

    def test_stale_or_nested_borrow_and_reuse_semantics(self):
        p=ls._TenPlusOne(); fills=[]
        def fill(slot,i): fills.append((slot,i))
        for i in range(10): p.give(p.take(i,fill))
        self.assertEqual(p.contents,list(range(10))+[None])
        for _ in range(2):
            for i in range(50):
                token=p.take(i,fill); p.valid(token)
                with self.assertRaises(ValueError): p.take((i+1)%50,fill)
                p.give(token)
                with self.assertRaises(ValueError): p.valid(token)
        self.assertEqual(fills,[(i,i) for i in range(10)]+2*[(10,i) for i in range(10,50)])
        for invalid in (-1,50,True,1.0):
            with self.assertRaises(ValueError): p.take(invalid,fill)
        def fail(*_): raise OSError('fixture read failed')
        with self.assertRaises(OSError): p.take(11,fail)
        self.assertTrue(p.failed); self.assertIsNone(p.contents[10])
        with self.assertRaises(ValueError): p.take(0,fill)

    def test_device_memory_and_process_budget_must_both_fit(self):
        gb=1<<30; need=ls.STORE_PAYLOAD_BYTES
        ls._memory_decision(27*gb,32*gb,gb,2*gb,need,6*gb,16*gb)
        for free,reserved,extra,workspace,cap in [
            (7*gb,2*gb,need,4*gb,16*gb), (24*gb,8*gb,need,5*gb,16*gb),
            (33*gb,2*gb,need,5*gb,16*gb), (27*gb,2*gb,need,0,16*gb),
            (27*gb,2*gb,need,5*gb,33*gb)]:
            with self.subTest(free=free,cap=cap),self.assertRaises(ValueError):
                ls._memory_decision(free,32*gb,gb,reserved,extra,workspace,cap)
        torch=Mock(); torch.npu.mem_get_info.side_effect=NotImplementedError()
        with self.assertRaises(NotImplementedError): ls._memory(torch,need,4*gb,16*gb)

    def test_denied_caller_never_touches_device_or_reads_file(self):
        for invalid in (None,False,lambda:None,lambda:1):
            with self.assertRaises(ValueError),patch.object(ls.bp,'trusted_checkpoint') as ck,patch.object(ls.bp,'_runtime_guard') as rt:
                try:
                    with ls.open_store(None,None,None,authorize=invalid,workspace_reserve_bytes=1,process_limit_bytes=1): pass
                finally: ck.assert_not_called(); rt.assert_not_called()

    def test_bytes_and_markers_remain_identical_on_host(self):
        raw=b'actual raw weight bytes for unit test only'; fd=os.memfd_create('layer-test')
        try:
            os.write(fd,raw)
            self.assertEqual(ls.read_span(fd,ls.Span('I8',(6,),7,13)),raw[7:13])
            with self.assertRaises(ValueError): ls.read_span(fd,ls.Span('I8',(4,),len(raw)-2,len(raw)+2))
        finally: os.close(fd)
        with self.assertRaises(ValueError): ls.parse_marker(b'{}')
        mock=b'{"contract":"fixture"}'.ljust(72)
        with patch.object(ls.bp,'MARKER_SHA',ls.bp.digest(mock)):
            self.assertEqual(ls.parse_marker(mock),{'contract':'fixture'})
            with self.assertRaises(ValueError): ls.parse_marker(mock.replace(b'f',b'g'))

    def test_ordered_raw_bridge_fence_and_sync(self):
        from unittest.mock import call
        log=Mock(); torch=Mock(); lib=Mock()
        log.attach_mock(torch,'torch');log.attach_mock(lib,'lib')
        fenced=ls._FencedBridge(torch,lib)
        fenced.fa910a_launch('handle','args'); fenced.fa910a_sync('stream')
        self.assertEqual(log.mock_calls,[call.torch.npu.synchronize(),call.lib.fa910a_launch('handle','args'),call.lib.fa910a_sync('stream')])

    def test_saved_bf16_storage_and_chunked_transfer_digest(self):
        import torch
        self.assertIs(ls._torch_dtype(torch,'BF16'),torch.int16)
        self.assertIs(ls._torch_dtype(torch,'F16'),torch.float16)
        words=torch.arange(0,(2<<20)+7,dtype=torch.int32)
        pin=ls.bp.digest(words.numpy());ls._verify_transfer(words,pin)
        words[-1]=-1
        with self.assertRaises(ValueError): ls._verify_transfer(words,pin)

    def test_initialization_allocates_exactly_11_device_slots_and_loads_10(self):
        # Test real store.initialize control order. Tiny placeholders, no torch ops,
        # no tensors allocated. On hardware _allocate checks full physical shape.
        table=header_fixture(); layers,globals_=ls.layout(table); fd=os.memfd_create('layer-test')
        try:
            t=Mock(); n=Mock(); s=ls._Store(t,n,Mock(),(fd,table),layers,globals_,{},lambda:True,1,1,False)
            mock=b'{"contract":"fixture"}'.ljust(72)
            glob={name:bytes(z.size) for name,z in globals_.items()}
            def read(_fd,z): return next((glob[k] for k,v in globals_.items() if v==z),mock)
            newglobals={k:(d,ss,ls.bp.digest(glob[k])) for k,(d,ss,_) in ls.GLOBALS.items()}
            s._budget=Mock(return_value={}); s._allocate=Mock(side_effect=lambda key,span:object()); s._put=Mock(); s._fill=Mock()
            with patch.object(ls.bp,'MARKER_SHA',ls.bp.digest(mock)),patch.object(ls,'GLOBALS',newglobals),patch.object(ls,'read_span',side_effect=read):
                s.initialize()
            self.assertEqual(len(s._slots),11); self.assertEqual(s._allocate.call_count,2+11*14)
            self.assertEqual(s._fill.call_count,10); self.assertEqual(s.stats['marker_count'],200)
            with s.layer(49) as a:
                a._slot(); borrowed=a
            with self.assertRaises(ValueError): borrowed._slot()
            old=s._slots[10]
            with s.layer(23) as b: self.assertIs(b._slot(),old)
            self.assertEqual(s._fill.call_count,12)
            s.close()
            self.assertEqual(s._slots,[])
            with self.assertRaises(ValueError):
                with s.layer(2): pass
        finally: os.close(fd)


if __name__=='__main__': unittest.main()
