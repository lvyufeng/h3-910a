"""CPU-only clock/accounting and prior receipt checks, not hardware evidence."""
import json,unittest
from pathlib import Path
from . import c57_breakdown as b

def events(scale=1):
    spec=[('qkv',r) for r in b.ROWS]+[('global_fa',12992)]+[(k,r) for r in b.ROWS for k in ('out','fc1','fc2')];t=0;rec=[]
    for k,r in spec:
        pre=t+3;start=pre+7;end=start+(1 if k!='global_fa' else 100)*scale;rec.append((k,r,pre,start,end));t=end
    return t+2,rec

class Breakdown(unittest.TestCase):
    def test_actual_c55_word_identity(self):
        p=Path(__file__).parent;a=(p/'ts58_c55_20261210.json').read_bytes();z=json.loads((p/'ts58_c51_20261210.json').read_bytes())['large_block0'];raw=(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n').encode();gold,words,_=b.golds(a,raw);self.assertEqual(words['live_sha256'],gold['block_output']);self.assertNotEqual(words['all_sha256'],gold['block_output'])
        with self.assertRaises(ValueError):b.golds(a+b' ',raw)

    def test_unique_partition_exact_gaps_and_presync(self):
        end,ev=events();r=b.partition(0,end,ev);self.assertEqual(r['calls'],{'qkv':13,'out':13,'fc1':13,'fc2':13,'global_fa':1});self.assertEqual(r['named_ns']['global_fa'],100);self.assertEqual(r['unattributed_remainder_ns'],532);self.assertEqual(r['extra_pre_sync_ns_within_remainder'],371);self.assertEqual(sum(r['named_ns'].values())+532,end);self.assertEqual(r['intervals'][12][1],704)

    def test_overlap_reverse_missing_and_tail_refused(self):
        end,ev=events()
        for bad in (ev[:-1],list(reversed(ev)),[(ev[0][0],1023,*ev[0][2:])]+ev[1:],ev[:1]+[('qkv',1024,ev[0][2],ev[0][3],ev[0][4])]+ev[2:]):
            with self.assertRaises(ValueError):b.partition(0,end,bad)

    def test_nested_bracket_refused_and_original_return_preserved(self):
        seen=[];counter=iter(range(10));br=b.Brackets(lambda:seen.append('sync'),lambda:next(counter));obj=object();self.assertIs(br.call('out',704,lambda:obj),obj);self.assertEqual(seen,['sync','sync'])
        with self.assertRaises(ValueError):br.call('out',704,lambda:br.call('out',704,lambda:obj))
        self.assertFalse(br.inside);self.assertEqual(len(br.records),1)

    def test_summary_selects_a_single_call_and_exposes_overhead(self):
        spans=[]
        for i in (5,4,6):
            end,ev=events(i);spans.append(b.partition(0,end,ev))
        plain=[{'block_wall_ns':900},{'block_wall_ns':880},{'block_wall_ns':1000}];s=b.summarize({'control':{'calls':plain},'instrumented':{'calls':spans},'restore':{'calls':plain}});self.assertEqual(s['representative_instrumented_call'],0);self.assertEqual(s['largest_named_span_class'],'global_fa');self.assertAlmostEqual(sum(s['share_of_that_call'].values()),1.);self.assertEqual(s['instrumented_vs_restore_wall_ratio'],spans[0]['block_wall_ns']/900)

if __name__=='__main__':unittest.main()
