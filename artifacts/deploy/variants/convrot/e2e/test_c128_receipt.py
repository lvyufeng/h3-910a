"""Pure in-memory test inputs. Never write, deploy, or report them as C124 data."""
from copy import deepcopy
from fractions import Fraction as F
import json
import math
import unittest
from unittest.mock import patch

if __package__:
    from . import c128_receipt as audit
else:
    import c128_receipt as audit

site, env, sha = audit.site, audit.site.env, audit.sha


def _packet(g, r, ws):
    gate = json.dumps(g).encode()
    walks = [audit._wire(w) for w in ws]
    r['execution_gate_sha256'] = sha(gate)
    for i,w in enumerate(walks):
        r['steps'][i]['partial_walk_sha256' if i==2 else 'walk_sha256'] = sha(w)
    raw = audit._wire(r)
    return dict(gate=gate, receipt=raw, walks=walks, gate_pin=sha(gate), receipt_pin=sha(raw))


def synthetic_packet(*, unresolved=False):
    """Mock-only validate(**kwargs) for integrated tests; no persistence or target."""
    sources, g, r, ws = audit._lineage()
    g.update(scope='convrot_ts58_card0_c124', run_id=site.RUN,
             sources={k:sources[k] for k in audit.cases.files('c124')},
             start_comment='https://github.com/lvyufeng/h3-910a/issues/30#issuecomment-'+site.COMMENT)
    g['lease'].update(note='#30:'+site.RUN, claimed_at='2099-01-01T00:00:00+00:00',
                      expires_at='2099-01-01T00:40:00+00:00')
    g['clock'].update(controller_verified_at='2099-01-01T00:01:00+00:00',
                      target_boot_id='12345678-abcd-4321-a123-123456789abc',target_boottime_ns=1234567890000)
    for name in ('location','error','error_type','admission_sha256','c121_original'):
        del r[name]
    for i in (0,1):
        # Vary unordered references and elapsed time without changing medians.
        z = ws[i]['layers'][0]
        z['vector_reference_sha256'] = sha(b'in-memory test vector'+bytes([i]))
        ws[i]['wall_audited_s'] += .001
        r['steps'][i]['walk']['wall_audited_s'] = ws[i]['wall_audited_s']
    negative = ws[2]['layers'][-1].pop('domain')
    def head(i):
        q,k = 1.,2.
        n = int(128*q*k*(1<<48))
        if i == 11:
            q,k = negative['scaled_q_max'],negative['live_k_max']
            # An integer consistent with the *rounded* historical channel bound,
            # NOT a recovered value for the unknown real product sum.
            n = int(F(negative['head_channel_upper_seen'])*(1-env.R)*(1<<48))//1024*1024
        elif i in (12,13):
            q,k = 8.,32.
            n = 128*8*32*(1<<48)
        coarse = (F(n,1<<48)+env.T)/(1-env.R)
        if coarse <= 16384:
            proof = dict(method='channel', rows=12992, live=12990, query_tiles=0,
                         reductions=[], upper=env.upward(coarse), passed=True)
        else:
            def side(tag):
                return 12000. if (i,tag) in ((12,'q'),(13,'k')) else 18000.
            proof = env.refine(q,k,side,lambda a,b:17000. if unresolved and a==8192 else 10000.,lambda:None)
        signed = site.signed_scan(lambda a,b,f:(-1.-i,1.+i,[-1.,1.] if f else None),lambda:None,i)
        return dict(head=i, qmax=q, kmax=k, channel_units2=str(n), proof=proof, signed=signed)
    d = site.audit_heads(head,lambda:None)
    d.update(original=negative, restored=deepcopy(negative), original_negative_s=1., audit_s=2.,
             restored_negative_s=1., peak_reserved_walk=10<<30, attention_enqueued=False,
             memory_before=dict(free=24<<30, total=32<<30, allocated=6<<30, reserved=8<<30))
    prefix = dict(complete_layers=149, int8=7761, final_qkv=13, final_attention=0,
                  step_h2d_bytes=46483107840, poison_pairs_step2=49, step2_input=site.ENTRY)
    r.update(run_id=site.RUN, prior_negative=site.OLD_RECEIPT, store_closed=True, wall_s=1600.,
             completed=True, phase='diagnostic_only_no_third_return', prefix=prefix, diagnostic=d,
             disposition='UNRESOLVED' if unresolved else 'REVIEW_ONLY')
    return _packet(g,r,ws)


class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = synthetic_packet()
        cls.objects = (json.loads(cls.packet['gate']), json.loads(cls.packet['receipt']),
                       list(map(json.loads,cls.packet['walks'])))

    def reject(self, *mutations):
        # Rebind external hashes too: these tests must fail *inside* replay.
        with patch.object(audit, '_lineage', return_value=audit._lineage()):
            for path,value in mutations:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    g,r,ws = deepcopy(self.objects)
                    d = r['diagnostic']
                    x = dict(g=g, r=r, w=ws, d=d, h=d['heads'], st=r['steps'], b=r['budget'])
                    *parents,key = [int(k) if k.isnumeric() else k for k in path.split('.')]
                    for k in parents:
                        x = x[k]
                    x[key] = value
                    audit.validate(**_packet(g,r,ws))

    def test_both_dispositions_and_four_proof_routes(self):
        for failed in (False,True):
            packet = synthetic_packet(unresolved=failed)
            d = audit.validate(**packet)
            self.assertEqual(d, json.loads(packet['receipt'])['diagnostic'])
            self.assertEqual(d['unresolved'],[11] if failed else [])
            self.assertEqual(d['absolute_mm'],18)
            self.assertEqual(d['signed_elements'],9450900480)
            self.assertEqual([d['heads'][i]['proof']['method'] for i in (0,12,13,11)],
                             ['channel','q','k','pairs'])

    def test_untrusted_bytes_and_original_walk_substitution(self):
        p = self.packet
        for field in ('receipt','gate'):
            for bad in (None,1,'a'*63,'A'*64,'a'*64+'\n','0'*64,p[field+'_pin'].encode()):
                with self.assertRaises(ValueError):audit.validate(**{**p,field+'_pin':bad})
            for data in (p[field]+b' ',p[field][:-1]+b',"run_id":"x"}',b'{}',bytearray(p[field])):
                with self.assertRaises(ValueError):audit.validate(**{**p,field:data,field+'_pin':sha(data)})
        for ws in (p['walks'][:2],p['walks'][::-1],tuple(p['walks'])):
            with self.assertRaises(ValueError):audit.validate(**dict(p,walks=ws))
        g,r,ws = deepcopy(self.objects)
        ws[1] = json.loads((audit.HERE/'walk-1.json').read_bytes())
        with self.assertRaisesRegex(ValueError,'recycled'):audit.validate(**_packet(g,r,ws))

    def test_official_sources_and_lease(self):
        with patch.object(audit, 'CLOSURE','f'*64), self.assertRaises(ValueError):
            audit.validate(**self.packet)
        with patch.object(audit.cases,'comment',return_value='1'), self.assertRaises(ValueError):
            audit.validate(**self.packet)
        src = self.objects[0]['sources'].copy()
        src['round43_cases.py'] = '0'*64
        self.reject(('g.sources',src), ('g.start_comment','fake'), ('g.project_in_progress_verified',1),
                    ('g.lease.note','#30:e2e20261210c123'), ('g.lease.pool','ci'), ('g.lease.host','ts-194'),
                    ('g.clock.controller_verified_at','2099-01-01T00:02:32+00:00'),
                    ('g.clock.target_boot_id',''), ('g.clock.target_boottime_ns',True),
                    ('g.lease.expires_at','2099-01-01T00:40:01+00:00'))

    def test_prefix_native_update_and_hard_stop(self):
        self.reject(('r.actual_positive_model_returns',3), ('r.sampler_updates',2.0), ('r.completed',False),
                    ('r.cuda_compared',0), ('r.runtime.process_math_modes_restored',False),
                    ('r.runtime.amp_enabled',True), ('r.request_sha256','0'*64), ('r.generation_nfe',2),
                    ('r.prior_negative','0'*64), ('r.store_closed',False), ('r.prefix.int8',7760),
                    ('r.prefix.final_attention',1), ('r.prefix.step_h2d_bytes',1), ('r.prefix.final_qkv',12),
                    ('w.2.layers.49.domain',{}), ('w.2.layers.49.backend','raw'), ('w.2.layers.48.audit_s',0.),
                    ('w.2.layers.47.poison_lse_sha256','0'*64), ('w.0.layers.38.vector.passed',1),
                    ('w.1.layers.37.vector.max_row_rrmse',.021), ('w.1.layers.12.vector.max_abs',-1.),
                    ('w.0.layers.1.tree.words',3327), ('w.1.layers.1.index',True), ('w.2.video',{}),
                    ('st.2.model_clocks_f32le','00'), ('st.2.next_step_index',3), ('st.1.next_targets',[]),
                    ('st.1.native_update.video.max_abs',0.), ('st.0.walk.audio.finite',False),
                    ('st.0.walk_file','walk-1.json'), ('r.native_tables.audio.intervals',49))

    def test_timing_and_memory(self):
        self.reject(('r.producer_s',-1.), ('b.remaining_projection_s',1.), ('b.walk_projection_s.3',1.),
                    ('b.boundary_elapsed_s',20.), ('b.safety',1.), ('b.limit_s',2101), ('r.wall_s',1500.),
                    ('r.wall_s',2100.), ('w.0.layers.12.audit_s',1000.), ('d.audit_s',None),
                    ('d.memory_before.free',1024), ('d.memory_before.allocated',1), ('d.peak_reserved_walk',21<<30))

    def test_reprojection_uses_fresh_costs_and_upper_median(self):
        # Make both novel steps more expensive, preserving the true step 0/1
        # route and separate stage costs. The first six C109 rows are cheaper.
        g,r,ws = deepcopy(self.objects)
        w = ws[1]
        for z in w['layers'][37:]:
            z['audit_s'] = 5. if z['index'] < 43 else 6.
        for key in ('wall_audited_s','backbone_including_oracles_s'):
            w[key] += 20.
            r['steps'][1]['walk'][key] = w[key]
        with self.assertRaisesRegex(ValueError,'reprojection'):
            audit.validate(**_packet(g,r,ws))
        reserve = 50*6.+(w['input_and_scratch_s']+w['heads_s'])
        r['budget']['walk_projection_s'][2:] = [reserve,reserve]
        r['budget']['remaining_projection_s'] = 10.2+1.1*(2*reserve)
        self.assertTrue(audit.validate(**_packet(g,r,ws))['all_bounds_within_limit'])

    def test_recomputed_but_inconsistent_abs_slabs(self):
        row = self.objects[1]['diagnostic']['heads'][11]
        # All arithmetic is consistent with the supplied observations but an
        # absolute tile cannot exceed the historical worst tile-pair bound.
        bad = env.refine(row['qmax'],row['kmax'],lambda _:18000.,lambda a,b:17800.,lambda:None)
        with self.assertRaisesRegex(ValueError,'contradictory'):
            audit._proof(dict(row,proof=bad),self.objects[1]['diagnostic']['original'])
        too_small = env.refine(row['qmax'],row['kmax'],lambda _:1.,None,lambda:None)
        with self.assertRaisesRegex(ValueError,'too small'):
            audit._proof(dict(row,proof=too_small),self.objects[1]['diagnostic']['original'])
        for bad_scalar in (2**-49,1,True,math.inf,math.nan,0.1):
            with self.assertRaises(ValueError):audit._fp(bad_scalar)

    def test_diagnostic_scalars_and_route_tampering(self):
        p = self.objects[1]['diagnostic']['heads'][11]['proof']
        self.reject(('d.original.examined_heads',13), ('d.restored.certified',True),
                    ('d.attention_enqueued',True), ('d.absolute_mm',17), ('d.signed_elements',0),
                    ('d.signed_mm',727), ('d.unresolved',[11]), ('d.all_bounds_within_limit',1),
                    ('r.disposition','UNRESOLVED'),('d.heads',[]), ('h.55.head',54),
                    ('h.0.channel_units2','01'), ('h.0.channel_units2','1'), ('h.0.qmax',1.0001),
                    ('h.11.kmax',375.), ('h.11.channel_units2','5'*21), ('h.0.signed.minimum',-0.1),
                    ('h.0.signed.maximum',1e4), ('h.11.signed.tile_8_7',None), ('h.0.signed.tile_8_7',[0.,1.]),
                    ('h.11.signed.tiles',12), ('h.11.signed.extrema_sha256','XYZ'), ('h.12.proof.passed',1),
                    ('h.11.proof.reductions',p['reductions'][:-1]), ('h.11.proof.reductions.2.0',False),
                    ('h.11.proof.reductions.3.1',3.0), ('h.13.proof.reductions.0.0','k'),
                    ('h.11.proof.upper',math.nextafter(p['upper'],0.)), ('h.0.proof.live',12992))


if __name__=='__main__':
    unittest.main()
