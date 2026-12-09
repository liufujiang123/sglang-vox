import unittest
from dataclasses import replace
from vollm.state import *
from vollm.scheduler import AdaptiveScheduler,Overload,parse_active_limit
from vollm.cost import MeasuredCost
from vollm.executor import StatefulExecutor
from vollm.profile import Sample,LatencySurface,OutsideProfile,bounded_zigzag

class LinearCost:
    encoder_layers=4;encoder_batch_limit=4
    def decoder_groups(self,rids): return [rids] if rids else []
    def estimate(self,p,rs):
        return sum((w.stop-w.start)*20 for w in p.encode)+sum((w.stop-w.start)*2 for w in p.prefill)+len(p.ongoing)*40+sum(20 for w in p.prefill if w.stop==rs[w.rid].prompt_tokens)

class FakeBackend:
    encoder_layers=4
    def __init__(self):self.calls=[]
    def encode(self,rs,a,b):
        self.calls.append(('encode',[r.rid for r in rs],a,b))
        for r in rs:r.cache['encoder_progress']=b
    def llm_mixed(self,prefill,ongoing):
        self.calls.append(('mixed',[r.rid for r,a,b in prefill],[r.rid for r in ongoing]))
        for r,a,b in prefill:r.cache['kv_progress']=b
    def speech_decode(self,rs):return [{'units':[1,2],'eos':False} for r in rs]
    def synchronize(self):pass
    def release(self,r):r.cache.clear()

class CoreTests(unittest.TestCase):
    def test_future_decode_reserve_matches_dense_lifetime_check(self):
        cost=MeasuredCost.__new__(MeasuredCost)
        cost.decoder_split_threshold=2
        cost.surfaces={
            'llm_decode':LatencySurface([Sample((b,c),(b+c/100.,))
                                         for b in range(1,5) for c in [128,256,512,1024]]),
            'speech_decoder':LatencySurface([Sample((b,n),(b*n/5.,))
                                             for b in range(1,3) for n in [1,16,32,64,128,256]])}
        rs=[Request(str(i),0,100,max_new_tokens=limit,prefill_done=100,
                    generated=count,phase=Phase.GENERATE)
            for i,(count,limit) in enumerate([(3,256),(100,150),(210,224)])]
        byid={r.rid:r for r in rs};plan=Plan(ongoing=list(byid))
        dense=[]
        for step in range(1,257):
            future={r.rid:replace(r,generated=r.generated+step)
                    for r in rs if r.generated+step+1<=r.max_new_tokens}
            if future:dense.append(cost.estimate(Plan(ongoing=list(future)),future))
        self.assertAlmostEqual(cost.generation_reserve_ms(plan,byid),max(dense))

    def test_future_generation_overload_blocks_admission_without_fake_chunk(self):
        class FutureCost(LinearCost):
            def generation_reserve_ms(self,p,rs):return 400.
        old=Request('old',0,10,phase=Phase.GENERATE,last_emit_ms=0)
        new=Request('new',1,10)
        plan=AdaptiveScheduler(FutureCost()).plan([old,new],0)
        self.assertTrue(plan.encode)
        self.assertFalse(plan.prefill)
        self.assertEqual(plan.ongoing,['old'])

    def test_future_admission_block_preserves_encoder_batching(self):
        class FutureCost(LinearCost):
            def generation_reserve_ms(self,p,rs):return 400.
        old=Request('old',0,10,phase=Phase.GENERATE,last_emit_ms=0)
        waiting=[Request(str(i),i+1,10) for i in range(4)]
        plan=AdaptiveScheduler(FutureCost()).plan([old,*waiting],0)
        self.assertEqual(len(plan.encode),4)
        self.assertTrue(all(w.stop==3 for w in plan.encode))
        self.assertFalse(plan.prefill)

    def test_budget_admission_continues_beyond_four_generating_requests(self):
        ongoing=[Request(str(i),0,10,phase=Phase.GENERATE,
                         prefill_done=10,last_emit_ms=0) for i in range(4)]
        new=Request('new',1,10)
        budget=AdaptiveScheduler(LinearCost()).plan([*ongoing,new],0)
        legacy=AdaptiveScheduler(LinearCost(),max_active=4).plan([*ongoing,new],0)
        self.assertEqual(len(budget.ongoing),4)
        self.assertEqual(budget.prefill,[PrefillWork('new',0,10)])
        self.assertLessEqual(budget.predicted_ms,budget.budget_ms)
        self.assertFalse(legacy.prefill)

    def test_budget_admission_chunks_when_full_prefill_misses_latency(self):
        ongoing=[Request(str(i),0,10,phase=Phase.GENERATE,
                         prefill_done=10,last_emit_ms=0) for i in range(4)]
        ready=Request('ready',1,100,encoder_layer=4,phase=Phase.PREFILL)
        plan=AdaptiveScheduler(LinearCost()).plan([*ongoing,ready],0)
        self.assertTrue(plan.prefill)
        self.assertLess(plan.prefill[0].stop,ready.prompt_tokens)
        self.assertLessEqual(plan.predicted_ms,plan.budget_ms)

    def test_physical_resources_count_partial_prefills_and_future_kv(self):
        cost=MeasuredCost.__new__(MeasuredCost)
        cost.max_resident_requests=2;cost.kv_token_capacity=60
        on=Request('on',0,10,max_new_tokens=10,prefill_done=10,phase=Phase.GENERATE)
        partial=Request('partial',1,10,max_new_tokens=10,prefill_done=1,phase=Phase.PREFILL)
        new=Request('new',2,10,max_new_tokens=10,phase=Phase.PREFILL)
        rs={r.rid:r for r in [on,partial,new]}
        self.assertTrue(cost.fits_resources(Plan(ongoing=['on']),rs))
        self.assertFalse(cost.fits_resources(Plan(ongoing=['on'],prefill=[PrefillWork('new',0,1)]),rs))
        cost.max_resident_requests=3
        self.assertTrue(cost.fits_resources(Plan(ongoing=['on'],prefill=[PrefillWork('new',0,1)]),rs))
        cost.kv_token_capacity=59
        self.assertFalse(cost.fits_resources(Plan(ongoing=['on'],prefill=[PrefillWork('new',0,1)]),rs))

    def test_physical_limit_still_allows_encoder_work(self):
        class ResourceCost(LinearCost):
            def fits_resources(self,p,rs):return not p.prefill
        old=Request('old',0,10,phase=Phase.GENERATE,last_emit_ms=0)
        new=Request('new',1,10)
        plan=AdaptiveScheduler(ResourceCost()).plan([old,new],0)
        self.assertTrue(plan.encode)
        self.assertFalse(plan.prefill)
        self.assertEqual(plan.ongoing,['old'])

    def test_auto_active_limit_is_explicit_and_legacy_cap_is_preserved(self):
        self.assertIsNone(parse_active_limit('auto'))
        self.assertIsNone(parse_active_limit('None'))
        self.assertEqual(parse_active_limit('4'),4)
        with self.assertRaises(ValueError):parse_active_limit('0')

    def test_full_capacity_prefers_encoder_batch_over_one_request(self):
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        waiting=[Request(str(i),i+1,100) for i in range(4)]
        fine=AdaptiveScheduler(LinearCost(),max_active=1).plan([old,*waiting],0)
        coarse=AdaptiveScheduler(LinearCost(),max_active=1,fine_grained=False).plan([old,*waiting],0)
        self.assertEqual(len(fine.encode),4)
        self.assertTrue(all(w.stop==3 for w in fine.encode))
        self.assertEqual(len(coarse.encode),3)
        self.assertTrue(all(w.stop==4 for w in coarse.encode))

    def test_full_generation_capacity_still_allows_partial_prefill(self):
        class LimitedPrefillCost(LinearCost):
            def estimate(self,p,rs):
                return (250*len(p.ongoing)
                        +sum((w.stop-w.start)*2 for w in p.prefill)
                        +sum(20 for w in p.prefill if w.stop==rs[w.rid].prompt_tokens))
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        ready=Request('ready',1,100,encoder_layer=32,phase=Phase.PREFILL)
        plan=AdaptiveScheduler(LimitedPrefillCost(),max_active=1,margin_ms=5).plan([old,ready],0)
        self.assertEqual(plan.ongoing,['old'])
        self.assertEqual(len(plan.prefill),1)
        self.assertEqual(plan.prefill[0].start,0)
        self.assertEqual(plan.prefill[0].stop,39)
        self.assertLess(plan.prefill[0].stop,ready.prompt_tokens)

    def test_full_prefill_fitting_time_is_not_split_only_for_capacity(self):
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        ready=Request('ready',1,10,encoder_layer=32,phase=Phase.PREFILL)
        plan=AdaptiveScheduler(LinearCost(),max_active=1,margin_ms=5).plan([old,ready],0)
        self.assertFalse(plan.prefill)

    def test_prefill_completion_is_checked_before_partial_search(self):
        class CompletionCost(LinearCost):
            def estimate(self,p,rs):
                if not p.prefill:return 40.
                return 100. if p.prefill[-1].stop==10 else 400.
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        ready=Request('ready',1,10,encoder_layer=4,phase=Phase.PREFILL)
        plan=AdaptiveScheduler(CompletionCost()).plan([old,ready],0)
        self.assertEqual(plan.prefill[0].stop,10)

    def test_staggered_decoder_outputs_use_their_own_deadlines(self):
        class SplitCost(LinearCost):
            def estimate(self,p,rs):return 150.
            def emission_offsets(self,p,rs):return {'a':50.,'b':150.}
        a=Request('a',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        b=Request('b',0,32,phase=Phase.GENERATE,last_emit_ms=100)
        plan=AdaptiveScheduler(SplitCost(),margin_ms=5).plan([b,a],230)
        self.assertEqual(plan.ongoing,['a','b'])
        self.assertEqual(plan.predicted_ms,150.)
        # a emits at 280 ms and b at 380 ms: each interval is 280 ms.
        with self.assertRaises(Overload):AdaptiveScheduler(SplitCost(),margin_ms=5,strict_deadlines=True).plan([a,b],300)
        recovery=AdaptiveScheduler(SplitCost(),margin_ms=5).plan([a,b],300)
        self.assertTrue(recovery.predicted_deadline_miss)
        self.assertFalse(recovery.encode)
        self.assertFalse(recovery.prefill)

    def test_full_generation_batch_can_prepare_waiting_work(self):
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        new=Request('new',1,100)
        fine=AdaptiveScheduler(LinearCost(),max_active=1).plan([old,new],0)
        coarse=AdaptiveScheduler(LinearCost(),fine_grained=False,max_active=1).plan([old,new],0)
        self.assertTrue(fine.encode)
        self.assertFalse(fine.prefill)
        self.assertTrue(coarse.encode)
        self.assertFalse(coarse.prefill)
        self.assertLessEqual(fine.predicted_ms,fine.budget_ms)

    def test_encoder_only_plan_retains_measured_price(self):
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        almost=Request('new',1,1)
        plan=AdaptiveScheduler(LinearCost(),max_active=1).plan([old,almost],0)
        self.assertTrue(plan.encode)
        self.assertFalse(plan.prefill)
        self.assertEqual(plan.predicted_ms,LinearCost().estimate(plan,{'old':old,'new':almost}))

    def test_profile_rejects_extrapolation(self):
        t=LatencySurface([Sample((1,1),(2.,)),Sample((2,2),(5.,))])
        self.assertEqual(t.estimate(1,2),5.)
        with self.assertRaises(OutsideProfile):t.estimate(3,2)
    def test_surface_monotone_envelope(self):
        t=LatencySurface([Sample((1,1),(8.,)),Sample((2,2),(5.,))])
        self.assertEqual(t.estimate(2,2),8.)
    def test_sparse_surface_does_not_drop_with_more_work(self):
        t=LatencySurface([Sample((2,10),(100.,)),Sample((10,2),(5.,))])
        self.assertLessEqual(t.estimate(1,2),t.estimate(10,2))
    def test_profile_sampling_threshold(self):
        ss,skip=bounded_zigzag(([1,2,3,4],[1,2,3,4]),lambda c:Sample(c,(float(c[0]*c[1]),)),5.)
        self.assertTrue(skip)
        self.assertTrue(any(s.upper_ms>5 for s in ss))
        self.assertEqual(len({s.coordinates for s in ss})+len(set(skip)),16)
    def test_deadline_includes_elapsed_time(self):
        r=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        with self.assertRaises(Overload):AdaptiveScheduler(LinearCost(),strict_deadlines=True).plan([r],300)
    def test_fine_grained_uses_residual_budget(self):
        old=Request('old',0,32,phase=Phase.GENERATE,last_emit_ms=0)
        new=Request('new',1,100)
        fine=AdaptiveScheduler(LinearCost()).plan([old,new],100)
        coarse=AdaptiveScheduler(LinearCost(),fine_grained=False).plan([old,new],100)
        self.assertTrue(fine.prefill)
        self.assertLess(fine.prefill[0].stop,100)
        self.assertLessEqual(fine.predicted_ms,fine.budget_ms)
        self.assertFalse(coarse.prefill)
    def test_resumed_work_precedes_waiting(self):
        old=Request('a',0,100,encoder_layer=3)
        new=Request('b',1,100)
        p=AdaptiveScheduler(LinearCost()).plan([new,old],0)
        self.assertEqual(p.encode[0].rid,'a')
        self.assertEqual(p.prefill[0].rid,'a')
    def test_executor_preserves_state_and_mixes(self):
        c=LinearCost();be=FakeBackend();events=[]
        r=Request('new',0,30,max_new_tokens=2)
        on=Request('ongoing',0,10,phase=Phase.GENERATE,prefill_done=10,last_emit_ms=0)
        rs=[r,on]; ex=StatefulExecutor(be,c,events.append,clock_ms=lambda:10.)
        p=Plan(encode=[EncodeWork('new',0,4)],prefill=[PrefillWork('new',0,15)],ongoing=['ongoing'])
        record=ex.execute(p,rs)
        self.assertEqual(set(record['stage_ms']),{'encoder','llm','speech_decoder'})
        self.assertEqual(r.phase,Phase.PREFILL);self.assertEqual(r.prefill_done,15)
        self.assertEqual(r.cache['kv_progress'],15)
        ex.execute(Plan(prefill=[PrefillWork('new',15,30)],ongoing=['ongoing']),rs)
        self.assertEqual(r.generated,1);self.assertEqual(r.phase,Phase.GENERATE)
        self.assertEqual(be.calls[-1],('mixed',['new'],['ongoing']))
        self.assertEqual(sum(e['type']=='speech' and e['rid']=='new' for e in events),1)

    def test_executor_honors_encoder_batch_limit_after_plan_coalescing(self):
        c=LinearCost();be=FakeBackend()
        rs=[Request(str(i),i,30) for i in range(8)]
        plan=Plan(encode=[EncodeWork(r.rid,0,4) for r in rs])
        StatefulExecutor(be,c,lambda _:None).execute(plan,rs)
        calls=[call for call in be.calls if call[0]=='encode']
        self.assertEqual([len(call[1]) for call in calls],[4,4])
    def test_stale_work_rejected(self):
        r=Request('a',0,20,encoder_layer=1)
        ex=StatefulExecutor(FakeBackend(),LinearCost(),lambda _:None)
        with self.assertRaises(ValueError):ex.execute(Plan(encode=[EncodeWork('a',0,4)]),[r])

if __name__=='__main__':unittest.main()
