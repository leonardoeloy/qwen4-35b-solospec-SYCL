"""Offline search policy checks. No model launches or service changes."""
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
import search

class Policy(unittest.TestCase):
    def setUp(self):
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        directory=Path(root.name)
        patcher=patch.object(search,'P',directory)
        patcher.start()
        self.addCleanup(patcher.stop)
        lib=directory/'build/ffn/libggml-sycl.so.1'
        lib.parent.mkdir(parents=True)
        lib.write_bytes(b'test')
        seed=directory/'trials/da1a60ce1393/config.json'
        seed.parent.mkdir(parents=True)
        seed.write_text('{}')
        self.seen={}
        self.ok=dict(repeat=dict(parity=True),agent=dict(ok=True),ffn_layers=40,context=131072)
    def add(self,mode,**kw):
        self.seen[search.key(search.ffn_config(mode))]=dict(self.ok,**kw)
    def next(self):
        return search.ffn_frontier(self.seen)
    def test_order(self):
        for mode in ('0','80','64','40'):
            self.assertEqual(self.next(),search.ffn_config(mode))
            self.add(mode)
        self.assertIsNone(self.next())
    def test_lost_coverage(self):
        for bad in (dict(ffn_layers=39),dict(context=32768),dict(repeat=dict(parity=False))):
            self.add('0',**bad)
            self.assertIsNone(self.next())
    def test_audit_separate(self):
        self.add('0')
        self.add('80',agent=dict(ok=False))
        for mode in ('80','0'):
            cfg=dict(search.ffn_config(mode),stability=True)
            self.assertEqual(self.next(),cfg)
            self.seen[search.key(cfg)]=dict(quality={})
        self.assertIsNone(self.next())
    def test_q8_combination(self):
        self.add('0',score=dict(parity=True),repeat=dict(parity=True,floor=1.2),agent=dict(ok=True,floor=1.2))
        for name,ratio in [('q8chunk',1.24),('q8direct',1.27),('q8scale',1.22)]:
            (search.P/'build'/(name+'.so')).write_bytes(name.encode())
            cfg=search.q8_config(name)
            self.assertEqual(search.q8_frontier(self.seen),cfg)
            self.seen[search.key(cfg)]=dict(self.ok,score=dict(parity=True),
                repeat=dict(parity=True,floor=ratio),agent=dict(ok=True,floor=ratio))
        combined=search.q8_config('q8direct','q8scale')
        self.assertEqual(search.q8_frontier(self.seen),combined)
        self.seen[search.key(combined)]=dict(error='declined')
        self.assertEqual(search.q8_frontier(self.seen),dict(search.q8_config('q8direct'),stability=True))
    def test_ranked_search(self):
        for path in ('build/q8direct.so','build/ranked/libggml-sycl.so.1','trials/3f13f8f57ba1/ranking.json'):
            f=search.P/path
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(b'test')
        def result(speed):
            return dict(self.ok,score=dict(parity=True),repeat=dict(parity=True,floor=speed),
                        agent=dict(ok=True,floor=speed))
        self.seen[search.key(search.q8_config('q8direct'))]=result(1.26)
        for quota,ratio in [(50,1.32),(45,1.35),(55,1.28)]:
            cfg=search.ranked_config(quota)
            self.assertEqual(search.ranked_frontier(self.seen),cfg)
            self.seen[search.key(cfg)]=result(ratio)
        self.assertEqual(search.ranked_frontier(self.seen),dict(search.ranked_config(45),stability=True))
        row=self.seen[search.key(search.ranked_config(50))]
        row['agent']['floor']=row['repeat']['floor']=1.4
        self.assertEqual(search.ranked_frontier(self.seen),dict(search.ranked_config(50),stability=True))
        row['agent']=dict(ok=False,floor=0)
        self.assertEqual(search.ranked_frontier(self.seen),dict(search.ranked_config(50),stability=True))
        row['repeat']['parity']=False
        self.assertIsNone(search.ranked_frontier(self.seen))
    def test_peer_validation(self):
        for path in ('build/q8direct.so','build/q8remote.so','build/ranked/libggml-sycl.so.1',
                'build/remote/libggml-sycl.so.1','trials/3f13f8f57ba1/ranking.json'):
            f=search.P/path
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(b'fixture')
        def result(speed):
            return dict(self.ok,score=dict(parity=True),repeat=dict(parity=True,floor=speed),
                        agent=dict(ok=True,floor=speed))
        self.seen[search.key(search.ranked_config(50))]=result(1.36)
        for flags in ((True,False),(False,True)):
            cfg=search.direct_config(*flags)
            self.assertEqual(search.direct_frontier(self.seen),cfg)
            self.seen[search.key(cfg)]=result(1.4)
            audit=dict(cfg,stability=True)
            self.assertEqual(search.direct_frontier(self.seen),audit)
            self.seen[search.key(audit)]=dict(quality=dict(candidate={
                k:dict(passed=15,n=15) for k in ('original','fixed')}))
        self.assertEqual(search.direct_frontier(self.seen),search.direct_config(True,True))
        self.seen[search.key(audit)]['quality']['candidate']['fixed']['passed']=14
        self.assertEqual(search.direct_frontier(self.seen),dict(search.direct_config(True,False),full_context=True))
    def test_tuning_requires_independent_checks(self):
        base=dict(depth=11,streak=6,survival=.98,burst=.99999,threads=6)
        def row(speed):
            return dict(self.ok,score=dict(parity=True),repeat=dict(parity=True,floor=speed),
                        agent=dict(ok=True,floor=speed))
        seen={search.key(base):row(1.4)}
        next_trial=lambda:search.tune_verified(base,seen)
        fast=dict(base,depth=7)
        self.assertEqual(next_trial(),fast)
        seen[search.key(fast)]=row(1.41)
        self.assertEqual(next_trial(),dict(base,streak=4))
        seen[search.key(fast)]=row(1.45)
        audit=dict(fast,stability=True)
        self.assertEqual(next_trial(),audit)
        seen[search.key(audit)]=dict(quality=dict(candidate={
                k:dict(passed=15,n=15) for k in ('original','fixed')}))
        confirm=dict(fast,confirmation=search.key(fast))
        self.assertEqual(next_trial(),confirm)
        seen[search.key(confirm)]=row(1.39)
        self.assertEqual(next_trial(),dict(base,streak=4))
        seen[search.key(confirm)]=row(1.44)
        check=dict(fast,full_context=True)
        self.assertEqual(next_trial(),check)
        c=dict(slot=131072,sent=131008,capacity_ok=True,retrieved=False,runtime_verified=True)
        seen[search.key(check)]=dict(config=check,capacity=c)
        self.assertEqual(next_trial(),dict(base,streak=4))
        c['retrieved']=True
        self.assertEqual(next_trial(),dict(fast,streak=4))
    def test_deterministic_escalation(self):
        seen={'0a6feeb0e45c':dict(config=dict(depth=11)),
              '404ef948461e':dict(config=dict(depth=11,hcpost=True))}
        def next_trial():return search.deterministic_trials(seen,'abc')
        cfg=next_trial()
        self.assertEqual(cfg,dict(depth=11,deterministic='abc'))
        seen[search.key(cfg)]=dict(config=cfg,score=dict(parity=True),
            repeat=dict(parity=True,floor=1.5),context=131072,ffn_layers=40,
            agent=dict(ok=True,floor=1.5))
        audit=next_trial()
        self.assertEqual(audit,dict(cfg,stability=True,audit_reps=20))
        seen[search.key(audit)]=dict(config=audit,quality=dict(candidate={}))
        self.assertIsNone(next_trial())
        seen[search.key(audit)]['quality']['candidate']={
            k:dict(passed=60,n=60,cases={c:dict(passed=20,extra_calls=0)
            for c in ('schedule','chores','delivery')}) for k in ('original','fixed')}
        cap=next_trial()
        self.assertEqual(cap,dict(cfg,full_context=True))
        seen[search.key(cap)]=dict(config=cap)
        self.assertIsNone(next_trial())
        seen[search.key(cap)]['capacity']=dict(slot=131072,sent=131008,capacity_ok=True,
            retrieved=True,runtime_verified=True)
        self.assertEqual(next_trial(),dict(cfg,hcpost=True))
        seen['58e89e852b1e']=dict(config=dict(depth=11,hcpost=True,weighted=True))
        seen['af8fb8fde8a6']=dict(config=dict(draft_vocab=131072,vocab_sha='sha'))
        self.assertEqual(next_trial(),dict(cfg,hcpost=True,weighted=True,draft_vocab=131072,vocab_sha='sha'))
    def test_capacity_required(self):
        cfg={'depth':11}
        trial=search.key(cfg)
        report={k:dict(passed=60,n=60,cases={c:dict(passed=20,extra_calls=0)
            for c in ('schedule','chores','delivery')}) for k in ('original','fixed')}
        seen={trial:dict(config=cfg,passed=True)}
        self.assertEqual(search.validation_state(seen),(None,None))
        seen[trial]['repeatability']=report
        report['fixed']['cases']['chores']['extra_calls']=1
        self.assertFalse(search.reliable(report))
        report['fixed']['cases']['chores']['extra_calls']=0
        restart=dict(cfg,confirmation=trial)
        self.assertEqual(search.validation_state(seen),(None,restart))
        seen[search.key(restart)]=dict(config=restart,passed=False)
        self.assertEqual(search.validation_state(seen),(None,None))
        seen[search.key(restart)].update(passed=True,repeatability=report)
        probe=dict(cfg,full_context=True)
        self.assertEqual(search.validation_state(seen),(None,probe))
        c=dict(capacity_ok=True,retrieved=True,runtime_verified=True,slot=131072,sent=131008)
        seen[search.key(probe)]=dict(config=probe,capacity=c)
        self.assertEqual(search.validation_state(seen),(trial,None))
        for k in c:
            with self.subTest(k=k):
                old=c[k]
                c[k]=False
                self.assertEqual(search.validation_state(seen),(None,None))
                c[k]=old
    def test_paired_coverage(self):
        result={}
        trace=''.join(f'q4_pair verified bank={i} nt=32\n' for i in range(1,41))
        search.check_remote(dict(paired=True),result,trace*2)
        self.assertEqual(result['paired_checks'],80)
        for bad in (trace,trace*2+trace,trace+trace.replace('bank=40','bank=1')):
            with self.assertRaises(RuntimeError):
                search.check_remote(dict(paired=True),{},bad)
    def test_limit(self):
        with self.assertRaises(ValueError):search.ffn_config('128')
if __name__=='__main__':unittest.main()

class PostSearch(unittest.TestCase):
    def test_compare_to_combined(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(search,'P',Path(tmp)):
            cfg=dict(weighted=True,hcpost=True,deterministic='d')
            path=search.backend_path(dict(post_mode='ahead'))
            path.parent.mkdir(parents=True)
            path.write_bytes(b'hint')
            def row(v):
                return dict(score=dict(parity=True),repeat=dict(parity=True,floor=v),
                    agent=dict(ok=True,floor=v),context=131072,ffn_layers=40)
            seen={search.key(cfg):row(1.61)}
            candidate=search.post_trials(seen,cfg)
            self.assertEqual(candidate['post_mode'],'ahead')
            self.assertEqual(search.backend_path(candidate),path)
            seen[search.key(candidate)]=row(1.60)
            self.assertIsNone(search.post_trials(seen,cfg))
            seen[search.key(candidate)]=row(1.62)
            self.assertEqual(search.post_trials(seen,cfg),dict(candidate,stability=True,audit_reps=20))

class Reduction(unittest.TestCase):
    def test_column_ownership(self):
        for width in (4,8,9,10,11,12,13,14,15,16):
            padded=width if width<=8 else 16
            columns=[worker+8*b for worker in range(min(8,padded))
                     for b in range((padded+7)//8) if worker+8*b<width]
            self.assertEqual(sorted(columns),list(range(width)))
    def test_reduction_coverage(self):
        cfg=dict(q8split=True,parallel_reduce=True)
        log=''.join(f'q4_{tag} verified blk.{i}.attn_q.weight rows=8192 width={n}\n'
            for tag,n in [('q8split',4),('reduce',12)] for i in range(40))
        result={}
        search.check_remote(cfg,result,log)
        self.assertEqual(result['reduction_widths'],[4,12])
        with self.assertRaises(RuntimeError):
            search.check_remote(cfg,{},log.rsplit('q4_reduce',1)[0])

class Ladder(unittest.TestCase):
    def test_inherit_prompt_backend(self):
        old=dict(depth=11)
        new=dict(old,prompt_pack=True)
        rejected=next(search.ladder_trials({},old,'digest'))
        seen={search.key(rejected):{'score':{'parity':False}}}
        first=next(search.ladder_trials(seen,new,'digest',old))
        self.assertTrue(first['prompt_pack'])
        self.assertEqual(first['burst'],.995)
        self.assertEqual(search.confirmed_floor(seen,new),0)

    def test_frontier(self):
        seen={}
        def options():return list(search.ladder_trials(seen,dict(depth=11),'digest'))
        first=options()[0]
        self.assertEqual(first['burst'],.95)
        seen[search.key(first)]={'score':{'parity':False}}
        second=options()[1]
        self.assertEqual(second['burst'],.995)
        seen[search.key(second)]=dict(score=dict(parity=True),repeat=dict(parity=True,floor=1.5),
            context=131072,ffn_layers=40,agent=dict(ok=True,floor=1.5))
        self.assertEqual([x['second'] for x in options()],[.85,.85,.6,.97])

class PromptProjection(unittest.TestCase):
    def test_warmup_gate(self):
        cfg=dict(prompt_q6=True,prompt_pack=True)
        log='q4_prompt_q6 K=512 M=2048 tiles=338\nq4_prompt_q6 K=2048 M=512 tiles=338\n'
        log+=''.join(f'q4_prompt_pack layer={layer} n={width}\n' for width in (18,330) for layer in range(40))
        result={}
        search.check_remote(cfg,result,log)
        self.assertEqual(result['prompt_pack_checks'],80)
        for incomplete in (log.split('\n',1)[1],log.rsplit('q4_prompt_pack',1)[0]):
            with self.assertRaises(RuntimeError):search.check_remote(cfg,{},incomplete)
