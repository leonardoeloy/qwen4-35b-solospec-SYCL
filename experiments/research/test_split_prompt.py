import unittest
import search
from unittest.mock import patch

class PromptMirror(unittest.TestCase):
    def test_coverage(self):
        cfg=dict(split_prompt=48,prompt_pack=True,dense_prompt=True)
        trace=''.join(f'q4_prompt_routes layer={i} n={n} left={4*n} right={4*n} cap=48\nq4_split_prompt layer={i} n={n}\n'
                      for i in range(40) for n in (14,320))
        out={}
        search.check_remote(cfg,out,trace)
        self.assertEqual(out['prompt_partitions']['large']['fraction'],.5)
        self.assertEqual(out['prompt_pack_checks'],80)
        for bad in (trace.split('\n',1)[1],trace.replace('cap=48','cap=80'),trace.replace('right=56','right=0'),
                    trace.replace('right=56','right=57'),trace.replace('q4_split_prompt','q4_dense_prompt')):
            with self.assertRaises(RuntimeError):search.check_remote(cfg,{},bad)
    def test_followup(self):
        a=list(search.split_prompt_trials({},dict(peer=80),'abc'))
        self.assertEqual(len(a),1)
        self.assertEqual(search.backend_path(a[0]).parent.name,'splitprompt')
        with patch.object(search,'floor',return_value=1.4):
            for f,b in ((.45,24),(.25,80)):
                seen={search.key(a[0]):dict(prompt_partitions=dict(large=dict(fraction=f)))}
                self.assertEqual(list(search.split_prompt_trials(seen,dict(peer=80),'abc'))[1]['split_prompt'],b)
