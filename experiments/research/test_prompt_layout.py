import unittest
from round_budget import budget
from search import check_remote
from dense_prompt import producer
from prompt_layout import patch
from pathlib import Path

class PromptLayout(unittest.TestCase):
    def test_mode_coverage(self):
        for mode in range(1,4):
            cfg=dict(prompt_pack=True,dense_prompt=True,layout_mode=mode)
            lines=[f'q4_layout{mode} layer={i} n={n}' for n in (14,338) for i in range(40)]
            result={}
            check_remote(cfg,result,'\n'.join(lines))
            self.assertEqual(result['prompt_pack_checks'],80)
            for bad in (lines[:-1],lines+[lines[-1]],[l.replace('q4_layout','q4_dense_prompt') for l in lines]):
                with self.assertRaises(RuntimeError):
                    check_remote(cfg,{},'\n'.join(bad))
    def test_generated(self):
        code=patch(producer(Path(__file__).with_name('prompt_pack.inc').read_text()))
        self.assertIn('part!=2',code)
        self.assertIn('if(e>=256)',code)
        self.assertIn('sorted?row:',code)
    def test_budget(self):
        r=dict(wall=.9,timings=dict(prompt_ms=400,predicted_ms=480,predicted_n=96))
        out=budget(r,[r]*3)
        self.assertEqual(out['goal_wall_ms'],225)
        self.assertEqual(out['goal_tps'],800)
        self.assertEqual(out['decode_budget_ms'],-195)
        self.assertTrue(out['prompt_alone_over_budget'])
