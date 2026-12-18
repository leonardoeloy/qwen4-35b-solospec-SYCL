import unittest
from short_policy import summarize

class ShortPolicyTests(unittest.TestCase):
    def test_first_rejection(self):
        rows=[(1,[.3,1.,.9]),(2,[.7,.45,.9]),(6,[])]
        self.assertEqual(summarize(rows,.35),dict(stops=2,saved=3,lost=1))
        self.assertEqual(summarize(rows,.30),dict(stops=0,saved=0,lost=0))
    def test_misalignment(self):
        with self.assertRaises(ValueError):
            summarize([(5,[.2,.3]),(9,[])],.35)
    def test_width_gate(self):
        from search import check_remote
        cfg=dict(head_rows=93120,short_head=True)
        trace=lambda widths: ''.join(f'q4_headsplit verified output rows=248320 width={n}\n' for n in widths)
        for widths in [(2,4,8),(3,4,12),(2,3,8),(2,3,4)]:
            with self.assertRaises(RuntimeError):
                check_remote(cfg,{},trace(widths))
        result={}
        check_remote(cfg,result,trace((2,3,4,8,12)))
        self.assertEqual(result['head_widths'],[2,3,4,8,12])
    def test_controller_smoke(self):
        from search import choose
        trial=choose()
        if trial and trial.get('short_head'):
            self.assertTrue(trial['short_split'])
            self.assertIn(trial['early'],(.10,.14,.18) if trial.get('learned_stop') else (.30,.35))
