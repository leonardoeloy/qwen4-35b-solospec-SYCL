from unittest import TestCase
from unittest.mock import patch
from prompt_sample import summarize
from search import headroom

class PromptSample(TestCase):
    def test_complete(self):
        lines=[' '.join(map(str,[turn,l]+[k*1000 for k in range(6 if l%4==3 else 8)]))
               for turn in range(2) for l in range(40)]
        r=summarize(lines,2)
        self.assertEqual(len(r),2)
        self.assertEqual(r[1]['experts'],.04)
        self.assertEqual(r[0]['linear_input'],.03)
        for bad in (lines[:-1],lines[1:],lines[:12]+lines[11:],lines[:40],lines[:-1]+['1 39 1 2 3 4 6 5']):
            with self.assertRaises(ValueError):summarize(bad,2)

    @patch('search.subprocess.check_output')
    def test_free_after_stop(self,probe):
        cfg=dict(peer=80,head_rows=93120,q8split=True)
        probe.return_value='32530182144 2621358080\n32530182144 111607808\n'
        self.assertFalse(headroom(cfg))
        self.assertTrue(headroom(cfg,(8760852480,370401280)))
        probe.return_value='32530182144 12621358080\n32530182144 30111607808\n'
        self.assertTrue(headroom(cfg))
        probe.return_value='32530182144 12621358080\n'
        self.assertFalse(headroom(cfg))

    def test_flat(self):
        from search import flat_prompt_checks
        markers=[f'q4_flat_prompt M={m} large={n}' for m in (512,2048) for n in range(2)]
        self.assertEqual(flat_prompt_checks('\n'.join(markers)),4)
        for bad in (markers[:3],markers+[markers[1]],markers[1:]+[markers[2]]):
            with self.assertRaises(RuntimeError):flat_prompt_checks('\n'.join(bad))
