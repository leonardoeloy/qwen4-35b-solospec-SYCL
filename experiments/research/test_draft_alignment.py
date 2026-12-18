import json
import tempfile
import unittest
from pathlib import Path
from draft_stats import report

class Warmups(unittest.TestCase):
    def test_projection_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'config.json').write_text(json.dumps(dict(prompt_pack=True)))
            (root/'server.log').write_text(''.join(
                f'q4_draft {length} 0.9\ndraft acceptance = 1\n'
                for length in (3,4,5,7)))
            row=dict(case='test',r=0,timings=dict(draft_n=7,draft_n_accepted=7,
                predicted_n=8,predicted_per_second=100))
            (root/'screen.jsonl').write_text(json.dumps(row)+'\n')
            self.assertEqual(report(root)[0]['lengths'],{7:1})
