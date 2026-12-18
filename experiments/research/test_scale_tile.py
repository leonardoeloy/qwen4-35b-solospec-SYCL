from unittest import TestCase
from scale_tile import checks

class ScaleTile(TestCase):
    def test_completeness(self):
        lines=[]
        for n in (3,4,8,12):
            for l in range(40):
                op='attn_q' if l%4==3 else 'attn_qkv_gate'
                lines.append(f'q4_q8tile verified blk.{l}.{op}.weight width={n}')
            lines.append(f'q4_headtile verified output.weight width={n}')
        self.assertEqual(checks('\n'.join(lines))['checks'],164)
        for bad in (lines[1:],lines[:-1],lines[41:],lines+[lines[0]],lines+[lines[-1]]):
            with self.assertRaises(ValueError):checks('\n'.join(bad))
