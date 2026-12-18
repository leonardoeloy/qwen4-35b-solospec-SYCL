from unittest import TestCase
from search import short_expert_checks


class ShortExpertChecks(TestCase):
    def test_complete(self):
        lines=['q4_short_pair mode=1 routes=32','q4_short_dense mode=1 routes=32']
        lines.extend(f'q4_{op} verified bank={i} nt=32' for op in ('pair','dense')
                     for dev in range(2) for i in range(1,41))
        self.assertEqual(short_expert_checks(1,'\n'.join(lines)),160)
        for bad in (lines[1:],lines[:-1],lines+[lines[3]],lines[:-1]+[lines[-2]],
                    [x.replace('nt=32','nt=64') for x in lines]):
            with self.assertRaises(RuntimeError):short_expert_checks(1,'\n'.join(bad))
