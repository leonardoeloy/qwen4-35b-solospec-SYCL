from unittest import TestCase
from middle_widths import coverage


class MiddleChecks(TestCase):
    def test_coverage(self):
        for width in (5,6,7):
            lines=['q4_middle entry=0.980 p=0.987654321',f'q4_verified {width-1} 2',
                   f'q4_headsplit verified output rows=248320 width={width}']
            lines.extend(f'q4_extra verified blk.{i}.x rows=8192 width={width}' for i in range(40))
            self.assertEqual(coverage('\n'.join(lines),.98),dict(extensions=1,widths=[width]))
            for bad in (lines[:-1],lines[:2]+lines[3:],lines+[lines[-1]],lines[1:],
                        ['q4_middle entry=0.980 p=0.979']+lines[1:]):
                with self.assertRaises(RuntimeError):coverage('\n'.join(bad),.98)
        self.assertEqual(coverage('',.98,False)['extensions'],0)
