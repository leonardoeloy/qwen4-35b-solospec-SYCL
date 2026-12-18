from unittest import TestCase
from attn_trace import compare,parse

class Traces(TestCase):
    def test_prefix(self):
        line='[222] q4_attn 1 4 256 abc def 123\n'
        events=parse(line*10)
        self.assertEqual(compare(events,events),dict(equal=10,fields=[]))
        changed=parse(line*6+line.replace('abc','fff')+line*3)
        self.assertEqual(compare(events,changed)['fields'],['mask'])
        self.assertEqual(compare(events,changed)['equal'],6)
        self.assertEqual(compare(events,events[:-1])['fields'],['length'])
        with self.assertRaises(RuntimeError):parse(line)
