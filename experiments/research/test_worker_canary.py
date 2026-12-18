from unittest import TestCase
from unittest.mock import patch
from io import BytesIO
from worker_canary import stream

class StreamCheck(TestCase):
    def test_stream(self):
        response=b'data: {"choices":[{"delta":{"content":"42"}}]}\n\n'
        with patch('urllib.request.urlopen',return_value=BytesIO(response+b'data: [DONE]\n')):
            self.assertEqual(stream(1,'test')['text'],'42')
        for data in (response,b'data: [DONE]\n'):
            with patch('urllib.request.urlopen',return_value=BytesIO(data)):
                with self.assertRaises(RuntimeError):stream(1,'test')
