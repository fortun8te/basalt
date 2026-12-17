import io
import json
import unittest
from unittest.mock import patch

import mistral5_probe as probe


class ProbeTest(unittest.TestCase):
    def test_stream(self):
        _, answer = probe.prompt(73, 16)
        events = [{"choices": [{"delta": {"role": "assistant"}}]},
                  {"choices": [{"delta": {"reasoning_content": "read"}}]},
                  {"choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 45, "completion_tokens": 9}}]
        stream = io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events))
        with patch.object(probe.urllib.request, "urlopen", return_value=stream), \
                patch.object(probe.time, "perf_counter", side_effect=[0, 1, 2, 3]):
            row = probe.request("http://localhost", "test", 73, 16, 64)
        self.assertTrue(row["correct"])
        self.assertEqual((row["ttft_s"], row["visible_s"], row["generated"]), (1, 2, 9))

    def test_empty_stream(self):
        with patch.object(probe.urllib.request, "urlopen", return_value=io.BytesIO(b"data: [DONE]\n")):
            with self.assertRaises(RuntimeError):
                probe.request("http://localhost", "test", 73, 0, 64)
