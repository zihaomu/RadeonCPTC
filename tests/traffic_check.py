"""Test the SSE load harness without GPUs or a network."""
import io
import json
import time
import unittest
from unittest.mock import patch

from traffic import plan, percentiles, stream


def reply(count=1):
    def line(event):
        return b"data: "+json.dumps(event).encode()+b"\n\n"
    return io.BytesIO(line(dict(choices=[dict(token_ids=[12],finish_reason="stop")]))+
                      line(dict(choices=[],usage=dict(prompt_tokens=256,completion_tokens=count),
                                timings=dict(ttft_ms=6)))+b"data: [DONE]\n\n")


class TrafficTest(unittest.TestCase):
    def test_schedule(self):
        jobs = list(plan(8))
        self.assertEqual(len(jobs),64)
        self.assertEqual(sum(j["client"]=="leave" for j in jobs),8)
        self.assertEqual(sum(j["client"]=="slow" for j in jobs),8)
        self.assertEqual(percentiles([4,1,2,3]),{"p50":2,"p95":4})

    def test_stream(self):
        case = next(plan(1))
        for mode,expected,count in [("regular","complete",1),("leave","disconnected",1),
                                    ("regular","error",2)]:
            data = reply(count)
            with patch("traffic.request",return_value=data):
                record = stream("unused",time.monotonic(),dict(case,client=mode),[0]*256)
            self.assertTrue(data.closed)
            self.assertEqual(record["status"],expected)
            self.assertLessEqual(record["sent"],record["chunks"][0][0])
            self.assertLessEqual(record["chunks"][0][0],record["end"])


if __name__=="__main__":
    unittest.main()
