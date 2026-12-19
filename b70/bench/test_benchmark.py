import json
import unittest
from pathlib import Path

import benchmark as b


class BenchmarkTests(unittest.TestCase):
    def test_retrieval(self):
        prompt, expected, _ = b.retrieval(4096, 0)
        self.assertIn(str(expected[0]), prompt)
        self.assertEqual(b.retrieval(4096, 0)[0], prompt)
        self.assertNotEqual(b.retrieval(4096, 1)[0], prompt)

    def test_exact_json(self):
        row = {
            "kind": "grounding",
            "finish": "stop",
            "expected": {"room": None},
            "answer": '{"room":null}',
        }
        self.assertTrue(b.score(row))
        row["answer"] = '```json\n{"room":null}\n```'
        self.assertFalse(b.score(row))

    def test_parallel(self):
        calls = {
            i: {
                "id": str(i),
                "name": "lookup_weather",
                "arguments": json.dumps({"city": c}),
            }
            for i, c in enumerate(["Oslo", "Paris"])
        }
        row = {
            "kind": "tools2",
            "finish": "tool_calls",
            "expected": ["Paris", "Oslo"],
            "calls": calls,
        }
        self.assertTrue(b.score(row))
        calls[0]["id"] = calls[1]["id"]
        self.assertFalse(b.score(row))

    def test_live_records(self):
        sources = list((Path(__file__).parent / "results").glob("E*.jsonl"))
        self.assertEqual(len(sources), 3)
        for path in sources:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.assertEqual(row["metrics"], b.measure(row))
                row["after"]["request_generation_tokens_count"] += 1
                self.assertNotIn("server_decode_tps", b.measure(row))

    def test_llama_metrics(self):
        before = b.parse_stats("""llamacpp:prompt_tokens_total 140
llamacpp:prompt_tokens_cached_total 0
llamacpp:prompt_seconds_total 0.1
llamacpp:tokens_predicted_total 20
llamacpp:tokens_predicted_seconds_total 0.5
llamacpp:spec_decode_num_draft_tokens_total 15
llamacpp:spec_decode_num_accepted_tokens_total 7
llamacpp:requests_processing 0
llamacpp:private_metric{label="do not retain"} 1
""")
        row = {
            "kind": "test",
            "expected": [],
            "answer": "[]",
            "finish": "stop",
            "elapsed": 1,
            "calls": {},
            "times": [0.25, 0.7],
            "usage": {"prompt_tokens": 100, "completion_tokens": 11},
            "before": before,
            "after": b.parse_stats("""llamacpp:prompt_tokens_total 220
llamacpp:prompt_tokens_cached_total 20
llamacpp:prompt_seconds_total 0.3
llamacpp:tokens_predicted_total 31
llamacpp:tokens_predicted_seconds_total 1
llamacpp:spec_decode_num_draft_tokens_total 25
llamacpp:spec_decode_num_accepted_tokens_total 11
llamacpp:requests_processing 0
"""),
        }
        self.assertNotIn("private_metric", str(before))
        b.keep_deltas(row)
        m = b.measure(row)
        self.assertEqual(m["ttft"], 0.25)
        self.assertAlmostEqual(m["uncached_prompt_tps"], 400)
        self.assertEqual(m["server_decode_tps"], 20)
        self.assertEqual(m["acceptance"], 0.4)
        self.assertEqual(m["cached"], 20)
        row["after"]["llamacpp:tokens_predicted_total"] += 1
        self.assertNotIn("acceptance", b.measure(row))

    def test_stream_timings(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import patch

        events = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"reasoning_content": "ok"}}]},
            {
                "choices": [{"delta": {"content": "[]"}, "finish_reason": "stop"}],
                "timings": {
                    "prompt_n": 80,
                    "cache_n": 20,
                    "prompt_ms": 200,
                    "predicted_n": 11,
                    "predicted_ms": 500,
                    "draft_n": 8,
                    "draft_n_accepted": 6,
                    "debug": "private",
                },
            },
            {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 11}},
        ]
        response = io.BytesIO(
            (
                "".join("data: " + json.dumps(e) + "\n" for e in events)
                + "data: [DONE]\n"
            ).encode()
        )
        args = SimpleNamespace(
            base_url="http://127.0.0.1:8099/v1",
            model="test",
            label="test",
            reasoning=None,
            pid=None,
            timeout=1,
            max_tokens=100,
        )
        with (
            patch.object(b.http, "open", return_value=response),
            patch.object(b, "stats", return_value={}),
            patch.object(
                b.time, "monotonic", side_effect=[0, 0.01, 0.25, 0.75, 0.76, 0.78]
            ),
        ):
            row = b.run(args, "test", 0, 0, ("test", [], {}))
        m = row["metrics"]
        self.assertNotIn("private", str(row))
        self.assertEqual(m["ttft"], 0.25)
        self.assertEqual(m["uncached_prompt_tps"], 400)
        self.assertEqual(m["server_decode_tps"], 20)
        self.assertEqual(m["acceptance"], 0.75)
        row["timings"]["draft_n_accepted"] = 9
        self.assertNotIn("acceptance", b.measure(row))
        row["timings"] = {"prompt_ms": 200, "predicted_ms": 500}
        row["usage"]["prompt_tokens_details"] = {"cached_tokens": 20}
        self.assertEqual(b.measure(row)["uncached_prompt_tps"], 400)
        self.assertEqual(b.measure(row)["server_decode_tps"], 20)
