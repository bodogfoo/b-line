import io, json, unittest
from types import SimpleNamespace
from unittest.mock import patch
import api


class Tests(unittest.TestCase):
    def run_tokens(self, parts, end="STOP"):
        lines = (
            "BEGIN 100 0\n"
            + "".join("T " + s.encode().hex() + "\n" for s in parts)
            + end
            + "\n"
        )
        fake = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(lines))
        with (
            patch.multiple(api, worker=fake, tpl=None, ctx=4096, create=True),
            patch.object(api, "render", return_value="rendered"),
        ):
            return list(
                api.generate(
                    dict(
                        messages=[],
                        tools=[
                            dict(
                                function=dict(
                                    name="lookup",
                                    parameters={
                                        "properties": {"x": {"type": "integer"}}
                                    },
                                )
                            )
                        ],
                    )
                )
            )

    def test_parallel(self):
        tool = [
            " to=lookup",
            "<|message|>",
            '<atem:function_calls>\n<atem:invoke name="lookup">\n<atem:parameter name="x">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
        ]
        calls, finish = self.run_tokens(
            tool + ["<|eom|>", "<|start|>", "assistant"] + tool
        )
        self.assertEqual(finish[0], "tool_calls")
        self.assertEqual(
            [json.loads(t["function"]["arguments"]) for t in calls["tool_calls"]],
            [{"x": 3}] * 2,
        )

    def test_channels(self):
        events = self.run_tokens(
            [
                " to=self",
                "<|message|>",
                "abc",
                "<|eom|>",
                "<|start|>",
                "assistant to=user",
                "<|message|>",
                "def",
            ]
        )
        self.assertEqual(
            events[:-1], [{"reasoning_content": "abc"}, {"content": "def"}]
        )

    def test_stop(self):
        self.assertEqual(self.run_tokens([])[0][0], "stop")

    def test_reject(self):
        with self.assertRaises(ValueError):
            self.run_tokens([" to=unknown", "<|message|>", "xyz"])

    def test_truncate(self):
        self.assertEqual(
            self.run_tokens([" to=lookup", "<|message|>", "<atem:"], "LENGTH")[0][0],
            "length",
        )
