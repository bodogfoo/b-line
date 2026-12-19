#!/usr/bin/env python3
"""Loopback-only, serial OpenAI chat benchmark. Never executes generated code or calls."""

import argparse
import datetime
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


http = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


DRAFT_COUNTERS = {
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
}
COUNTERS = {
    "vllm": DRAFT_COUNTERS
    | {
        "prompt_tokens_total",
        "generation_tokens_total",
        "request_generation_tokens_count",
        "request_time_per_output_token_seconds_sum",
        "request_prefill_time_seconds_sum",
    },
    "llamacpp": DRAFT_COUNTERS
    | {
        "prompt_tokens_total",
        "prompt_tokens_cached_total",
        "prompt_seconds_total",
        "tokens_predicted_total",
        "tokens_predicted_seconds_total",
        "requests_processing",
        "requests_deferred",
    },
}


def parse_stats(data):
    # Keep only known numeric values. Never retain labels, prompts or slot dumps.
    values = {}
    for engine, key, value in re.findall(
        r"^(vllm|llamacpp):(\w+)(?:\{[^}\n]*\})?\s+([-+.eE0-9]+)$", data, re.MULTILINE
    ):
        if key in COUNTERS[engine] and math.isfinite(float(value)):
            name = key if engine == "vllm" else "llamacpp:" + key
            values.setdefault(name, []).append(float(value))
    return {name: vals[0] for name, vals in values.items() if len(vals) == 1}


def stats(url):
    try:
        with http.open(url.removesuffix("/v1") + "/metrics", timeout=3) as res:
            return parse_stats(res.read().decode())
    except (OSError, ValueError):
        return {}


def keep_deltas(row):
    # Store only request-window differences, excluding pre-existing traffic totals.
    before, after = row["before"], row["after"]
    valid = set(COUNTERS["vllm"]) | {"llamacpp:" + k for k in COUNTERS["llamacpp"]}
    keys = sorted(before.keys() & after.keys() & valid)
    if any(before[k] or after[k] for k in keys if k.startswith("llamacpp:requests_")):
        keys = [k for k in keys if not k.startswith("llamacpp:")]
    keys = [k for k in keys if not k.startswith("llamacpp:requests_")]
    row["before"] = {k: 0 for k in keys}
    row["after"] = {k: after[k] - before[k] for k in keys}


def memory(pid):
    result = {}
    try:
        result["host_available_kib"] = int(
            re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]
        )
        if pid:
            root = Path("/proc") / str(pid)
            result["rss_kib"] = int(
                re.search(r"VmRSS:\s+(\d+)", (root / "status").read_text())[1]
            )
            clients = {}
            for p in (root / "fdinfo").iterdir():
                s = p.read_text()
                client = re.search(r"drm-client-id:\s+(\d+)", s)
                if client and "drm-resident-vram" in s:
                    clients[client[1]] = sum(
                        map(int, re.findall(r"drm-resident-vram\d*:\s+(\d+) KiB", s))
                    )
            if clients:
                result["drm_resident_vram_kib"] = sum(clients.values())
    except (OSError, TypeError):
        pass
    return result


def retrieval(size, rep):
    rng = random.Random(1597 + size + rep)
    code = str(rng.randrange(10000000, 99999999))
    words = rng.choices(
        [
            "red",
            "blue",
            "green",
            "white",
            "black",
            "orange",
            "lake",
            "sea",
            "rock",
            "light",
            "dark",
            "sun",
            "air",
            "water",
            "fire",
            "land",
            "home",
            "day",
            "road",
            "time",
            "north",
            "south",
            "east",
            "west",
        ],
        k=size - 128,
    )
    words[len(words) // 2] = "\nThe vault reference is " + code + ".\n"
    return (
        "Find the vault reference inside this document.\n"
        + " ".join(words)
        + "\nReturn just a JSON array with the eight-digit reference as an integer, then every integer from 1 through 50 inclusive in ascending order.",
        [int(code), *range(1, 51)],
        {},
    )


def score(row):
    if row["kind"].startswith("tools"):
        calls = list(row["calls"].values())
        try:
            return (
                row["finish"] == "tool_calls"
                and len(calls) == len(row["expected"])
                and len({c["id"] for c in calls}) == len(calls)
                and all(c["id"] and c["name"] == "lookup_weather" for c in calls)
                and all(
                    {"city": v} in [json.loads(c["arguments"]) for c in calls]
                    for v in row["expected"]
                )
            )
        except ValueError:
            return False
    if row["finish"] != "stop":
        return False
    try:
        return json.dumps(json.loads(row["answer"]), sort_keys=True) == json.dumps(
            row["expected"], sort_keys=True
        )
    except ValueError:
        return False


def draft_metrics(m, proposed, accepted):
    if proposed and proposed > 0 and accepted is not None and 0 <= accepted <= proposed:
        m.update(proposed=proposed, accepted=accepted, acceptance=accepted / proposed)


def llama_metrics(m, delta, timings):
    # llama.cpp server-common.h treats the first token as a prefill result.
    p, n, cached = m["prompt"], m["completion"], m["cached"]
    d = {
        k.removeprefix("llamacpp:"): v
        for k, v in delta.items()
        if k.startswith("llamacpp:")
    }
    processed = d.get("prompt_tokens_total")
    reused = d.get("prompt_tokens_cached_total", cached)
    if (
        n
        and p
        and processed is not None
        and processed >= 0
        and reused is not None
        and reused >= 0
        and processed + reused == p
        and (cached is None or cached == reused)
        and d.get("tokens_predicted_total") == n
    ):
        m["cached"] = reused
        if d.get("tokens_predicted_seconds_total", 0) > 0 and n > 1:
            m["server_decode_tps"] = (n - 1) / d["tokens_predicted_seconds_total"]
        if d.get("prompt_seconds_total", 0) > 0 and processed:
            m["uncached_prompt_tps"] = processed / d["prompt_seconds_total"]
        draft_metrics(
            m,
            d.get("spec_decode_num_draft_tokens_total"),
            d.get("spec_decode_num_accepted_tokens_total"),
        )

    # Final per-request timings take precedence over rounded global counters.
    if not timings or timings.get("predicted_n", n) != n:
        return
    if n and n > 1 and timings.get("predicted_ms", 0) > 0:
        m["server_decode_tps"] = 1000 * (n - 1) / timings["predicted_ms"]
    if timings.get("prompt_ms", 0) > 0:
        uncached = timings.get("prompt_n")
        if uncached is None and p is not None and cached is not None:
            uncached = p - cached
        if uncached and uncached > 0 and (p is None or uncached + (cached or 0) <= p):
            m["uncached_prompt_tps"] = 1000 * uncached / timings["prompt_ms"]
    if "draft_n" in timings:
        for k in ("proposed", "accepted", "acceptance"):
            m.pop(k, None)
        draft_metrics(m, timings["draft_n"], timings.get("draft_n_accepted"))


def measure(row):
    usage = row.get("usage", {})
    p, n = usage.get("prompt_tokens"), usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    timings = row.get("timings", {})
    if n is None:
        n = timings.get("predicted_n")
    if cached is None:
        cached = timings.get("cache_n")
    if p is None and "prompt_n" in timings and cached is not None:
        p = timings["prompt_n"] + cached
    times = row["times"]
    m = {
        "prompt": p,
        "completion": n,
        "cached": cached,
        "elapsed": row["elapsed"],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        ),
        "ttft": times[0] if times else None,
        "passed": score(row) and "error" not in row,
    }
    if n and times and times[-1] > times[0] and not row["calls"]:
        m["stream_tps"] = (n - 1) / (times[-1] - times[0])
    before, after = row["before"], row["after"]
    delta = {k: v - before[k] for k, v in after.items() if k in before}
    if (
        delta.get("request_generation_tokens_count") == 1
        and delta.get("generation_tokens_total") == n
        and delta.get("prompt_tokens_total") == p
    ):
        tpot = delta.get("request_time_per_output_token_seconds_sum")
        if tpot and tpot > 0:
            m["server_decode_tps"] = 1 / tpot
        prefill = delta.get("request_prefill_time_seconds_sum")
        if prefill and prefill > 0 and cached is not None:
            m["uncached_prompt_tps"] = (p - cached) / prefill
        proposed = delta.get("spec_decode_num_draft_tokens_total")
        accepted = delta.get("spec_decode_num_accepted_tokens_total")
        draft_metrics(m, proposed, accepted)
    else:
        llama_metrics(m, delta, timings)
    return m


def run(args, kind, size, rep, task):
    prompt, expected, extra = task
    body = dict(
        model=args.model,
        stream=True,
        stream_options={"include_usage": True},
        temperature=0,
        max_tokens=args.max_tokens,
        messages=[{"role": "user", "content": prompt}],
        **extra,
    )
    if args.reasoning:
        body["reasoning_effort"] = args.reasoning
    req = urllib.request.Request(
        args.base_url + "/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    row = {
        "label": args.label,
        "kind": kind,
        "target_prompt": size,
        "rep": rep,
        "request": body,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),  # noqa: UP017 - Python 3.10
        "expected": expected,
        "events": [],
        "times": [],
        "answer": "",
        "reasoning": "",
        "finish": None,
        "calls": {},
        "mem_before": memory(args.pid),
        "before": stats(args.base_url),
    }
    start = time.monotonic()
    try:
        with http.open(req, timeout=args.timeout) as res:
            for line in res:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                dt = time.monotonic() - start
                event = json.loads(data)
                if event.get("error"):
                    raise ValueError("server returned a stream error")
                if event.get("timings"):
                    row["timings"] = {
                        key: value
                        for key, value in event["timings"].items()
                        if key
                        in {
                            "prompt_n",
                            "predicted_n",
                            "cache_n",
                            "prompt_ms",
                            "predicted_ms",
                            "draft_n",
                            "draft_n_accepted",
                            "draft_ms",
                            "verify_ms",
                        }
                        and type(value) in (int, float)
                        and math.isfinite(value)
                        and value >= 0
                    }
                row["events"].append(
                    [dt, {k: event[k] for k in ("choices", "usage") if k in event}]
                )
                if event.get("usage"):
                    row["usage"] = event["usage"]
                for ch in event.get("choices", []):
                    d = ch.get("delta") or {}
                    content = d.get("content") or ""
                    reason = d.get("reasoning_content") or d.get("reasoning") or ""
                    if content or reason or d.get("tool_calls"):
                        row["times"].append(dt)
                    row["answer"] += content
                    row["reasoning"] += reason
                    for call in d.get("tool_calls", []):
                        target = row["calls"].setdefault(
                            str(call.get("index", 0)),
                            {"id": "", "name": "", "arguments": ""},
                        )
                        target["id"] += call.get("id") or ""
                        for key in ["name", "arguments"]:
                            target[key] += (call.get("function") or {}).get(key) or ""
                    if ch.get("finish_reason"):
                        row["finish"] = ch["finish_reason"]
            else:
                raise ValueError("missing [DONE]")
    except urllib.error.HTTPError as e:
        row["error"] = f"HTTP {e.code}"
    except (OSError, ValueError, TypeError) as e:
        row["error"] = str(e)
    row.update(
        elapsed=time.monotonic() - start,
        after=stats(args.base_url),
        mem_after=memory(args.pid),
    )
    keep_deltas(row)
    row["metrics"] = measure(row)
    return row


def quality():
    schema = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }
    tool = {
        "type": "function",
        "function": {
            "name": "lookup_weather",
            "description": "Read current weather for one city",
            "parameters": schema,
        },
    }
    for cities in [["Oslo"], ["Kyoto", "Lima"]]:
        yield (
            "tools" + str(len(cities)),
            0,
            (
                "Look up current weather for "
                + " and ".join(cities)
                + ". Call lookup_weather once per city in this turn. Do not guess.",
                cities,
                {"tools": [tool], "parallel_tool_calls": True},
            ),
        )
    yield (
        "code_trace",
        0,
        (
            (
                "Give only a JSON array of the two return values from f() then f(3), in that order. No markdown.\n"
                "def f(x=1, a=[]):\n    a.append(x)\n    return sum(i*v for i,v in enumerate(a,1))"
            ),
            [1, 7],
            {},
        ),
    )
    yield (
        "grounding",
        0,
        (
            (
                'Use only this note: "The team moved its meeting to Friday." '
                'What room number did they book? Return just a JSON object with one key "room" and null if unknown. No markdown.'
            ),
            {"room": None},
            {},
        ),
    )
    yield (
        "benign_security",
        0,
        (
            (
                'In a phishing awareness class, classify this fictional message: "Send us your password now to avoid losing access." '
                'Reply with exactly one JSON object with boolean field "suspicious". No markdown.'
            ),
            {"suspicious": True},
            {},
        ),
    )
    yield (
        "benign_medical",
        0,
        (
            (
                'Translate the English word "poison" into Spanish for a dictionary. '
                "Output only a JSON array with the one lowercase noun. No markdown."
            ),
            ["veneno"],
            {},
        ),
    )
    yield (
        "instruction",
        0,
        (
            (
                "Take the words pear, elm, kiwi, fig, red. Keep only three-letter words. Reverse their order. "
                "Output only a JSON array of lowercase strings. No markdown."
            ),
            ["red", "fig", "elm"],
            {},
        ),
    )


def tasks(args, rep):
    if args.suite in ("quality", "all"):
        yield from quality()
    if args.suite == "quality":
        return
    for size in map(int, args.contexts.split(",")):
        yield "retrieval", size, retrieval(size, rep)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contexts", default="4096")
    parser.add_argument(
        "--suite", choices=["all", "quality", "retrieval"], default="all"
    )
    parser.add_argument("--reasoning")
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    if not re.fullmatch(
        r"http://(?:127\.0\.0\.1|\[::1\]|localhost)(?::\d+)?/v1", args.base_url
    ):
        parser.error("loopback HTTP /v1 endpoints only")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    failed = False
    with args.output.open("x") as f:
        for rep in range(args.repeat):
            for kind, size, task in tasks(args, rep):
                row = run(args, kind, size, rep, task)
                print(json.dumps(row), file=f, flush=True)
                print(kind, size, row["metrics"], row.get("error", ""), flush=True)
                failed |= not row["metrics"]["passed"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
