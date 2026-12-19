"""Render benchmark JSONL files as Markdown tables."""

import json
import sys
from pathlib import Path


def render(source):
    rows = [json.loads(line) for line in Path(source).read_text().splitlines()]
    print("##", Path(source).name)
    print()
    print(
        "| Probe | Prompt | Cached | Output | TTFT s | Total s | Input t/s | Decode t/s | Accepted / proposed | Accepted % | Key | Strict |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    total = 0
    samples = []
    for r in rows:
        m = r["metrics"]

        def fmt(k, mul=1, m=m):
            val = m.get(k)
            return "—" if val is None else f"{val * mul:.2f}"

        key = "—"
        if r["kind"] == "retrieval":
            key = "yes" if str(r["expected"][0]) in r["answer"] else "no"
        passed = "yes" if m["passed"] else "no"
        total += m["passed"]
        print(
            "|",
            r["kind"],
            "|",
            m["prompt"],
            "|",
            m["cached"],
            "|",
            m["completion"],
            "|",
            fmt("ttft"),
            "|",
            fmt("elapsed"),
            "|",
            fmt("uncached_prompt_tps"),
            "|",
            fmt("server_decode_tps"),
            "|",
            f"{m['accepted']:g} / {m['proposed']:g}" if "acceptance" in m else "—",
            "|",
            fmt("acceptance", 100),
            "|",
            key,
            "|",
            passed,
            "|",
        )
        samples += [r["mem_before"], r["mem_after"]]
    print(f"\nStrict passes {total}/{len(rows)}.\n")
    for key, label in [
        ("rss_kib", "Server RSS"),
        ("drm_resident_vram_kib", "Server resident VRAM"),
        ("host_available_kib", "Available host memory"),
    ]:
        vals = [sample[key] / 2**20 for sample in samples if key in sample]
        if vals:
            print(f"- {label} from {min(vals):.3f} to {max(vals):.3f} GiB")


if __name__ == "__main__":
    for i, path in enumerate(sys.argv[1:]):
        if i:
            print()
        render(path)
