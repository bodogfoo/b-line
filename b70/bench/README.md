# B70 streaming benchmark

[Measured results](results/measurements.md) cover the installed qwen-4-unbound with DFlash-2. [Server metadata](results/qwen-models.json) identifies version v1.1.2 and high default reasoning. We ran E retrieval first, E quality second, then E-off using the same tasks with reasoning disabled per request. No server settings were changed. Both passes found all five keys. Default reasoning wrapped three arrays in Markdown and passed all seven short checks. Disabling reasoning produced clean arrays but missed the Python execution trace and word ordering. One trial per item is insufficient to establish a general intelligence ranking.

Run with Python 3.10+ from this directory. Use a fresh output filename. The CLI only contacts loopback HTTP, does not follow redirects and never executes model-generated calls or code.

```bash
python3 -B -m unittest -v
python3 benchmark.py --model qwen-4-unbound --label E --contexts 4096,16384,32768,65536,131072 --output rerun.jsonl
python3 report.py rerun.jsonl
```

Use `--base-url http://127.0.0.1:8099/v1`, `--suite quality` or `--suite retrieval` for individual suites, `--pid PID` for Linux process memory, `--repeat N` for additional trials with different retrieval documents, and `--reasoning off` only on compatible servers. The label documents the configuration. It does not enable speculation or select weights. Verify the server separately before running. Exit 1 indicates at least one failed check or request. Each JSONL row stores the exact request, SSE choices and usage with timestamps, expected output, response, memory, per-request counters and derived metrics. Counter snapshots are rebased to zero before storage. The benchmark never reads server logs or slot contents and excludes HTTP error bodies and Prometheus labels.

## Interpretation

- The seeded single-key document has a midpoint marker. Context targets are approximate. Read the actual prompt token counts. Reserve 1,024 additional tokens for output or adjust `--max-tokens` on smaller servers. Key checks presence of the marker. Strict requires a bare JSON array with the reference and all integers 1 through 50. This highly predictable continuation favors speculation and does not predict agent throughput.
- Short tasks check single and parallel calls, a Python trace, missing information, two benign sensitive topics and ordering. These are API smoke checks. They do not measure a full Hermes session, sustained stability or population refusal rates.
- TTFT runs from request start until the first reasoning, text or tool delta. Total ends at stream completion. Output includes model reasoning. The server did not break out reasoning token counts. Decode uses reciprocal server time per output token. Input divides uncached tokens by server prefill time. Acceptance divides accepted by proposed draft tokens. These metrics use differences in B-Line counters across a single request with matching token totals. Keep other clients idle. Missing metrics are unavailable. The optional client stream estimate can be distorted by grouped events and is omitted for tool calls.
- Linux memory values are snapshots before and after requests. VRAM sums resident DRM VRAM per client for the server process. RSS excludes other processes. These observations cannot establish transient peaks.


## llama.cpp and Glimmer timing support

The CLI also reads the local Glimmer API and llama.cpp final SSE `timings`. Per-request timings have priority over global llama.cpp metrics. The benchmark uses `prompt_n` or uncached usage for input and computes decode as (generated tokens − 1) / generation seconds. The first token comes from prefill. A single output token has no measurable decode rate. TTFT remains a client measurement, including queuing and waiting for the first nonempty output. An initial role-only event does not count.

Draft acceptance is `draft_n_accepted / draft_n`. Draft proposals never enter the output throughput numerator. Absent or inconsistent counts produce no acceptance estimate. If timings are missing, llama.cpp servers started with `--metrics` can supply differences in `llamacpp:` counters. This fallback requires matching generated and prompt counts, including cache hits, and rejects active requests at the snapshot boundaries. Keep the server idle between trials. Server counters can be rounded, so per-request timings are preferred. Local offline fixtures follow llama.cpp revision `59b716523` in `tools/server/server-common.{cpp,h}` and `server-task.cpp`.
