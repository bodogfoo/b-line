# B-Line upstream and implementation notes

## Upstream as inspected on 19 December 2026

The isolated branch starts from [v1.2.0-preview, d6295bd](https://github.com/nxtlvlyt/b-line/tree/d6295bd46a5ecb24e94ee324461951aa59ee8a3f). I inspected the remote refs, the [pull request list](https://github.com/nxtlvlyt/b-line/pulls?q=is%3Apr) including closed PRs, and the checkout. The ten advertised branch names included main, three release branches for v1.1.2 through v1.2.0-preview, a DS41 release branch, Qwen preview, two bugfix branches, c838-logprobs and v1.0-dev. [PR 48](https://github.com/nxtlvlyt/b-line/pull/48) added the host preview. [PR 49](https://github.com/nxtlvlyt/b-line/pull/49) concerns idle model unloading. I found no published GPU Muse implementation among the PR titles. I did not verify every branch's full source.

* [Muse upstream](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/docs/muse-glimmer.md) includes text config, checkpoint validation and loading, tokenizer, Jinja support and F32 CPU forward. The original build lists only host sources in src/arch/muse/sources.cmake. The local extension reuses those readers and the Model interface. No GGUF conversion, GPTQ rounding or change to the original weights is necessary.
* [B-Line W4A8](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/src/kernels/gemm/w4a8_rows.hpp) has useful ESIMD/XMX tiling and INT8 activation code for other models. Its signed INT4 dot products and 128-column scales do not implement the fractional offset and 256-column groups required here. The one-token path unpacks the original nibbles in registers, multiplies by F16 metadata in F32, rounds trained weights to BF16 and accumulates against F32 activations. Single-token decode does not yet use XMX or A8.
* [GQA](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/include/xenithium/kernels/attention/gqa.hpp) includes windowed Flint attention and global NoPE. Muse combines 16 queries per KV head, a separate gate, head width 128, local-only rotation, query gain 3.87 and a 2048-token window. The device code computes 128-token softmax partials, merges them with a common maximum and applies the gate. Local ring buffers and global caches are F32.
* [Serving registry](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/src/serve/registry.cpp) does not register Muse. The serving adapter here runs one sequence at a time. The upstream batch scheduler, dynamic prefix tree, continuous batching and concurrent slot management would require a Muse step-model adapter. The upstream parity CLI keeps every prompt logit row, about 49.33 GiB for 65536 tokens. Model::forward instead retains the final row only. The local patch also skips the final head on every other prefill row. Model::forward_all remains available for reference comparisons.

## DFlash-2

The [official BF16 assistant config](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/blob/main/config.json) has five noncausal layers, width 6656, Q/KV 32/8, head width 128, window 2048, selector top 16, block 16, mask 201818 and target IDs 1, 13, 25, 37 and 49. These dimensions are consistent with the basic [B-Line parser checks](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/src/arch/common/dflash.cpp#L75-L173). Matching dimensions alone do not establish tensor, hidden-state or output-head compatibility. The [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/blob/main/config.json) specifies fractional_q4 group 256. The common drafter loader only accepts symmetric group-128 GPTQ for quantized configs and its [weight plan](https://github.com/nxtlvlyt/b-line/blob/d6295bd46a5ecb24e94ee324461951aa59ee8a3f/src/arch/common/dflash_plan.cpp) does not read the packed names.

The current single-token forward lacks feature taps, batched target verification and rollback of overwritten local ring slots. Reusing the common speculative engine would require all three, plus exposing the shared embeddings and output projection with Muse's normalization and logit transform. Measure accepted draft tokens / proposed draft tokens separately from committed output tokens per second. A sequential target re-run cannot amortize dense weight reads. No drafter acceptance, acceleration or adaptation result has been established.

## Memory estimates

The text matrices contain 27,853,389,824 weights. At 0.5 bytes per code plus 4 bytes per 256 weights, they occupy 14,361,904,128 bytes before norms. A decode reads roughly 13.67 GB of matrix data if it fetches every projection once, excluding the full embedding table. With one-row prefill the F32 KV allocation is (39 × 2048 + 13 × capacity) × 2 × 2 × 128 × 4 bytes at the requested capacities. That gives 1.777 GiB at 65536 and 3.402 GiB at 131072, before runtime and scratch. Allocation does not establish usable retrieval length. In reference mode processing each input token individually still requires a dense model pass, and global attention grows quadratically in total prefill work.

## Checks

On the unmodified upstream checkout, g++ 13.3 with -O3 -march=native -std=c++20 and tests/test_muse_host.cpp passed 49 checks with zero failures. The external checkpoint check was skipped. NumPy 2.5.4 recomputation with OPENBLAS_NUM_THREADS=1 python3 tests/muse_ref.py --check tests/data/muse reported zero maximum difference on both the ordinary and greedy reference rows. These tests cover the supplied four-layer fixtures and do not measure the 30B model.

The added tests/test_muse_sycl.cpp compares an independent CPU execution with GPU execution and checks identical replay after reset for both. On this B70, the four-layer INT4 fixture yielded 82,880 finite logits, mean absolute difference 3.60095693e-07, maximum absolute difference 2.84612179e-06 and 259/259 identical argmax tokens. The local window was 8 tokens. The global cache crossed two 128-token boundaries. Explicit GPU allocations were 1,546,752 bytes including 145,408 KV bytes. This test does not exercise production model dimensions.

Run from the repository root with oneAPI installed.

```bash
source /opt/intel/oneapi/setvars.sh >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
MUSE_MAIN=tests/test_muse_sycl.cpp tools/muse-forward/build-sycl.sh build/test-muse-gpu
build/test-muse-gpu
# Optional, needs the full INT4 folder and exclusive room on the GPU
build/test-muse-gpu "$MODEL_DIR"
MUSE_MAIN=b70/worker.cpp tools/muse-forward/build-sycl.sh build/worker-sycl
XEN_MUSE_SYCL=1 build/worker-sycl "$MODEL_DIR" 65536
```

Without XEN_MUSE_SYCL=1 the worker uses the CPU. The SYCL path requires the packed INT4 target. Model upload uses host staging copies, released after successful initialization. Do not run alongside another deployment if insufficient VRAM is available.

## Grouped prefill

The GPU build also needs Intel oneDNN. It reads DNNLROOT when set and otherwise uses /opt/intel/oneapi/dnnl/latest. Set XEN_MUSE_PREFILL to a maximum input block size between 2 and 1024. An unset value or 1 selects the single-token F32 reference. The oneDNN path converts the trained BF16 grid and input activations to FP16 for matrix multiplication, with F32 outputs. It expands one projection at a time into shared scratch space, reuses that matrix across the block, and submits grouped QK and probability × V matmuls using the same in-order queue. This permits oneDNN to select XMX kernels. No hardware counter measurements establish utilization. Softmax uses F32, with normalized probabilities cast to FP16 before the V product. Decode of single tokens continues through the original device path. Floating-point differences may change generation. Measure model quality before adopting this mode.

For a block size B, local rings have min(context, 2048+B−1) rows. This preserves the first query's history even after appending all B keys. Each query can read only its own 2048-token causal window. The global layers retain all prior positions. A query stripe limits scratch to 33,554,432 scores, independent of sequence length. The F32 score and FP16 probability buffers together take at most 192 MiB. There are also two FP16 staging panels for keys and values, activation buffers, a reusable projection workspace and internal runtime storage.

Run these checks from the repository root after building the parity binary.

```bash
python3 tests/test_muse_prefill_indices.py
XEN_MUSE_PREFILL=64 build/test-muse-gpu
```

The first test checks index arithmetic at 65536, 131072, 135168 and 1048576 positions. It cannot establish successful inference at those lengths. The second test used the B70 with four-layer tiny INT4 weights, 259 tokens, 64-row blocks, 8-token local attention, and a final partial block. The last row differed from incremental device inference by 0.000404722214 mean and 0.0015296042 maximum absolute logit difference, with argmax 160 in both. Run the binary with the official checkpoint as its sole argument for a separate four-token comparison. The parity tests expect the original weights, with MUSE_ADAPTER unset. When the optional LoRA adapter is enabled, its low-rank updates run on each row before the attention and FFN post-norms.
