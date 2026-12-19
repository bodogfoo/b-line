# Optional rank-two adapter

Use a separate file and process for this comparison. The original model is unchanged. The only accepted source is [mrfakename's 1.5 GGUF adapter](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF/tree/765cb7ae2727d12af19b7b1ab97ff3bab1cf8e64), pinned by SHA-256. Its effect on benign refusal frequency, task success and speculative acceptance must be measured separately.

From the repository root with Python 3.11+, the Hugging Face CLI, NumPy and the gguf Python package available, set DATA to the data root containing int4 and weights directories. Skip export if a verified file is already present.

```bash
python3 b70/acquire.py "$DATA" adapter --download
python3 b70/export_adapter.py "$DATA/weights/abliteration-lora.gguf" "$DATA/weights/adapter.bin"
export MUSE_ADAPTER="$DATA/weights/adapter.bin"
echo "ff139d6d10cf8a276d5b0e53b8475ade0d48389f5db3809f5876e04a79855ec2  $MUSE_ADAPTER" | sha256sum --check
source /opt/intel/oneapi/setvars.sh
icpx -O2 -std=c++20 -fsycl b70/test_adapter.cpp -o build/test-adapter
ONEAPI_DEVICE_SELECTOR=level_zero:gpu build/test-adapter
```

Pass MUSE_ADAPTER as an absolute path to the native SYCL worker at launch. Unset it and start a fresh worker to restore the base. Never share prefix KV across variants.

The format starts with eight ASCII bytes MUSE15R2 followed by little-endian FP32 matrices. Each of 52 layers stores attention output then feed-forward down projection, each A [2, input width] then B [6656, 2], in row-major order. Input widths are 4096 and 19968. The exporter retains all 208 GGUF matrices without rotation or transposition. Only query/key tensors need rotary layout conversion. A zero GGUF alpha means unit multiplier in [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-adapter.h). Add B(Ax) to each projection result before post-normalization. One GPU dispatch per affected projection computes both reductions and updates. This adds 104 dispatches per forward batch and 15,548,416 bytes of device weights.

The standalone test covers all 104 projections with three input rows, including strided feed-forward data. The maximum absolute difference versus a double-precision CPU calculation on this host was 6.08340525e-08. This checks the low-rank update alone. It does not validate end-to-end logits or the model's quality.
