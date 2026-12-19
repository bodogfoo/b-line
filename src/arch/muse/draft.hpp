#pragma once
#include "draft_kernels.hpp"
#include "draft_weights.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace xenithium::arch::muse {

template<class Matrix>
struct Draft {
  static constexpr int Layers = 5;
  // target_layer_ids = [1, 13, 25, 37, 49] are layer INPUTS = outputs of layers [0, 12, 24, 36, 48]
  static constexpr std::array<int, Layers> TargetLayers = {0, 12, 24, 36, 48};

  bool active = false;
  int max_ctx_rows = 512;
  Matrix fc;
  float *hidden_norm = nullptr;
  float *norm = nullptr;
  float *inv_freq = nullptr;
  sycl::half *prev_emb = nullptr;
  sycl::half *next_emb = nullptr;
  sycl::half *gate_proj_w = nullptr; // [R, W]

  struct DraftLayer {
    float *in_norm = nullptr;
    float *post_norm = nullptr;
    float *q_norm = nullptr;
    float *k_norm = nullptr;
    float *attn_conv_base = nullptr;
    sycl::half *attn_conv_proj = nullptr; // [4*G, W]
    float *mlp_conv_base = nullptr;
    sycl::half *mlp_conv_proj = nullptr;  // [4*G, W]
    Matrix q_proj, kv_proj, o_proj;
    Matrix gate_up, down;
    float *keys = nullptr;   // [Ring, K]
    float *values = nullptr; // [Ring, K]
  };
  std::array<DraftLayer, Layers> layers;

  // Scratch buffers on device
  float *ctx_feat = nullptr;   // [max_ctx_rows, Features]
  float *ctx_hid = nullptr;    // [max_ctx_rows, W]
  float *ctx_kv = nullptr;     // [max_ctx_rows, 2*K]
  float *x = nullptr;          // [Block, W]
  float *x_norm = nullptr;     // [Block, W]
  float *q_buf = nullptr;      // [Block, Q]
  float *kv_buf = nullptr;     // [Block, 2*K]
  float *attn_out = nullptr;   // [Block, Q]
  float *mlp_in = nullptr;     // [Block, W]
  float *mlp_mid = nullptr;    // [Block, 2*N]
  float *mlp_act = nullptr;    // [Block, N]
  float *conv_dyn = nullptr;   // [Block, 4*G]
  float *conv_in = nullptr;    // [Block, W]
  float *logits = nullptr;     // [Block, V]
  float *gate_out = nullptr;   // [Block, R]
  int32_t *top_local = nullptr;// [Block * Chunks * Top]
  int32_t *top_ids = nullptr;  // [Block * Top]
  int32_t *out_tokens = nullptr;// [Block]

  bool enabled() const { return active; }

  void reset() {}

  template<class Target>
  void load(Target &t) {
    const char *path = std::getenv("XEN_MUSE_DRAFT");
    if (!path || !*path) return;
    max_ctx_rows = std::max(16, t.prefill_size());
    DraftReader r(path);
    fc = r.pack(t, "fc", draft_impl::W, draft_impl::Features);
    hidden_norm = r.gain(t, "hidden_norm.weight", draft_impl::W);
    norm = r.gain(t, "norm.weight", draft_impl::W);
    prev_emb = r.half_matrix(t, "candidate_selector.predecessor_codebook", draft_impl::V, draft_impl::R);
    next_emb = r.half_matrix(t, "candidate_selector.successor_codebook", draft_impl::V, draft_impl::R);
    gate_proj_w = r.half_matrix(t, "candidate_selector.hidden_projection.weight", draft_impl::R, draft_impl::W);

    std::vector<float> inv(64);
    for (int j = 0; j < 64; ++j) inv[j] = 1.f / std::pow(500000.f, float(2 * j) / 128.f);
    inv_freq = t.upload(inv);

    for (int i = 0; i < Layers; ++i) {
      std::string p = "layers." + std::to_string(i) + ".";
      auto &l = layers[i];
      l.in_norm = r.gain(t, p + "input_layernorm.weight", draft_impl::W);
      l.post_norm = r.gain(t, p + "post_attention_layernorm.weight", draft_impl::W);
      l.q_norm = r.gain(t, p + "self_attn.q_norm.weight", 128);
      l.k_norm = r.gain(t, p + "self_attn.k_norm.weight", 128);
      l.attn_conv_base = r.gain(t, p + "attention_conv.base_kernel", draft_impl::W, true);
      l.attn_conv_proj = r.half_matrix(t, p + "attention_conv.kernel_projection.weight", 4 * draft_impl::G, draft_impl::W);
      l.mlp_conv_base = r.gain(t, p + "mlp_conv.base_kernel", draft_impl::W, true);
      l.mlp_conv_proj = r.half_matrix(t, p + "mlp_conv.kernel_projection.weight", 4 * draft_impl::G, draft_impl::W);
      l.q_proj = r.pack(t, p + "self_attn.q_proj", draft_impl::Q, draft_impl::W);
      l.kv_proj = r.pack(t, p + "self_attn.k_proj", draft_impl::K, draft_impl::W, p + "self_attn.v_proj");
      l.o_proj = r.pack(t, p + "self_attn.o_proj", draft_impl::W, draft_impl::Q);
      l.gate_up = r.pack(t, p + "mlp.gate_proj", draft_impl::N, draft_impl::W, p + "mlp.up_proj");
      l.down = r.pack(t, p + "mlp.down_proj", draft_impl::W, draft_impl::N);
      l.keys = t.alloc(size_t(draft_impl::Ring) * draft_impl::K);
      l.values = t.alloc(size_t(draft_impl::Ring) * draft_impl::K);
    }

    ctx_feat = t.alloc(size_t(max_ctx_rows) * draft_impl::Features);
    ctx_hid = t.alloc(size_t(max_ctx_rows) * draft_impl::W);
    ctx_kv = t.alloc(size_t(max_ctx_rows) * 2 * draft_impl::K);
    x = t.alloc(size_t(draft_impl::Block) * draft_impl::W);
    x_norm = t.alloc(size_t(draft_impl::Block) * draft_impl::W);
    q_buf = t.alloc(size_t(draft_impl::Block) * draft_impl::Q);
    kv_buf = t.alloc(size_t(draft_impl::Block) * 2 * draft_impl::K);
    attn_out = t.alloc(size_t(draft_impl::Block) * draft_impl::Q);
    mlp_in = t.alloc(size_t(draft_impl::Block) * draft_impl::W);
    mlp_mid = t.alloc(size_t(draft_impl::Block) * 2 * draft_impl::N);
    mlp_act = t.alloc(size_t(draft_impl::Block) * draft_impl::N);
    conv_dyn = t.alloc(size_t(draft_impl::Block) * 4 * draft_impl::G);
    conv_in = t.alloc(size_t(draft_impl::Block) * draft_impl::W);
    logits = t.alloc(size_t(draft_impl::Block) * draft_impl::V);
    gate_out = t.alloc(size_t(draft_impl::Block) * draft_impl::R);
    top_local = t.template alloc<int32_t>(size_t(draft_impl::Block) * draft_impl::Chunks * draft_impl::Top);
    top_ids = t.template alloc<int32_t>(size_t(draft_impl::Block) * draft_impl::Top);
    out_tokens = t.template alloc<int32_t>(draft_impl::Block);
    t.q.wait_and_throw();
    active = true;
  }

  template<class Target>
  void capture(Target &t, int layer, const float *h, int pos, int rows) {
    int slot = -1;
    for (int i = 0; i < Layers; ++i) {
      if (TargetLayers[i] == layer) { slot = i; break; }
    }
    if (slot < 0) return;
    int take = std::min(rows, max_ctx_rows);
    int off = rows - take;
    float *cf = ctx_feat;
    t.q.parallel_for(sycl::range<1>(size_t(take) * draft_impl::W), [=](sycl::id<1> id) {
      size_t idx = id[0];
      size_t r = idx / draft_impl::W, c = idx % draft_impl::W;
      cf[r * draft_impl::Features + size_t(slot) * draft_impl::W + c] =
          h[(off + r) * draft_impl::W + c];
    });
    if (slot == Layers - 1) {
      // Immediately inject all captured rows into each draft layer's sliding-window KV ring.
      // Chunk fc into <=16-row tiles so we never exceed target's oneDNN prefill scratch width.
      int start_pos = pos + off;
      for (int r = 0; r < take; r += 16) {
        int chunk = std::min(16, take - r);
        t.template fused<16>(fc, ctx_feat + size_t(r) * draft_impl::Features,
                             ctx_hid + size_t(r) * draft_impl::W, chunk, draft_impl::Features);
      }
      rmsnorm_rows(t.q, take, draft_impl::W, ctx_hid, hidden_norm, ctx_hid);
      for (int li = 0; li < Layers; ++li) {
        auto &l = layers[li];
        t.linear(l.kv_proj, ctx_hid, ctx_kv, take, 0, take <= 16);
        draft_impl::prepare(t.q, start_pos, take, nullptr, ctx_kv, l.keys, l.values, l.q_norm, l.k_norm, inv_freq);
      }
    }
  }

  static void rmsnorm_rows(sycl::queue &q, int rows, int dim, const float *in, const float *w, float *out) {
    q.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> it) {
      int r = it.get_group(0), lane = it.get_local_id(0);
      float ss = 0;
      for (int i = lane; i < dim; i += 256) {
        float v = in[r * dim + i];
        ss = sycl::fma(v, v, ss);
      }
      ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
      float inv = sycl::rsqrt(ss / float(dim) + 1e-5f);
      for (int i = lane; i < dim; i += 256) {
        out[r * dim + i] = in[r * dim + i] * inv * w[i];
      }
    });
  }

  static void half_gemm_rows(sycl::queue &q, int rows, int out_dim, int in_dim,
                             const float *in, const sycl::half *w, float *out) {
    q.parallel_for(sycl::nd_range<1>(rows * out_dim * 64, 64), [=](sycl::nd_item<1> it) {
      int g = it.get_group(0), r = g / out_dim, o = g % out_dim, lane = it.get_local_id(0);
      float sum = 0;
      const float *a = in + r * in_dim;
      const sycl::half *b = w + size_t(o) * in_dim;
      for (int i = lane; i < in_dim; i += 64) sum = sycl::fma(a[i], float(b[i]), sum);
      sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
      if (!lane) out[r * out_dim + o] = sum;
    });
  }

  template<class Target>
  std::vector<int32_t> propose(Target &t, int32_t anchor, int pos, int depth) {
    if (!active || depth <= 0) return {};
    int count = std::min(depth, draft_impl::Block - 1);
    int rows = count + 1;
    auto &q = t.q;

    // 1. Embed [anchor, mask, mask, ...]
    std::vector<int32_t> toks(rows, 201818);
    toks[0] = anchor;
    float *xp = x;
    const auto emb = t.embed;
    for (int r = 0; r < rows; ++r) {
      int32_t tok = toks[r];
      const int groups = emb.cols / 256;
      q.parallel_for(sycl::nd_range<1>(groups * 32, 32), [=](sycl::nd_item<1> it) {
        int g = it.get_group(0), lane = it.get_local_id(0);
        size_t gi = size_t(tok) * groups + g;
        float s = float(emb.scale[gi]), o = float(emb.offset[gi]);
        uint32_t u = emb.words[gi * 32 + lane];
        float *dst = xp + r * draft_impl::W + g * 256 + lane * 8;
        for (int j = 0; j < 8; ++j) {
          float v = (float((u >> (4 * j)) & 15) + o) * s;
          uint32_t bits = sycl::bit_cast<uint32_t>(v);
          bits += 0x7fffu + ((bits >> 16) & 1u);
          dst[j] = sycl::bit_cast<float>(bits & 0xffff0000u);
        }
      });
    }

    // 2. Run 5 draft layers with pre-sublayer (side 0) and post-sublayer (side 1) DFlash-2 convolutions
    for (int li = 0; li < Layers; ++li) {
      auto &l = layers[li];
      rmsnorm_rows(q, rows, draft_impl::W, x, l.in_norm, x_norm);
      half_gemm_rows(q, rows, 4 * draft_impl::G, draft_impl::W, x_norm, l.attn_conv_proj, conv_dyn);
      draft_impl::convolution(q, rows, x_norm, l.attn_conv_base, conv_dyn, 0, conv_in);

      t.linear(l.q_proj, conv_in, q_buf, rows, 0, true);
      t.linear(l.kv_proj, conv_in, kv_buf, rows, 0, true);
      draft_impl::prepare(q, pos, rows, q_buf, kv_buf, l.keys, l.values, l.q_norm, l.k_norm, inv_freq);
      draft_impl::attention(q, pos, rows, q_buf, l.keys, l.values, attn_out);
      t.linear(l.o_proj, attn_out, mlp_in, rows, 0, true);
      // side=1 accumulates conv(mlp_in) directly into residual stream x
      draft_impl::convolution(q, rows, mlp_in, l.attn_conv_base, conv_dyn, 1, x);

      rmsnorm_rows(q, rows, draft_impl::W, x, l.post_norm, x_norm);
      half_gemm_rows(q, rows, 4 * draft_impl::G, draft_impl::W, x_norm, l.mlp_conv_proj, conv_dyn);
      draft_impl::convolution(q, rows, x_norm, l.mlp_conv_base, conv_dyn, 0, conv_in);

      t.linear(l.gate_up, conv_in, mlp_mid, rows, 0, true);
      float *mm = mlp_mid, *ma = mlp_act;
      q.parallel_for(sycl::range<1>(rows * draft_impl::N), [=](sycl::id<1> id) {
        int r = id[0] / draft_impl::N, c = id[0] % draft_impl::N;
        float g = mm[r * 2 * draft_impl::N + c];
        float u = mm[r * 2 * draft_impl::N + draft_impl::N + c];
        ma[id[0]] = (g / (1.f + sycl::exp(-g))) * u;
      });
      t.linear(l.down, mlp_act, mlp_in, rows, 0, true);
      draft_impl::convolution(q, rows, mlp_in, l.mlp_conv_base, conv_dyn, 1, x);
    }

    // 3. Final norm + lm_head + selector on rows 1..count
    const float *pred_x = x + draft_impl::W;
    rmsnorm_rows(q, count, draft_impl::W, pred_x, norm, x_norm);
    t.linear(t.head, x_norm, logits, count, 0, true);
    draft_impl::top<false>(q, count, logits, nullptr, top_local);
    draft_impl::top<true>(q, count, logits, top_local, top_ids);
    half_gemm_rows(q, count, draft_impl::R, draft_impl::W, x_norm, gate_proj_w, gate_out);
    draft_impl::select(q, anchor, count, top_ids, logits, gate_out, prev_emb, next_emb, out_tokens);

    std::vector<int32_t> result(count);
    q.memcpy(result.data(), out_tokens, size_t(count) * sizeof(int32_t)).wait_and_throw();
    return result;
  }
};

} // namespace xenithium::arch::muse
