// A bounded per-device cache of oneDNN matmul descriptors for multi-token prefill.
// Reuse the in-order Level Zero queue, with no host copies between projections.
#pragma once
#include <dnnl.hpp>
#include <dnnl_sycl.hpp>
#include <array>
#include <map>

namespace xenithium::arch::muse {
struct Prefill {
  using half = sycl::half;
  dnnl::engine engine;
  dnnl::stream stream;
  std::map<std::array<int,6>, dnnl::matmul> ops;
  half *a, *b, *keys, *values, *probs;
  float *scores, *heads;
  int32_t *ids;
  int batch, max_scores;
  Prefill(sycl::queue &q, int batch, int cap, const Config &c, auto alloc_half, auto alloc_float)
      : engine(dnnl::sycl_interop::make_engine(q.get_device(),q.get_context())),
        stream(dnnl::sycl_interop::make_stream(engine,q)), batch(batch) {
    const int hd = c.head_dim, h = c.heads, k = c.kv_heads;
    const int stride = ((cap+2047)/2048)*2048;
    max_scores = static_cast<int>(std::min<size_t>(size_t(h)*batch*stride, 32u<<20));
    a = alloc_half(size_t(batch)*std::max({h*hd,c.hidden,c.intermediate}));
    b = alloc_half(size_t(c.hidden)*std::max({2*(h+k)*hd,2*c.intermediate,h*hd}));
    keys = alloc_half(size_t(stride)*k*hd);
    values = alloc_half(size_t(stride)*k*hd);
    probs = alloc_half(max_scores);
    scores = alloc_float(max_scores);
    heads = alloc_float(size_t(batch)*h*hd);
  }

  // A [groups,m,k], B [groups,n,k] when transposed or [groups,k,n], C [groups,m,n].
  void mm(int groups, int m, int n, int k, bool transpose, half *aa, half *bb, float *cc) {
    using namespace dnnl;
    using dt = memory::data_type;
    using tag = memory::format_tag;
    memory::desc x({groups,m,k},dt::f16,tag::abc);
    memory::desc y({groups,k,n},dt::f16,transpose ? tag::acb : tag::abc);
    memory::desc z({groups,m,n},dt::f32,tag::abc);
    std::array<int,6> key{groups,m,n,k,int(transpose),0};
    auto &op = ops[key];
    if (!op) op=matmul(matmul::primitive_desc(engine,x,y,z));
    auto mem = [&](memory::desc &desc, void *p) {
      return sycl_interop::make_memory(desc,engine,sycl_interop::memory_kind::usm,p);
    };
    sycl_interop::execute(op,stream,{{DNNL_ARG_SRC,mem(x,aa)},
                                     {DNNL_ARG_WEIGHTS,mem(y,bb)},
                                     {DNNL_ARG_DST,mem(z,cc)}});
  }
};
}
