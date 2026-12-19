// Muse-Glimmer fractional_q4 single-stream SYCL inference. Activations and KV are FP32.
// No host synchronizations between layers. A single in-order queue owns the sequence.
#include "sycl_model.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <cstdlib>
#include "sycl_prefill.hpp"
#if __has_include("draft.hpp")
#include "draft.hpp"
#define MUSE_DRAFT_AVAILABLE
#endif
#if __has_include("adapter.hpp")
#include "adapter.hpp"
#define MUSE_ADAPTER_AVAILABLE
#endif

namespace xenithium::arch::muse {
namespace {
struct Matrix {
  int rows, cols;
  uint32_t *words;
  sycl::half *scale, *offset;
};
struct Layer {
  Matrix qkvg, out, gate_up, down;
  float *pre_a, *post_a, *pre_f, *post_f;
  sycl::half *k, *v;
  int window, capacity;
};

struct Device final : SyclModel {
  sycl::queue q{sycl::gpu_selector_v, [](sycl::exception_list errors) {
    for (auto &e : errors) std::rethrow_exception(e);
  }, sycl::property::queue::in_order{}};
  std::vector<void *> buffers;
  size_t bytes = 0;
  Config c;
  std::unique_ptr<Prefill> pf;
#ifdef MUSE_ADAPTER_AVAILABLE
  Adapter adapter;
#endif
#ifdef MUSE_DRAFT_AVAILABLE
  Draft<Matrix> draft;
  bool draft_enabled() const override { return draft.enabled(); }
  void reset() override { draft.reset(); }
  std::vector<int32_t> propose(int32_t anchor, int pos, int depth) override {
    return draft.propose(*this,anchor,pos,depth);
  }
#else
  bool draft_enabled() const override { return false; }
  void reset() override {}
  std::vector<int32_t> propose(int32_t, int, int) override {
    throw std::runtime_error("No drafter in this build");
  }
#endif
  int prefill_size() const override { return pf ? pf->batch : 1; }
  std::vector<Layer> layers;
  Matrix embed, head;
  float *final_gain, *h, *x, *proj, *attn, *tmp, *ff, *output, *partials, *inv_freq;

  ~Device() override {
    q.wait();
    for (auto ptr : buffers) sycl::free(ptr, q);
  }

  template<class T = float>
  T *alloc(size_t count) {
    T *p = sycl::malloc_device<T>(count, q);
    if (!p) throw std::runtime_error("Muse GPU allocation failed at " + std::to_string(bytes) + " bytes");
    buffers.push_back(p);
    bytes += count * sizeof(T);
    return p;
  }

  float *upload(const std::vector<float> &src) {
    auto p = alloc(src.size());
    q.memcpy(p, src.data(), src.size() * sizeof(float));
    return p;
  }

  // Group projections that consume the same input into one dispatch, without requantization.
  Matrix pack(std::initializer_list<const Dense *> list) {
    Matrix m{};
    m.cols = (*list.begin())->cols;
    for (auto d : list) {
      if (d->kind != Dense::Kind::int4 || d->cols != m.cols || d->cols % 256)
        throw std::runtime_error("Muse SYCL requires aligned fractional_q4 matrices");
      m.rows += d->rows;
    }
    const size_t groups = size_t(m.rows) * (m.cols / 256);
    m.words = alloc<uint32_t>(groups * 32);
    m.scale = alloc<sycl::half>(groups);
    m.offset = alloc<sycl::half>(groups);
    size_t g = 0;
    for (auto d : list) {
      q.memcpy(m.words + g * 32, d->packed.data(), d->packed.size());
      q.memcpy(m.scale + g, d->scale.data(), 2 * d->scale.size());
      q.memcpy(m.offset + g, d->offset.data(), 2 * d->offset.size());
      g += d->scale.size();
    }
    return m;
  }

  void load(const Config &cfg, const Weights &w, int cap, int64_t &kv_bytes) {
    c = cfg;
    const int d = c.head_dim, H = c.heads, K = c.kv_heads;
    if (w.format != "int4" || (d != 128 && d != 32) || H % K || cap > 1048576)
      throw std::runtime_error("Muse SYCL requires INT4, D=128 or 32, GQA and context <= 1048576");
    const auto dev = q.get_device();
    if (!dev.has(sycl::aspect::fp16) || !dev.has(sycl::aspect::usm_device_allocations))
      throw std::runtime_error("Muse SYCL needs fp16 and device USM");
    std::fprintf(stderr, "Muse SYCL GPU: %s\n", dev.get_info<sycl::info::device::name>().c_str());
    const char *option=std::getenv("XEN_MUSE_PREFILL");
    const int batch=option ? std::stoi(option) : 1;
    if (batch<1 || batch>1024) throw std::runtime_error("XEN_MUSE_PREFILL outside 1..1024");
    if (batch>1) {
      pf=std::make_unique<Prefill>(q,batch,cap,c,
          [this](size_t n){return alloc<sycl::half>(n);},[this](size_t n){return alloc(n);});
      pf->ids=alloc<int32_t>(batch);
      std::fprintf(stderr,"Muse oneDNN FP16 prefill: %d rows per block\n",batch);
    }
#ifdef MUSE_ADAPTER_AVAILABLE
    adapter.load(q,c.layers,H*d,c.intermediate,c.hidden,[this](size_t n){return alloc(n);});
#endif
    embed = pack({&w.embed});
    head = pack({&w.head});
    final_gain = upload(w.final_norm);
    for (int i=0; i<c.layers; ++i) {
      const auto &a = w.layers[i];
      const int window = c.local[i] ? std::min(c.sliding_window,cap) : 0;
      // Retain each query's whole window while K,V for the entire block are appended.
      const int capacity=window ? std::min(cap,window+batch-1) : cap;
      const size_t n = size_t(capacity) * K * d;
      kv_bytes += 2 * n * sizeof(sycl::half);
      layers.push_back({pack({&a.q,&a.k,&a.v,&a.gate}), pack({&a.o}),
                        pack({&a.mlp_gate,&a.mlp_up}), pack({&a.mlp_down}),
                        upload(a.input_norm),upload(a.post_attn_norm),upload(a.pre_ffn_norm),
                        upload(a.post_ffn_norm),alloc<sycl::half>(n),alloc<sycl::half>(n),window,capacity});
      q.wait_and_throw();
    }
    h = alloc(batch*c.hidden);
    x = alloc(batch*c.hidden);
    proj = alloc(batch*2*(H+K)*d);
    attn = alloc(batch*H*d);
    tmp = alloc(batch*c.hidden);
    ff = alloc(batch*2*c.intermediate);
    output = alloc(size_t(std::min(batch,16))*c.vocab);
    partials = alloc(size_t((cap+127)/128)*H*(d+2));
    std::vector<float> inv(d/2);
    for (int j=0; j<d/2; ++j) inv[j] = 1.f/std::pow(c.rope_theta,float(2*j)/float(d));
    inv_freq = upload(inv);
    q.wait_and_throw();
    const char *path=std::getenv("XEN_MUSE_DRAFT");
    if (path && *path && batch<16) throw std::runtime_error("DFlash-2 needs XEN_MUSE_PREFILL >= 16");
#ifdef MUSE_DRAFT_AVAILABLE
    draft.load(*this);
#else
    if (path && *path) throw std::runtime_error("Rebuild with draft.hpp for DFlash-2");
#endif
    std::fprintf(stderr, "Muse SYCL device allocations: %zu bytes, including %lld KV bytes\n", bytes, (long long)kv_bytes);
  }

  // Verification reuses each dequantized word across several queries.
  // Pre-cast input rows to FP16 in pf->a and run pure SIMD16 half2 FMA
  // with 32 threads/row (2 subgroups) and half4 vectorized loads.
  template<int Tile>
  void fused(Matrix m, const float *input, float *out, int rows, int stride) {
    const int k = m.cols;
    sycl::half *ah = pf->a;
    q.parallel_for(sycl::range<1>(size_t(rows) * k), [=](sycl::id<1> id) {
      size_t i = id[0];
      ah[i] = sycl::half(input[(i / k) * stride + (i % k)]);
    });
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<float, 1> smem(2 * Tile, cgh);
      cgh.parallel_for(sycl::nd_range<1>(size_t(m.rows) * 32, 32),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int row = it.get_group(0), lane = it.get_local_id(0);
        const int groups = k / 256;
        auto sg = it.get_sub_group();
        const int sg_id = sg.get_group_linear_id();
        const int sg_lane = sg.get_local_linear_id();
        sycl::half2 hacc[Tile];
#pragma unroll
        for (int r = 0; r < Tile; ++r) hacc[r] = sycl::half2(sycl::half(0.f));
        for (int g = 0; g < groups; ++g) {
          const size_t gi = size_t(row) * groups + g;
          const sycl::half2 s2(m.scale[gi]), os2(m.offset[gi] * m.scale[gi]);
          const uint32_t u = m.words[gi * 32 + lane];
          const int col_off = g * 256 + lane * 8;
          const sycl::half2 w01 = sycl::fma(sycl::half2(sycl::half((u) & 15), sycl::half((u >> 4) & 15)), s2, os2);
          const sycl::half2 w23 = sycl::fma(sycl::half2(sycl::half((u >> 8) & 15), sycl::half((u >> 12) & 15)), s2, os2);
          const sycl::half2 w45 = sycl::fma(sycl::half2(sycl::half((u >> 16) & 15), sycl::half((u >> 20) & 15)), s2, os2);
          const sycl::half2 w67 = sycl::fma(sycl::half2(sycl::half((u >> 24) & 15), sycl::half((u >> 28) & 15)), s2, os2);
#pragma unroll
          for (int r = 0; r < Tile; ++r) if (r < rows) {
            const sycl::half4 *a4 = reinterpret_cast<const sycl::half4 *>(ah + size_t(r) * k + col_off);
            const sycl::half4 v0 = a4[0], v1 = a4[1];
            sycl::half2 p = sycl::fma(w01, v0.lo(), hacc[r]);
            p = sycl::fma(w23, v0.hi(), p);
            p = sycl::fma(w45, v1.lo(), p);
            hacc[r] = sycl::fma(w67, v1.hi(), p);
          }
        }
#pragma unroll
        for (int r = 0; r < Tile; ++r) if (r < rows) {
          float v = float(hacc[r].x()) + float(hacc[r].y());
          float s = sycl::reduce_over_group(sg, v, sycl::plus<float>());
          if (!sg_lane) smem[r * 2 + sg_id] = s;
        }
        sycl::group_barrier(it.get_group());
        if (lane < rows) {
          out[lane * m.rows + row] = smem[lane * 2 + 0] + smem[lane * 2 + 1];
        }
      });
    });
  }

  // Each work-group owns an output row. 32 lanes read a contiguous 256-column group.
  // Nibble unpacking, fractional offset, scale, BF16 RNE, and FP32 FMA are fused.
  void linear(Matrix m, const float *input, float *out, int rows=1, int stride=0, bool exact=true) {
    if (rows>1 && rows<=16 && exact) {
      const int ld=stride ? stride : m.cols;
      if (rows<=4) return fused<4>(m,input,out,rows,ld);
      if (rows<=8) return fused<8>(m,input,out,rows,ld);
      return fused<16>(m,input,out,rows,ld);
    }
    if (rows>1) {
      auto a=pf->a, b=pf->b;
      const int k=m.cols;
      if (!stride) stride=k;
      q.parallel_for(sycl::range<1>(size_t(rows)*k),[=](sycl::id<1> id) {
        size_t i=id[0];
        a[i]=sycl::half(input[(i/k)*stride+i%k]);
      });
      // Expand once per block into a bounded scratch matrix for the XMX matmul.
      q.parallel_for(sycl::range<1>(size_t(m.rows)*k/8),[=](sycl::id<1> id) {
        size_t i=id[0];
        const uint32_t u=m.words[i];
        const float s=float(m.scale[i/32]),o=float(m.offset[i/32]);
#pragma unroll
        for(int j=0;j<8;j++)
          b[8*i+j]=sycl::half(bf16_round_fast((float((u>>(j*4))&15)+o)*s));
      });
      pf->mm(1,rows,m.rows,k,true,a,b,out);
      return;
    }
    q.parallel_for(sycl::nd_range<1>(size_t(m.rows)*128,128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int row = it.get_group(0), lane = it.get_local_id(0);
      const int groups = m.cols/256;
      float acc = 0;
      for (int g=lane>>5; g<groups; g+=4) {
        const size_t gi = size_t(row)*groups+g;
        const float s = float(m.scale[gi]), o = float(m.offset[gi]);
        const uint32_t u = m.words[gi*32+(lane&31)];
        const sycl::float4 *a4 = reinterpret_cast<const sycl::float4 *>(input + g*256 + (lane&31)*8);
        const sycl::float4 v0 = a4[0], v1 = a4[1];
        acc = sycl::fma(bf16_round_fast((float((u) & 15) + o) * s), v0.x(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 4) & 15) + o) * s), v0.y(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 8) & 15) + o) * s), v0.z(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 12) & 15) + o) * s), v0.w(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 16) & 15) + o) * s), v1.x(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 20) & 15) + o) * s), v1.y(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 24) & 15) + o) * s), v1.z(), acc);
        acc = sycl::fma(bf16_round_fast((float((u >> 28) & 15) + o) * s), v1.w(), acc);
      }
      float sum = sycl::reduce_over_group(it.get_group(),acc,sycl::plus<float>());
      if (!lane) out[row] = sum;
    });
  }

  // RMS normalization, optional centered gain and residual add.
  void norm(const float *in, const float *gain, float *out, float eps, bool residual=false, int rows=1) {
    const int n=c.hidden;
    q.parallel_for(sycl::nd_range<1>(256*rows,256), [=](sycl::nd_item<1> it) {
      int t=it.get_local_id(0), base=it.get_group(0)*n;
      float a=0;
      for (int i=t; i<n; i+=256) a+=in[base+i]*in[base+i];
      float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>())/n+eps);
      for (int i=t; i<n; i+=256)
        out[base+i]=(residual ? out[base+i] : 0.f)+(in[base+i]*inv)*(gain ? gain[i] : 1.f);
    });
  }

  // Q/K normalization, half-split local RoPE and ring/global FP16 KV append.
  void prepare(const Layer &l, int start, int rows=1) {
    int d=c.head_dim, H=c.heads, K=c.kv_heads, capacity=l.capacity;
    float *base=proj, *freq=inv_freq;
    sycl::half *kbuf=l.k, *vbuf=l.v;
    float eps=c.rms_eps, qs=c.qk_scale;
    bool local=l.window!=0;
    q.parallel_for(sycl::nd_range<1>(rows*(H+K)*(d/2),d/2), [=](sycl::nd_item<1> it) {
      int t=it.get_local_id(0), row=it.get_group(0)/(H+K), b=it.get_group(0)%(H+K);
      int pos=start+row, slot=local ? pos%capacity : pos;
      float *z=base+row*2*(H+K)*d;
      sycl::half *keys=kbuf+size_t(slot)*K*d,*vals=vbuf+size_t(slot)*K*d;
      float *p=z+b*d;
      float a=p[t], f=p[t+d/2];
      float sum=sycl::reduce_over_group(it.get_group(),a*a+f*f,sycl::plus<float>());
      float inv=sycl::rsqrt(sum/d+eps);
      a*=inv; f*=inv;
      float angle=local ? pos*freq[t] : 0.f;
      float co=local ? sycl::cos(angle) : 1.f, si=local ? sycl::sin(angle) : 0.f;
      if (b<H) {
        a*=qs; f*=qs;
        p[t]=a*co-f*si;
        p[t+d/2]=f*co+a*si;
      } else {
        int k=(b-H)*d+t;
        vals[k]=sycl::half(z[(H+K)*d+k]);
        vals[k+d/2]=sycl::half(z[(H+K)*d+k+d/2]);
        keys[k]=sycl::half(a*co-f*si);
        keys[k+d/2]=sycl::half(f*co+a*si);
      }
    });
  }

  // Per-128-token online softmax partials. A subgroup scores one key at a time.
  // Merge with a second stable reduction and apply the learned gate.
  void attention(const Layer &l, int pos, int row=0) {
    const int d=c.head_dim,H=c.heads,K=c.kv_heads,window=l.window, capacity=l.capacity;
    const int n=window ? std::min(window,pos+1) : pos+1, chunks=(n+127)/128;
    const sycl::half *keys=l.k,*vals=l.v;
    const float *query=proj+row*2*(H+K)*d,*gate=query+(H+2*K)*d;
    float *buf=partials,*out=attn+row*H*d;
    const float scale=1.f/std::sqrt(float(d));
    q.submit([&](sycl::handler &handler) {
      sycl::local_accessor<float,1> scores(128,handler);
      handler.parallel_for(sycl::nd_range<1>(size_t(H)*chunks*128,128),
          [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int b=it.get_group(0), h=b/chunks,t=it.get_local_id(0);
        const int start=(b%chunks)*128, count=sycl::min(128,n-start), kvh=h/(H/K);
        auto sg=it.get_sub_group();
        int lane=sg.get_local_linear_id();
        float *part=buf+size_t(b)*(d+2);
        for(int j=sg.get_group_linear_id(); j<count; j+=8) {
          const int p=pos+1-n+start+j;
          const size_t k=(size_t(window ? p%capacity : p)*K+kvh)*d;
          float dot=0;
          for(int i=lane; i<d; i+=16) dot+=query[h*d+i]*float(keys[k+i]);
          dot=sycl::reduce_over_group(sg,dot,sycl::plus<float>());
          if (!lane) scores[j]=dot*scale;
        }
        sycl::group_barrier(it.get_group());
        float s=t<count ? scores[t] : -__builtin_inff();
        float mx=sycl::reduce_over_group(it.get_group(),s,sycl::maximum<float>());
        float a=sycl::exp(s-mx);
        scores[t]=a;
        float denom=sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>());
        sycl::group_barrier(it.get_group());
        if (t<d) {
          float acc=0;
          for(int j=0; j<count; ++j) {
            const int p=pos+1-n+start+j;
            const size_t k=(size_t(window ? p%capacity : p)*K+kvh)*d;
            acc+=scores[j]*float(vals[k+t]);
          }
          part[t]=acc;
        }
        if (!t) { part[d]=mx; part[d+1]=denom; }
      });
    });
    q.parallel_for(sycl::range<1>(H*d), [=](sycl::id<1> id) {
      int i=id[0],t=i%d;
      const float *ptr=buf+size_t(i/d)*chunks*(d+2);
      float mx=ptr[d],den=0,val=0;
      for(int j=1;j<chunks;++j) mx=sycl::fmax(mx,ptr[j*(d+2)+d]);
      for(int j=0;j<chunks;++j) {
        const float *p=ptr+j*(d+2);
        float r=sycl::exp(p[d]-mx);
        den+=p[d+1]*r; val+=p[t]*r;
      }
      out[i]=(val/den)/(1.f+sycl::exp(-gate[i]));
    });
  }

  // Group query heads by their KV head. Materialize a bounded stripe of logits
  // and reuse each packed K and V panel across all rows of the current block.
  void batch_attention(const Layer &l, int pos, int rows) {
    const int d=c.head_dim,H=c.heads,K=c.kv_heads,R=H/K,win=l.window,cap=l.capacity;
    const int first=win ? std::max(0,pos+1-win) : 0;
    const int len=pos+rows-first, stride=((len+2047)/2048)*2048;
    const int stripe=std::max(1,pf->max_scores/(stride*H));
    const sycl::half *keys=l.k,*vals=l.v;
    const float *z=proj;
    auto kb=pf->keys,vb=pf->values,qa=pf->a,pb=pf->probs;
    float *scores=pf->scores,*heads=pf->heads,*out=attn;
    const float scale=1.f/std::sqrt(float(d));
    q.parallel_for(sycl::range<1>(size_t(K)*stride*d),[=](sycl::id<1> id) {
      int i=id[0], t=i%d, h=i/(stride*d), j=(i/d)%stride;
      int p=first+j;
      size_t ix=(size_t(win ? p%cap : p)*K+h)*d+t;
      kb[i]=j<len ? sycl::half(keys[ix]) : sycl::half(0.f);
      vb[i]=j<len ? sycl::half(vals[ix]) : sycl::half(0.f);
    });
    for (int base=0;base<rows;base+=stripe) {
      const int count=std::min(stripe,rows-base);
      const int M=count*R, step=2*(H+K)*d;
      q.parallel_for(sycl::range<1>(count*H*d),[=](sycl::id<1> id) {
        int i=id[0], row=base+(i/(R*d))%count, h=i/(M*d);
        qa[i]=sycl::half(z[row*step+h*R*d+i%(R*d)]);
      });
      pf->mm(K,M,stride,d,true,qa,kb,scores);
      q.parallel_for(sycl::nd_range<1>(count*H*256,256), [=](sycl::nd_item<1> it) {
        const int b=it.get_group(0), t=it.get_local_id(0);
        const int end=pos+base+(b%M)/R-first+1, start=win ? sycl::max(0,end-win) : 0;
        float *s=scores+b*stride;
        float mx=-__builtin_inff();
        for (int j=start+t;j<end;j+=256) mx=sycl::fmax(mx,s[j]);
        mx=sycl::reduce_over_group(it.get_group(),mx,sycl::maximum<float>());
        float sum=0;
        for (int j=start+t;j<end;j+=256) {
          float v=sycl::exp((s[j]-mx)*scale);
          s[j]=v;
          sum+=v;
        }
        float den=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
        sycl::group_barrier(it.get_group());
        for (int j=t;j<stride;j+=256)
          pb[b*stride+j]=sycl::half(j>=start && j<end ? s[j]/den : 0.f);
      });
      pf->mm(K,M,d,stride,false,pb,vb,heads);
      q.parallel_for(sycl::range<1>(count*H*d),[=](sycl::id<1> id) {
        int i=id[0],row=base+(i/(R*d))%count,h=i/(M*d),j=h*R*d+i%(R*d);
        out[row*H*d+j]=heads[i]/(1.f+sycl::exp(-z[row*step+(H+2*K)*d+j]));
      });
    }
  }

  std::vector<float> step(int32_t token,int pos,bool logits) override {
    return prefill(&token,1,pos,logits);
  }

  std::vector<float> prefill(const int32_t *ids,int rows,int pos,bool logits) override {
    return run(ids,rows,pos,logits,false);
  }

  std::vector<float> verify(const int32_t *ids,int rows,int pos) override {
    return run(ids,rows,pos,true,true);
  }

  std::vector<float> run(const int32_t *ids,int rows,int pos,bool logits,bool verify_all) {
    int32_t token=ids[0];
    int32_t *device_ids=pf ? pf->ids : nullptr;
    if (rows>1) q.memcpy(device_ids,ids,rows*sizeof(int32_t));
    Matrix e=embed;
    float *row=tmp,*act=ff;
    q.parallel_for(sycl::range<1>(rows*c.hidden),[=](sycl::id<1> id) {
      size_t k=size_t(rows==1 ? token : device_ids[id[0]/e.cols])*e.cols+id[0]%e.cols;
      uint32_t u=(e.words[k/8]>>(4*(k%8)))&15;
      row[id]=bf16_round_fast((float(u)+float(e.offset[k/256]))*float(e.scale[k/256]));
    });
    norm(tmp,nullptr,h,c.rms_eps,false,rows);
    const int m=c.intermediate;
    for (auto &l: layers) {
      norm(h,l.pre_a,x,c.rms_eps,false,rows);
      linear(l.qkvg,x,proj,rows,0,verify_all);
      prepare(l,pos,rows);
      if (rows>1 && !verify_all) batch_attention(l,pos,rows);
      else for (int r=0; r<rows; ++r) attention(l,pos+r,r);
      linear(l.out,attn,tmp,rows,0,verify_all);
#ifdef MUSE_ADAPTER_AVAILABLE
      adapter.apply(q,int(&l-layers.data()),false,attn,tmp,rows);
#endif
      norm(tmp,l.post_a,h,c.post_norm_eps,true,rows);
      norm(h,l.pre_f,x,c.rms_eps,false,rows);
      linear(l.gate_up,x,ff,rows,0,verify_all);
      q.parallel_for(sycl::range<1>(m*rows), [=](sycl::id<1> id) {
        int i=(id[0]/m)*2*m+id[0]%m;
        act[i]=(act[i]/(1.f+sycl::exp(-act[i])))*act[i+m];
      });
      linear(l.down,ff,tmp,rows,2*m,verify_all);
#ifdef MUSE_ADAPTER_AVAILABLE
      adapter.apply(q,int(&l-layers.data()),true,ff,tmp,rows,2*m);
#endif
      norm(tmp,l.post_f,h,c.post_norm_eps,true,rows);
#ifdef MUSE_DRAFT_AVAILABLE
      if (draft.enabled()) draft.capture(*this,int(&l-layers.data()),h,pos,rows);
#endif
    }
    if (!logits) {
      // Bound outstanding command lists during long prefills.
      if (rows>1 || pos%8==7) q.wait_and_throw();
      return {};
    }
    const int nout=verify_all ? rows : 1;
    norm(h+(rows-nout)*c.hidden,final_gain,x,c.rms_eps,false,nout);
    linear(head,x,output,nout);
    float mult=c.output_multiplier,cap=c.logit_softcap,*p=output;
    q.parallel_for(sycl::range<1>(nout*c.vocab),[=](sycl::id<1> i) { p[i]=cap*sycl::tanh(p[i]*mult/cap); });
    std::vector<float> host(nout*c.vocab);
    q.memcpy(host.data(),output,host.size()*sizeof(float)).wait_and_throw();
    return host;
  }
};
}
std::unique_ptr<SyclModel> SyclModel::open(const Config &c,const Weights &w,int cap,int64_t &kv) {
  auto d=std::make_unique<Device>();
  d->load(c,w,cap,kv);
  return d;
}
} // namespace xenithium::arch::muse
