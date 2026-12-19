// Muse-Glimmer fractional_q4 single-stream SYCL inference. Activations and KV are FP32.
// No host synchronizations between layers. A single in-order queue owns the sequence.
#include "sycl_model.hpp"
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace xenithium::arch::muse {
namespace {
struct Matrix {
  int rows, cols;
  uint32_t *words;
  sycl::half *scale, *offset;
};
struct Layer {
  Matrix qkvg, out, gate_up, down;
  float *pre_a, *post_a, *pre_f, *post_f, *k, *v;
  int window;
};

struct Device final : SyclModel {
  sycl::queue q{sycl::gpu_selector_v, [](sycl::exception_list errors) {
    for (auto &e : errors) std::rethrow_exception(e);
  }, sycl::property::queue::in_order{}};
  std::vector<void *> buffers;
  size_t bytes = 0;
  Config c;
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
    embed = pack({&w.embed});
    head = pack({&w.head});
    final_gain = upload(w.final_norm);
    for (int i=0; i<c.layers; ++i) {
      const auto &a = w.layers[i];
      const int window = c.local[i] ? std::min(c.sliding_window,cap) : 0;
      const size_t n = size_t(window ? window : cap) * K * d;
      kv_bytes += 2 * n * sizeof(float);
      layers.push_back({pack({&a.q,&a.k,&a.v,&a.gate}), pack({&a.o}),
                        pack({&a.mlp_gate,&a.mlp_up}), pack({&a.mlp_down}),
                        upload(a.input_norm),upload(a.post_attn_norm),upload(a.pre_ffn_norm),
                        upload(a.post_ffn_norm),alloc(n),alloc(n),window});
      q.wait_and_throw();
    }
    h = alloc(c.hidden);
    x = alloc(c.hidden);
    proj = alloc(2*(H+K)*d);
    attn = alloc(H*d);
    tmp = alloc(c.hidden);
    ff = alloc(2*c.intermediate);
    output = alloc(c.vocab);
    partials = alloc(size_t((cap+127)/128)*H*(d+2));
    std::vector<float> inv(d/2);
    for (int j=0; j<d/2; ++j) inv[j] = 1.f/std::pow(c.rope_theta,float(2*j)/float(d));
    inv_freq = upload(inv);
    q.wait_and_throw();
    std::fprintf(stderr, "Muse SYCL device allocations: %zu bytes, including %lld KV bytes\n", bytes, (long long)kv_bytes);
  }

  // Each work-group owns an output row. 32 lanes read a contiguous 256-column group.
  // Nibble unpacking, fractional offset, scale, BF16 RNE, and FP32 FMA are fused.
  void linear(Matrix m, const float *input, float *out) {
    q.parallel_for(sycl::nd_range<1>(size_t(m.rows)*128,128), [=](sycl::nd_item<1> it) {
      const int row = it.get_group(0), lane = it.get_local_id(0);
      const int groups = m.cols/256;
      float acc = 0;
      for (int g=lane/32; g<groups; g+=4) {
        const size_t gi = size_t(row)*groups+g;
        const float s = float(m.scale[gi]), o = float(m.offset[gi]);
        const uint32_t u = m.words[gi*32+lane%32];
        const float *a = input + g*256+(lane%32)*8;
#pragma unroll
        for (int j=0; j<8; ++j) {
          float w = bf16_round_fast((float((u>>(4*j))&15)+o)*s);
          acc = sycl::fma(w,a[j],acc);
        }
      }
      float sum = sycl::reduce_over_group(it.get_group(),acc,sycl::plus<float>());
      if (!lane) out[row] = sum;
    });
  }

  // RMS normalization, optional centered gain and residual add.
  void norm(const float *in, const float *gain, float *out, float eps, bool residual=false) {
    const int n=c.hidden;
    q.parallel_for(sycl::nd_range<1>(256,256), [=](sycl::nd_item<1> it) {
      int t=it.get_local_id(0);
      float a=0;
      for (int i=t; i<n; i+=256) a+=in[i]*in[i];
      float inv=sycl::rsqrt(sycl::reduce_over_group(it.get_group(),a,sycl::plus<float>())/n+eps);
      for (int i=t; i<n; i+=256)
        out[i]=(residual ? out[i] : 0.f)+(in[i]*inv)*(gain ? gain[i] : 1.f);
    });
  }

  // Q/K normalization, half-split local RoPE and ring/global KV append.
  void prepare(const Layer &l, int pos) {
    int d=c.head_dim, H=c.heads, K=c.kv_heads, slot=l.window ? pos%l.window : pos;
    float *z=proj, *keys=l.k+size_t(slot)*K*d, *vals=l.v+size_t(slot)*K*d, *freq=inv_freq;
    float eps=c.rms_eps, qs=c.qk_scale;
    bool local=l.window!=0;
    q.parallel_for(sycl::nd_range<1>((H+K)*(d/2),d/2), [=](sycl::nd_item<1> it) {
      int t=it.get_local_id(0), b=it.get_group(0);
      float *p=z+b*d;
      float a=p[t], f=p[t+d/2];
      float sum=sycl::reduce_over_group(it.get_group(),a*a+f*f,sycl::plus<float>());
      float inv=sycl::rsqrt(sum/d+eps);
      a*=inv; f*=inv;
      if (b<H) { a*=qs; f*=qs; }
      else {
        int k=(b-H)*d+t;
        vals[k]=z[(H+K)*d+k];
        vals[k+d/2]=z[(H+K)*d+k+d/2];
        p=keys+(b-H)*d;
      }
      float angle=local ? pos*freq[t] : 0.f;
      float co=local ? sycl::cos(angle) : 1.f, si=local ? sycl::sin(angle) : 0.f;
      p[t]=a*co-f*si;
      p[t+d/2]=f*co+a*si;
    });
  }

  // Per-128-token online softmax partials. A subgroup scores one key at a time.
  // Merge with a second stable reduction and apply the learned gate.
  void attention(const Layer &l, int pos) {
    const int d=c.head_dim,H=c.heads,K=c.kv_heads,window=l.window;
    const int n=window ? std::min(window,pos+1) : pos+1, chunks=(n+127)/128;
    const float *keys=l.k,*vals=l.v,*query=proj,*gate=proj+(H+2*K)*d;
    float *buf=partials,*out=attn;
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
          const size_t k=(size_t(window ? p%window : p)*K+kvh)*d;
          float dot=0;
          for(int i=lane; i<d; i+=16) dot+=query[h*d+i]*keys[k+i];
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
            const size_t k=(size_t(window ? p%window : p)*K+kvh)*d;
            acc+=scores[j]*vals[k+t];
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

  std::vector<float> step(int32_t token,int pos,bool logits) override {
    Matrix e=embed;
    float *row=tmp,*act=ff;
    q.parallel_for(sycl::range<1>(c.hidden),[=](sycl::id<1> id) {
      size_t k=size_t(token)*e.cols+id[0];
      uint32_t u=(e.words[k/8]>>(4*(k%8)))&15;
      row[id]=bf16_round_fast((float(u)+float(e.offset[k/256]))*float(e.scale[k/256]));
    });
    norm(tmp,nullptr,h,c.rms_eps);
    const int m=c.intermediate;
    for (auto &l: layers) {
      norm(h,l.pre_a,x,c.rms_eps);
      linear(l.qkvg,x,proj);
      prepare(l,pos);
      attention(l,pos);
      linear(l.out,attn,tmp);
      norm(tmp,l.post_a,h,c.post_norm_eps,true);
      norm(h,l.pre_f,x,c.rms_eps);
      linear(l.gate_up,x,ff);
      q.parallel_for(sycl::range<1>(m), [=](sycl::id<1> id) {
        int i=id[0];
        act[i]=(act[i]/(1.f+sycl::exp(-act[i])))*act[i+m];
      });
      linear(l.down,ff,tmp);
      norm(tmp,l.post_f,h,c.post_norm_eps,true);
    }
    if (!logits) {
      // Bound outstanding command lists during long prefills.
      if (pos%8==7) q.wait_and_throw();
      return {};
    }
    norm(h,final_gain,x,c.rms_eps);
    linear(head,x,output);
    float mult=c.output_multiplier,cap=c.logit_softcap,*p=output;
    q.parallel_for(sycl::range<1>(c.vocab),[=](sycl::id<1> i) { p[i]=cap*sycl::tanh(p[i]*mult/cap); });
    std::vector<float> host(c.vocab);
    q.memcpy(host.data(),output,c.vocab*sizeof(float)).wait_and_throw();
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
