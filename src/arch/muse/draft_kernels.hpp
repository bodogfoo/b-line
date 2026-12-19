#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

namespace xenithium::arch::muse::draft_impl {
constexpr int W=6656, Q=4096, K=1024, N=19968, V=202048, R=256, G=W/16;
constexpr int Block=16, Window=2048, Ring=Window+Block, Features=5*W;

// The two sides of each convolution share the coefficients projected from
// that sublayer's normalized input. A block has zero left padding.
inline void convolution(sycl::queue &q,int rows,const float *x,const float *base,
                        const float *dynamic,int side,float *out) {
  q.parallel_for(sycl::range<1>(rows*W),[=](sycl::id<1> id){
    int i=id[0], t=i/W, c=i%W;
    int u=(t*4+side*2)*G+c/16, v=side*2*W+c;
    float z=x[i]*(base[v]+dynamic[u]);
    if (t) z=sycl::fma(x[i-W],base[v+W]+dynamic[u+G],z);
    if (side) out[i]+=z;
    else out[i]=z;
  });
}

// Q and K use half-split RoPE. K/V of a diffusion pass temporarily occupy
// the tail of the ring. Committed target features overwrite them on injection.
inline void prepare(sycl::queue &q,int start,int rows,float *query,const float *kv,
                    float *keys,float *values,const float *qn,const float *kn,const float *freq) {
  const int count=query ? 40 : 8;
  q.parallel_for(sycl::nd_range<1>(rows*count*64,64),[=](sycl::nd_item<1> it) {
    int h=it.get_group(0)%count, t=it.get_group(0)/count, i=it.get_local_id(0);
    bool is_k=h<8;
    int pos=start+t, off=(pos%Ring)*K+h*128+i;
    const float *src=is_k ? kv+t*2*K+h*128 : query+t*Q+(h-8)*128;
    float *dst=is_k ? keys+off : query+t*Q+(h-8)*128+i;
    const float *norm=is_k ? kn : qn;
    float a=src[i], b=src[i+64];
    float sum=sycl::reduce_over_group(it.get_group(),a*a+b*b,sycl::plus<float>());
    float inv=sycl::rsqrt(sum*(1.f/128)+1e-5f);
    a*=inv*norm[i];
    b*=inv*norm[i+64];
    float co,si=sycl::sincos(float(pos)*freq[i],sycl::private_ptr<float>(&co));
    dst[0]=a*co-b*si;
    dst[64]=a*si+b*co;
    if (is_k) {
      values[off]=src[i+K];
      values[off+64]=src[i+K+64];
    }
  });
}

// One group per query head. Context keys obey the sliding window. All block
// keys are visible, including those to the right of this query.
inline void attention(sycl::queue &q,int pos,int rows,const float *query,
                      const float *keys,const float *values,float *attn) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float,1> score(Ring,cgh);
    sycl::local_accessor<float,1> vec(128,cgh);
    cgh.parallel_for(sycl::nd_range<1>(rows*32*128,128),[=](sycl::nd_item<1> it) {
      const int r=it.get_group(0), t=r/32, h=(r%32)/4, lane=it.get_local_id(0);
      const int begin=sycl::max(0,pos+t+1-Window), end=pos+rows;
      vec[lane]=query[r*128+lane];
      sycl::group_barrier(it.get_group());
      float mx=-INFINITY;
      for (int j=begin+lane;j<end;j+=128) {
        const float *k=keys+(j%Ring)*K+h*128;
        float dot=0;
        for (int i=0;i<128;i++) dot=sycl::fma(vec[i],k[i],dot);
        score[j-begin]=dot;
        mx=sycl::fmax(mx,dot);
      }
      mx=sycl::reduce_over_group(it.get_group(),mx,sycl::maximum<float>());
      float sum=0;
      for (int j=lane;j<end-begin;j+=128) {
        float p=sycl::exp((score[j]-mx)*0.08838834764831845f);
        score[j]=p;
        sum+=p;
      }
      sum=sycl::reduce_over_group(it.get_group(),sum,sycl::plus<float>());
      sycl::group_barrier(it.get_group());
      float result=0;
      for (int j=begin;j<end;j++)
        result=sycl::fma(score[j-begin],values[(j%Ring)*K+h*128+lane],result);
      attn[r*128+lane]=result/sum;
    });
  });
}

// Two-stage exact top-16. Each lane scans a short subset, refreshing only
// the winning lane after each reduction. Tie-break by lowest token id.
constexpr int Chunks=64, Top=16;
template<bool Merge>
inline void top(sycl::queue &q,int rows,const float *logits,const int32_t *local,int32_t *out) {
  constexpr int parts=Merge ? 1 : Chunks, width=Merge ? Chunks*Top : V;
  constexpr int stride=256*parts;
  q.parallel_for(sycl::nd_range<1>(rows*stride,256),[=](sycl::nd_item<1> it){
    int group=it.get_group(0),row=group/parts,lane=it.get_local_id(0);
    auto read_id=[&](int i) { return Merge ? local[row*width+i] : i; };
    int skip=0, winner=-1, best=-1, sel=0;
    float value=-INFINITY;
    for (int round=0;round<Top;round++) {
      if (best==winner) {
        value=-INFINITY;
        best=V;
        int bit=1;
        for (int j=(group%parts)*256+lane;j<width;j+=stride,bit<<=1) {
          if (skip&bit) continue;
          int idx=read_id(j);
          float x=logits[row*V+idx];
          if (x>value || (x==value && idx<best)) {
            best=idx; value=x; sel=bit;
          }
        }
      }
      float mx=sycl::reduce_over_group(it.get_group(),value,sycl::maximum<float>());
      winner=sycl::reduce_over_group(it.get_group(),value==mx ? best : V,sycl::minimum<int>());
      if (winner==best) skip|=sel;
      if (!lane) out[group*Top+round]=sycl::min(winner,V-1);
    }
  });
}

inline void select(sycl::queue &q,int anchor,int count,const int32_t *ids,const float *logits,
                   const float *gate,const sycl::half *prev,const sycl::half *next,int32_t *tokens) {
  // All 16 successors share the same predecessor, chosen at the preceding row.
  q.parallel_for(sycl::nd_range<1>(256,256),[=](sycl::nd_item<1> it) {
    int i=it.get_local_id(0),pred=anchor;
    for (int t=0;t<count;t++) {
      float p=gate[t*R+i]*float(prev[pred*R+i]),mx=-INFINITY;
      int choice=ids[t*Top];
      for (int k=0;k<Top;k++) {
        int id=ids[t*Top+k];
        float dot=sycl::reduce_over_group(it.get_group(),p*float(next[id*R+i]),sycl::plus<float>());
        float value=logits[t*V+id]+dot;
        if (value>mx) { mx=value; choice=id; }
      }
      pred=choice;
      if (!i) tokens[t]=pred;
    }
  });
}
}
