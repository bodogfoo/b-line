#pragma once
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/arch/muse/weights.hpp"
#include <fstream>
#include <sycl/sycl.hpp>

namespace xenithium::arch::muse {

// The official assistant is a single safetensors shard. Checkpoint checks all
// offsets, payload lengths and the index. Verify semantic shapes before upload.
struct DraftReader {
  model::Checkpoint catalog;
  std::ifstream input;
  explicit DraftReader(const std::string &dir): catalog(model::Checkpoint::open(dir)),
      input(catalog.shards().at(0).path, std::ios::binary) {
    if (!input || catalog.shards().size()!=1 || catalog.size()!=153)
      throw std::runtime_error("Expected Muse 1.5 INT4 assistant safetensors");
  }

  template<class T>
  std::vector<T> read(const std::string &key, const char *type, std::vector<int64_t> shape) {
    const auto &t=catalog.at(key);
    if (t.dtype_str != type || t.shape != shape || t.bytes!=t.numel()*sizeof(T))
      throw std::runtime_error("Invalid Muse drafter tensor: "+key);
    std::vector<T> values(t.numel());
    input.seekg(t.offset);
    if (!input.read(reinterpret_cast<char *>(values.data()), t.bytes))
      throw std::runtime_error("Short read: "+key);
    return values;
  }

  Dense matrix(const std::string &name,int out,int in) {
    Dense w;
    w.rows=out;
    w.cols=in;
    w.kind=Dense::Kind::int4;
    w.packed=read<uint8_t>(name+".weight_packed","U8",{out,in/2});
    w.scale=read<uint16_t>(name+".weight_scale","F16",{out,in/256});
    w.offset=read<uint16_t>(name+".weight_offset","F16",{out,in/256});
    return w;
  }

  auto pack(auto &d,const std::string &name,int out,int in,const std::string &other="") {
    auto a=matrix(name,out,in);
    Dense b;
    if (!other.empty()) b=matrix(other,out,in);
    auto m=other.empty() ? d.pack({&a}) : d.pack({&a,&b});
    d.q.wait_and_throw(); // keep host vectors alive through asynchronous copies
    return m;
  }

  float *gain(auto &d,const std::string &name,int n,bool conv=false) {
    auto dims=conv ? std::vector<int64_t>{2,2,n} : std::vector<int64_t>{n};
    auto bits=read<uint16_t>(name,"BF16",dims);
    std::vector<float> host(bits.size());
    for (size_t i=0;i<bits.size();i++) host[i]=bf16_to_f32(bits[i]);
    auto p=d.upload(host);
    d.q.wait_and_throw();
    return p;
  }

  sycl::half *half_matrix(auto &d,const std::string &name,int out,int in) {
    auto bits=read<uint16_t>(name,"BF16",{out,in});
    auto p=d.template alloc<sycl::half>(bits.size());
    d.q.memcpy(p,bits.data(),bits.size()*2).wait_and_throw();
    d.q.parallel_for(sycl::range<1>(bits.size()),[=](sycl::id<1> j) {
      p[j]=sycl::half(bf16_to_f32(sycl::bit_cast<uint16_t>(p[j])));
    });
    return p;
  }
};
}
