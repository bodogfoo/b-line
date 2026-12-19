#pragma once
#include <sycl/sycl.hpp>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::muse {

// Single optional Muse 1.5 LoRA, kept separate from the quantized base.
// The caller owns device memory and submits all operations to its in-order queue.
struct Adapter {
  static constexpr int attn = 4096, ff = 19968, hidden = 6656;
  static constexpr int first = 2*(attn+hidden), stride = first + 2*(ff+hidden);
  const float *data = nullptr;

  template<class Alloc>
  void load(sycl::queue &q, int layers, int heads_width, int intermediate, int width, Alloc allocate) {
    const char *path = std::getenv("MUSE_ADAPTER");
    if (!path || !*path) return;
    if (layers != 52 || heads_width != attn || intermediate != ff || width != hidden)
      throw std::runtime_error("MUSE_ADAPTER needs Muse Glimmer 1.5 30B dimensions");
    std::ifstream file(path, std::ios::binary);
    char header[8];
    std::vector<float> values(52*stride);
    if (!file.read(header, 8) || std::string(header,8) != "MUSE15R2" ||
        !file.read(reinterpret_cast<char *>(values.data()), values.size()*sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("Invalid MUSE_ADAPTER file. Run b70/export_adapter.py");
    float *p = allocate(values.size());
    q.memcpy(p, values.data(), values.size()*sizeof(float)).wait_and_throw();
    data = p;
  }

  // Add B(Ax) before the corresponding post-norm. One group per token
  // keeps both rank reductions on chip, including single-token decode.
  void apply(sycl::queue &q, int layer, bool down, const float *x, float *out,
             int batch = 1, int input_stride = 0) const {
    if (!data) return;
    const int n = down ? ff : attn;
    const int pitch = input_stride ? input_stride : n;
    const float *a = data + layer*stride + (down ? first : 0);
    const float *b = a + 2*n;
    constexpr int lanes = 512;
    q.parallel_for(sycl::nd_range<1>(size_t(batch)*lanes, lanes), [=](sycl::nd_item<1> it) {
      const int row = it.get_group(0), lane = it.get_local_id(0);
      const float *in = x + size_t(row)*pitch;
      float *y = out + size_t(row)*hidden;
      float u = 0, v = 0;
      for (int j=lane; j<n; j+=lanes) {
        u = sycl::fma(a[j], in[j], u);
        v = sycl::fma(a[n+j], in[j], v);
      }
      u = sycl::reduce_over_group(it.get_group(), u, sycl::plus<float>());
      v = sycl::reduce_over_group(it.get_group(), v, sycl::plus<float>());
      for (int j=lane; j<hidden; j+=lanes)
        y[j] += sycl::fma(b[2*j], u, b[2*j+1]*v);
    });
  }
};
} // namespace xenithium::arch::muse
