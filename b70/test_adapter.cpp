// Run with MUSE_ADAPTER set to the exported file on an Intel GPU.
#include "../src/arch/muse/adapter.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

using xenithium::arch::muse::Adapter;

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
  Adapter adapter;
  float *storage = nullptr;
  adapter.load(q, 52, 4096, 19968, 6656, [&](size_t n) {
    storage = sycl::malloc_device<float>(n,q);
    if (!storage) throw std::bad_alloc();
    return storage;
  });
  if (!storage) throw std::runtime_error("Set MUSE_ADAPTER");
  std::vector<float> reference(52*Adapter::stride);
  q.memcpy(reference.data(),storage,reference.size()*sizeof(float)).wait_and_throw();
  constexpr int batch = 3;
  auto x = sycl::malloc_shared<float>(batch*2*Adapter::ff,q);
  auto y = sycl::malloc_shared<float>(batch*Adapter::hidden,q);
  if (!x || !y) throw std::bad_alloc();
  for (int i=0; i<batch*2*Adapter::ff; ++i) x[i] = std::sin(i*0.0183);
  double max_error = 0;
  size_t offset = 0;
  for (int layer=0; layer<52; ++layer) {
    for (bool down: {false,true}) {
      const int n = down ? Adapter::ff : Adapter::attn, pitch = down ? 2*n : n;
      const float *a = reference.data()+offset, *b = a+2*n;
      offset += 2*(n+Adapter::hidden);
      std::fill_n(y,batch*Adapter::hidden,0.375f);
      adapter.apply(q,layer,down,x,y,batch,pitch);
      q.wait_and_throw();
      for (int t=0; t<batch; ++t) {
        double u=0, v=0;
        for (int i=0; i<n; ++i) {
          u += double(a[i])*x[t*pitch+i];
          v += double(a[n+i])*x[t*pitch+i];
        }
        for (int j=0; j<Adapter::hidden; ++j) {
          double e = std::abs(y[t*Adapter::hidden+j]-(0.375+u*b[2*j]+v*b[2*j+1]));
          if (!std::isfinite(e)) return 2;
          max_error = std::max(max_error,e);
        }
      }
    }
  }
  sycl::free(x,q);
  sycl::free(y,q);
  sycl::free(storage,q);
  std::printf("104 projections, three rows, max |GPU - CPU| = %.9g\n",max_error);
  return max_error > 1e-5;
}
