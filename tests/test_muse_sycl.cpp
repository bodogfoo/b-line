// Run the same real B-Line graph on CPU and Intel GPU with teacher-forced tokens.
// Optional checkpoint argument uses the large model and a short fixed prompt.
#include "xenithium/arch/muse/model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>

namespace muse = xenithium::arch::muse;
int main(int argc, char **argv) {
  const bool tiny = argc == 1;
  const std::string path = tiny ? "tests/data/muse/tiny-int4" : argv[1];
  muse::ModelOptions opts;
  opts.threads = 4;
  opts.max_context = tiny ? 260 : 64;
  std::vector<int32_t> ids;
  if (tiny) {
    for (int i = 0; i < 259; ++i) ids.push_back((i * 71 + 29) % 320);
  } else {
    ids = {200000, 976, 313, 22};
  }
  auto run = [&](bool gpu) {
    setenv("XEN_MUSE_SYCL", gpu ? "1" : "0", 1);
    auto m = muse::Model::open(path, opts);
    auto rows = m.forward_all(ids);
    m.reset();
    auto last = m.forward(ids);
    const char *batch = std::getenv("XEN_MUSE_PREFILL");
    if (gpu && batch && std::atoi(batch)>1) {
      double mean=0, mx=0;
      for (size_t i=0;i<last.size();++i) {
        double d=std::abs(double(last[i])-rows.back().at(i));
        if (!std::isfinite(d)) throw std::runtime_error("nonfinite grouped logit");
        mean+=d;
        mx=std::max(mx,d);
      }
      std::printf("grouped vs incremental: mean abs %.9g, max abs %.9g, argmax %d / %d\n",
                  mean/last.size(),mx,muse::Model::argmax(last),muse::Model::argmax(rows.back()));
      if (mx > (tiny ? 0.01 : 0.25) || muse::Model::argmax(last)!=muse::Model::argmax(rows.back()))
        throw std::runtime_error("grouped prefill outside tolerance");
    } else if (last != rows.back()) throw std::runtime_error("reset/prefill differs from incremental decode");
    if (m.position() != int64_t(ids.size())) throw std::runtime_error("bad position");
    return rows;
  };
  auto cpu = run(false);
  auto gpu = run(true);
  size_t same = 0, n = 0;
  double sum = 0, worst = 0;
  for (size_t r = 0; r < ids.size(); ++r) {
    if (cpu.at(r).empty() || cpu.at(r).size() != gpu.at(r).size()) return 1;
    same += muse::Model::argmax(cpu[r]) == muse::Model::argmax(gpu[r]);
    for (size_t i = 0; i < cpu[r].size(); ++i) {
      double diff = std::abs(double(cpu[r][i]) - gpu[r][i]);
      if (!std::isfinite(diff)) throw std::runtime_error("nonfinite logit");
      sum += diff;
      worst = std::max(diff, worst);
      ++n;
    }
  }
  std::printf("CPU / SYCL: %zu logits, mean abs %.9g, max abs %.9g, argmax %zu/%zu\n",
              n, sum/n, worst, same, ids.size());
  return same == ids.size() && worst <= (tiny ? 2e-5 : 1e-2) ? 0 : 1;
}
