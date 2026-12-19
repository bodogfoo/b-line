// Optional, single-device Muse backend. Keep SYCL headers out of the host translation units.
#pragma once
#include "xenithium/arch/muse/weights.hpp"
#include <memory>

namespace xenithium::arch::muse {
struct SyclModel {
  virtual ~SyclModel() = default;
  virtual std::vector<float> step(int32_t token, int pos, bool logits) = 0;
  static std::unique_ptr<SyclModel> open(const Config &, const Weights &, int max_ctx, int64_t &kv_bytes);
};
}
