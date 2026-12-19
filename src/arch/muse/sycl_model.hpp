// Optional, single-device Muse backend. Keep SYCL headers out of the host translation units.
#pragma once
#include "xenithium/arch/muse/weights.hpp"
#include <memory>

namespace xenithium::arch::muse {
struct SyclModel {
  virtual ~SyclModel() = default;
  virtual std::vector<float> step(int32_t token, int pos, bool logits) = 0;
  virtual bool draft_enabled() const = 0;
  virtual void reset() = 0;
  virtual std::vector<int32_t> propose(int32_t anchor, int pos, int depth) = 0;
  virtual std::vector<float> verify(const int32_t *ids, int count, int start) = 0;
  virtual int prefill_size() const = 0;
  virtual std::vector<float> prefill(const int32_t *ids, int count, int start, bool logits) = 0;
  static std::unique_ptr<SyclModel> open(const Config &, const Weights &, int max_ctx, int64_t &kv_bytes);
};
}
