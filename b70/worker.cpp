// Persistent, single-sequence B-Line Muse worker. JSON lines in, token bytes in
// hex out.
#include "xenithium/arch/muse/model.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
using namespace xenithium;
namespace muse = arch::muse;
int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  muse::ModelOptions opts;
  opts.max_context = std::stoll(argv[2]);
  text::Tokenizer tok;
  std::string err, line;
  if (!tok.load(argv[1], err))
    throw std::runtime_error(err);
  auto model = muse::Model::open(argv[1], opts);
  const int depth =
      std::getenv("XEN_MUSE_DRAFT")
          ? std::stoi(std::getenv("DEPTH") ? std::getenv("DEPTH") : "7")
          : 0;
  if (depth < 0 || depth > 15)
    throw std::runtime_error("DEPTH outside 0..15");
  std::vector<int32_t> cached;
  auto emit = [&](int next) {
    std::string piece;
    tok.decode_piece(next, piece, false);
    std::cout << "T ";
    for (unsigned char c : piece)
      std::cout << "0123456789abcdef"[c >> 4] << "0123456789abcdef"[c & 15];
    std::cout << std::endl;
  };
  auto eos = [](int n) { return n == 200001 || n == 200008; };
  std::cout << "READY" << std::endl;
  while (std::getline(std::cin, line)) {
    json::Value req;
    if (!json::parse(line, req) || !req.get_string("prompt") ||
        !req.get("limit") || !req.get("temp"))
      return 2;
    auto ids = tok.encode(*req.get_string("prompt"));
    const int limit = int(req.get("limit")->num);
    const float temp = req.get("temp")->num;
    if (limit == 0) {
      std::cout << "COUNT " << ids.size() << std::endl;
      continue;
    }
    if (ids.empty() || ids.size() + limit > size_t(opts.max_context)) {
      std::cout << "OVERFLOW " << ids.size() << std::endl;
      continue;
    }
    if (cached.size() >= ids.size() ||
        !std::equal(cached.begin(), cached.end(), ids.begin())) {
      cached.clear();
      model.reset();
    }
    std::cout << "BEGIN " << ids.size() << " " << cached.size() << std::endl;
    auto logits = model.forward(
        std::vector<int32_t>(ids.begin() + cached.size(), ids.end()));
    cached = std::move(ids);
    std::mt19937 rng(req.get("seed") ? uint32_t(req.get("seed")->num) : 42);
    int proposed = 0, accepted = 0;
    double draft_ms = 0, verify_ms = 0;
    const auto now = std::chrono::steady_clock::now;
    auto finish = [&](const char *reason) {
      if (proposed)
        std::cout << "SPEC " << proposed << " " << accepted << " " << draft_ms
                  << " " << verify_ms << "\n";
      std::cout << reason << std::endl;
    };
    for (int i = 0; i < limit; ++i) {
      int next =
          std::max_element(logits.begin(), logits.end()) - logits.begin();
      if (!std::isfinite(logits[next]))
        throw std::runtime_error("nonfinite logits");
      if (temp > 0) {
        std::vector<int> order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        auto k = std::min<size_t>(64, order.size());
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        std::vector<double> weights;
        double total = 0;
        for (size_t j = 0; j < k; ++j) {
          weights.push_back(std::exp((logits[order[j]] - logits[next]) / temp));
          total += weights.back();
        }
        double sum = 0;
        for (size_t j = 0; j < k; ++j)
          if ((sum += weights[j]) >= 0.95 * total) {
            weights.resize(j + 1);
            break;
          }
        next = order[std::discrete_distribution<int>(weights.begin(),
                                                     weights.end())(rng)];
      }
      if (eos(next)) {
        finish("STOP");
        break;
      }
      emit(next);
      if (i + 1 == limit) {
        finish("LENGTH");
        break;
      }
      // Only greedy decoding can use exact top-1 verification. Never expose
      // rejected IDs.
      if (depth && temp == 0) {
        auto start = now();
        auto draft = model.draft(next, std::min(depth, limit - i - 1));
        if (draft.size() > size_t(std::min(depth, limit - i - 1)))
          throw std::runtime_error("draft overflow");
        proposed += draft.size();
        auto mid = now();
        std::vector<int32_t> block{next};
        block.insert(block.end(), draft.begin(), draft.end());
        auto rows = model.verify(block);
        if (rows.size() != block.size())
          throw std::runtime_error("missing verification rows");
        size_t k = 0;
        for (; k < draft.size(); ++k) {
          auto best = muse::Model::argmax(rows[k]);
          if (!std::isfinite(rows[k].at(best)))
            throw std::runtime_error("nonfinite verification");
          if (best != draft[k] || eos(best))
            break;
        }
        if (k < draft.size())
          model.rollback(draft.size() - k);
        cached.insert(cached.end(), block.begin(), block.begin() + k + 1);
        if (model.position() != int64_t(cached.size()))
          throw std::runtime_error("KV alignment");
        draft_ms +=
            std::chrono::duration<double, std::milli>(mid - start).count();
        verify_ms +=
            std::chrono::duration<double, std::milli>(now() - mid).count();
        accepted += k;
        for (size_t j = 0; j < k; ++j)
          emit(draft[j]);
        i += k;
        if (i + 1 == limit) {
          finish("LENGTH");
          break;
        }
        logits = std::move(rows[k]);
      } else {
        logits = model.forward({next});
        cached.push_back(next);
      }
    }
  }
}
