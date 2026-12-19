// Target-only DFlash-2 verification. No draft weights required.
#include "xenithium/arch/muse/model.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

using xenithium::arch::muse::Model;

int main(int argc, char **argv) {
  setenv("XEN_MUSE_SYCL","1",1);
  setenv("XEN_MUSE_PREFILL","16",1);
  unsetenv("XEN_MUSE_DRAFT");
  const bool tiny = argc==1;
  auto model=Model::open(tiny ? "tests/data/muse/tiny-int4" : argv[1], {.max_context=64});
  std::vector<int32_t> ids;
  for (int i=0; i<40; ++i) ids.push_back((i*47+11)%320);
  auto expected=model.forward_all(ids);
  double mx=0;
  int checks=0;
  auto check=[&](const std::vector<float>& row,int index) {
    const auto &ref=expected.at(index);
    if (row.size()!=ref.size() || Model::argmax(row)!=Model::argmax(ref)) throw std::runtime_error("argmax mismatch");
    for (size_t i=0;i<row.size();++i) {
      double delta=std::abs(double(row[i])-ref[i]);
      if (!std::isfinite(delta)) throw std::runtime_error("non-finite verification");
      mx=std::max(mx,delta);
    }
    ++checks;
  };
  for (int count : {2,4,7,8,11,16}) {
    model.reset();
    model.forward_all({ids.begin(),ids.begin()+21});
    auto rows=model.verify({ids.begin()+21,ids.begin()+21+count});
    for (int i=0; i<count; ++i) check(rows.at(i),21+i);
    bool invalid=false;
    try { model.rollback(count); } catch (const std::exception &) { invalid=true; }
    if (!invalid) throw std::runtime_error("dropped anchor");
    model.rollback(count-1);
    if (model.position()!=22) throw std::runtime_error("rollback missed anchor");
    invalid=false;
    try { model.rollback(0); } catch (const std::exception &) { invalid=true; }
    if (!invalid) throw std::runtime_error("double rollback");
    // Overwrite the rejected suffix. Compare with a sequence without the rejected branch.
    auto got=model.forward({ids.at(39)});
    model.reset();
    model.forward_all({ids.begin(),ids.begin()+22});
    if (got!=model.forward({ids.at(39)})) throw std::runtime_error("stale KV after rollback");
  }
  std::printf("Verification rows %d, max absolute logit delta %.9g; rollback and branch replay passed\n",checks,mx);
  return mx <= (tiny ? 2e-5 : 1e-2) ? 0 : 1;
}
