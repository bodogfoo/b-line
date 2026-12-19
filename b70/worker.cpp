// Persistent, single-sequence B-Line Muse worker. JSON lines in, token bytes in hex out.
#include "xenithium/arch/muse/model.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"
#include <algorithm>
#include <iostream>
#include <cmath>
#include <random>
#include <numeric>
#include <stdexcept>
using namespace xenithium;
namespace muse = arch::muse;
int main(int argc,char**argv) {
  if(argc!=3) return 2;
  muse::ModelOptions opts;
  opts.max_context=std::stoll(argv[2]);
  text::Tokenizer tok;
  std::string err,line;
  if(!tok.load(argv[1],err)) throw std::runtime_error(err);
  auto model=muse::Model::open(argv[1],opts);
  std::vector<int32_t> cached;
  std::cout<<"READY"<<std::endl;
  while(std::getline(std::cin,line)){
    json::Value req;
    if(!json::parse(line,req)||!req.get_string("prompt")||!req.get("limit")||!req.get("temp")) return 2;
    auto ids=tok.encode(*req.get_string("prompt"));
    const int limit=int(req.get("limit")->num);
    const float temp=req.get("temp")->num;
    if(limit==0){std::cout<<"COUNT "<<ids.size()<<std::endl;continue;}
    if(ids.empty()||ids.size()+limit>size_t(opts.max_context)){
      std::cout<<"OVERFLOW "<<ids.size()<<std::endl;continue;
    }
    if(cached.size()>=ids.size()||!std::equal(cached.begin(),cached.end(),ids.begin())){
      cached.clear();model.reset();
    }
    std::cout<<"BEGIN "<<ids.size()<<" "<<cached.size()<<std::endl;
    auto logits=model.forward(std::vector<int32_t>(ids.begin()+cached.size(),ids.end()));
    cached=std::move(ids);
    std::mt19937 rng(req.get("seed")?uint32_t(req.get("seed")->num):42);
    for(int i=0;i<limit;++i){
      int next=std::max_element(logits.begin(),logits.end())-logits.begin();
      if(!std::isfinite(logits[next])) throw std::runtime_error("nonfinite logits");
      if(temp>0){
        std::vector<int> order(logits.size());
        std::iota(order.begin(),order.end(),0);
        auto k=std::min<size_t>(64,order.size());
        std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b){return logits[a]>logits[b];});
        std::vector<double> weights;
        double total=0;
        for(size_t j=0;j<k;++j){weights.push_back(std::exp((logits[order[j]]-logits[next])/temp));total+=weights.back();}
        double sum=0;
        for(size_t j=0;j<k;++j)if((sum+=weights[j])>=0.95*total){weights.resize(j+1);break;}
        next=order[std::discrete_distribution<int>(weights.begin(),weights.end())(rng)];
      }
      if(next==200001||next==200008){std::cout<<"STOP"<<std::endl;break;}
      std::string piece;
      tok.decode_piece(next,piece,false);
      std::cout<<"T ";
      for(unsigned char c:piece) std::cout<<"0123456789abcdef"[c>>4]<<"0123456789abcdef"[c&15];
      std::cout<<std::endl;
      if(i+1==limit){std::cout<<"LENGTH"<<std::endl;break;}
      logits=model.forward({next});cached.push_back(next);
    }
  }
}
