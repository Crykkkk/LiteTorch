#pragma once

#include "runtime.h"

#include <algorithm>
#include <array>
#include <climits>
#include <map>
#include <set>
#include <vector>

namespace at::cuda::gemm_detail {

// Device, dtype, M/N/K, the two pairs of matrix strides and a bias flag.
// Only full, aligned tiles enter this cache, so alignment isn't another key.
using Key = std::array<int, 10>;
struct Plan { int m, n, split = 1; };

struct Tuner {
  struct Sample {
    Key key;
    Event start, stop;
  };
  enum Phase { Idle, Profile, Search } phase = Idle;
  std::map<Key, Plan> cache, pending;
  std::vector<Sample> samples;
  std::set<Key> hot;
  int64_t workspace = 0;

  void rank(int limit, int mib) {
    if (phase != Profile) throw std::logic_error("Expected a GEMM profiling pass");
    std::map<Key, double> totals;
    for (auto& s : samples) totals[s.key] += s.start.elapsed_time(s.stop);
    samples.clear();
    std::vector<std::pair<double, Key>> order;
    for (const auto& [key, ms] : totals) order.emplace_back(ms, key);
    std::sort(order.rbegin(), order.rend());
    for (const auto& entry : order) {
      if (limit-- <= 0) break;
      hot.insert(entry.second);
    }
    workspace = int64_t{mib} << 20;
    phase = Search;
  }

  void finish(bool commit) {
    if (commit) cache.merge(pending);
    pending.clear();
    hot.clear();
    samples.clear();
    phase = Idle;
  }

  template<class Launch>
  void run(const Key& key, Device device, Plan plan, Launch launch) {
    if (auto it = cache.find(key); it != cache.end()) return launch(it->second);
    if (phase == Profile) {
      auto& s = samples.emplace_back(Sample{key, Event(device), Event(device)});
      s.start.record();
      launch(plan);
      s.stop.record();
      return;
    }
    if (phase == Search) {
      if (auto it = pending.find(key); it != pending.end()) return launch(it->second);
      if (hot.erase(key)) {
        // Replay only the contraction into its still-private output.
        Event start(device), stop(device);
        auto median = [&](Plan candidate) {
          launch(candidate);
          float ms[3];
          for (auto& t : ms) {
            start.record();
            launch(candidate);
            stop.record();
            t = start.elapsed_time(stop);
          }
          std::sort(ms, ms + 3);
          return ms[1];
        };
        float best = median(plan);
        const bool fp32 = key[1] == int(DType::Float32);
        const int m = key[2], n = key[3], k = key[4];
        for (auto tile : {Plan{64, 64}, Plan{64, 128}, Plan{128, 64}}) {
          if (m % tile.m || n % tile.n || (!fp32 && tile.m == 128)) continue;
          for (int split : {1, 2, 4, 8}) {
            if (split > 1 && (!fp32 || k < 4096 || k % (16 * split) ||
                int64_t{m} * n * split * 4 > workspace ||
                int64_t{k / split} * std::max(key[6], key[7]) > INT_MAX)) continue;
            if (tile.m == plan.m && tile.n == plan.n && split == plan.split) continue;
            tile.split = split;
            const float ms = median(tile);
            if (ms < best * 0.98f) { best = ms; plan = tile; }
          }
        }
        pending.emplace(key, plan);
      }
    }
    launch(plan);
  }
};

}  // namespace at::cuda::gemm_detail
