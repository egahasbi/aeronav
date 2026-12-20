// Native-only micro-benchmark of the C++ A* core (no Python in the loop).
// Uses the same two staggered-wall layouts and radius-1 inflation as scripts/benchmark.py.
// The Python-vs-C++ comparison table comes from scripts/benchmark.py, not from this binary.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "aeronav/grid_astar.hpp"

namespace {

std::vector<std::uint8_t> make_grid(int n) {
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0);
  auto set = [&](int x, int y) {
    raw[static_cast<std::size_t>(y) * static_cast<std::size_t>(n) + static_cast<std::size_t>(x)] = 1;
  };
  const int wall1 = static_cast<int>(n * 0.35);
  const int wall2 = static_cast<int>(n * 0.68);
  for (int y = static_cast<int>(n * 0.12); y < static_cast<int>(n * 0.72); ++y) set(wall1, y);
  for (int y = static_cast<int>(n * 0.28); y < static_cast<int>(n * 0.88); ++y) set(wall2, y);

  // Radius-1 Euclidean disk inflation == plus-shaped 4-neighbourhood.
  std::vector<std::uint8_t> inflated = raw;
  for (int y = 0; y < n; ++y) {
    for (int x = 0; x < n; ++x) {
      if (!raw[static_cast<std::size_t>(y) * static_cast<std::size_t>(n) + static_cast<std::size_t>(x)]) continue;
      const int dxs[5] = {0, 1, -1, 0, 0};
      const int dys[5] = {0, 0, 0, 1, -1};
      for (int k = 0; k < 5; ++k) {
        const int nx = x + dxs[k];
        const int ny = y + dys[k];
        if (nx >= 0 && nx < n && ny >= 0 && ny < n) {
          inflated[static_cast<std::size_t>(ny) * static_cast<std::size_t>(n) + static_cast<std::size_t>(nx)] = 1;
        }
      }
    }
  }
  return inflated;
}

double percentile(std::vector<double> v, double pct) {
  std::sort(v.begin(), v.end());
  const double idx = static_cast<double>(v.size() - 1) * (pct / 100.0);
  const std::size_t lo = static_cast<std::size_t>(idx);
  const std::size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (idx - static_cast<double>(lo));
}

}  // namespace

int main() {
  for (const int n : {50, 100}) {
    const std::vector<std::uint8_t> grid = make_grid(n);
    const aeronav::GridView view{grid.data(), n, n};
    aeronav::AStarWorkspace ws;
    std::vector<double> plan_ms;
    std::int64_t nodes = 0;
    for (int i = 0; i < 500; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      const auto res = aeronav::astar(view, {2, 2}, {n - 3, n - 3}, aeronav::Heuristic::Octile, ws);
      const auto smoothed = aeronav::smooth_path(view, res.path);
      const auto t1 = std::chrono::steady_clock::now();
      if (!res.found || smoothed.empty()) {
        std::fprintf(stderr, "benchmark grid %dx%d unreachable\n", n, n);
        return 1;
      }
      nodes = res.nodes_expanded;
      plan_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::printf("%3dx%-3d  plan+smooth p50 %.4f ms  p95 %.4f ms  (nodes expanded %lld, 500 runs)\n",
                n, n, percentile(plan_ms, 50), percentile(plan_ms, 95),
                static_cast<long long>(nodes));
  }
  return 0;
}
