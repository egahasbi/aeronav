// 8-connected grid A* with octile/euclidean heuristics, supercover line-of-sight
// and greedy string-pulling smoothing.
//
// This is a line-for-line behavioural port of backend/app/planner.py so that the
// C++ and Python backends can be compared one-to-one (same expansion order,
// same tie-breaking, same IEEE-754 double arithmetic).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aeronav {

enum class Heuristic { Octile, Euclidean };

struct Cell {
  int x{0};
  int y{0};
};

constexpr bool operator==(Cell a, Cell b) noexcept { return a.x == b.x && a.y == b.y; }
constexpr bool operator!=(Cell a, Cell b) noexcept { return !(a == b); }

// sqrt(2) and the octile "diagonal saving" constant, identical to planner.py.
inline const double kSqrt2 = std::sqrt(2.0);
inline const double kOctileDiagDelta = std::sqrt(2.0) - 2.0;

// Non-owning, row-major (y * width + x) view of an occupancy grid. Non-zero = blocked.
struct GridView {
  const std::uint8_t* data{nullptr};
  int width{0};
  int height{0};

  bool in_bounds(int x, int y) const noexcept {
    return x >= 0 && x < width && y >= 0 && y < height;
  }
  bool blocked(int x, int y) const noexcept {
    return data[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(x)] != 0;
  }
};

struct AStarResult {
  bool found{false};
  std::vector<Cell> path;  // start .. goal inclusive
  double cost{0.0};        // sum of 8-connected step costs (1 or sqrt(2)), in cells
  std::int64_t nodes_expanded{0};
};

// Reusable scratch memory. Buffers only grow; after the first call on a grid of a
// given size no allocation happens inside the search loop.
class AStarWorkspace {
 public:
  struct Node {
    double f;
    double g;
    std::int32_t idx;
  };

  void reset(std::size_t cells);

  std::vector<double> g_score;
  std::vector<std::int32_t> came_from;
  std::vector<std::uint8_t> closed;
  std::vector<Node> heap;
};

// Optimal 8-connected path with no diagonal corner cutting. Tie-breaking is on
// (f, g, cell index), matching planner.py's heap tuples. Returns found=false (and
// zero nodes) when start/goal are out of bounds or blocked.
AStarResult astar(const GridView& grid, Cell start, Cell goal, Heuristic heuristic,
                  AStarWorkspace& workspace);

// Visits every cell touched by the continuous segment between two cell centres
// (supercover: both neighbours are visited when the ray passes through a corner).
// `visit(x, y)` returns false to abort early; the function then returns false.
template <typename Visitor>
bool visit_supercover(Cell start, Cell end, Visitor&& visit) {
  const int dx = end.x - start.x;
  const int dy = end.y - start.y;
  const int nx = dx < 0 ? -dx : dx;
  const int ny = dy < 0 ? -dy : dy;
  const int sign_x = dx > 0 ? 1 : -1;
  const int sign_y = dy > 0 ? 1 : -1;

  int px = start.x;
  int py = start.y;
  if (!visit(px, py)) return false;
  int ix = 0;
  int iy = 0;
  while (ix < nx || iy < ny) {
    const long long decision = (1LL + 2LL * ix) * ny - (1LL + 2LL * iy) * nx;
    if (decision == 0) {
      // Passes exactly through a grid corner: include both adjacent cells.
      if (!visit(px + sign_x, py)) return false;
      if (!visit(px, py + sign_y)) return false;
      px += sign_x;
      py += sign_y;
      ++ix;
      ++iy;
    } else if (decision < 0) {
      px += sign_x;
      ++ix;
    } else {
      py += sign_y;
      ++iy;
    }
    if (!visit(px, py)) return false;
  }
  return true;
}

std::vector<Cell> supercover_line(Cell start, Cell end);

// True iff every supercover cell between the two cells is in bounds and free.
bool has_line_of_sight(const GridView& grid, Cell start, Cell end) noexcept;

// Greedy string-pulling: keep the farthest waypoint still visible from the anchor.
std::vector<Cell> smooth_path(const GridView& grid, const std::vector<Cell>& raw_path);

}  // namespace aeronav
