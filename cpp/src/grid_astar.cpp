#include "aeronav/grid_astar.hpp"

#include <algorithm>
#include <limits>

namespace aeronav {

namespace {

struct NodeGreater {
  // std::push_heap/pop_heap build a max-heap on the comparator, so "greater" yields the
  // smallest (f, g, idx) at the front - the same ordering as Python's heapq tuples.
  bool operator()(const AStarWorkspace::Node& a, const AStarWorkspace::Node& b) const noexcept {
    if (a.f != b.f) return a.f > b.f;
    if (a.g != b.g) return a.g > b.g;
    return a.idx > b.idx;
  }
};

inline double heuristic_value(Heuristic h, int adx, int ady) noexcept {
  if (h == Heuristic::Octile) {
    const int lo = adx < ady ? adx : ady;
    return static_cast<double>(adx + ady) + kOctileDiagDelta * static_cast<double>(lo);
  }
  return std::hypot(static_cast<double>(adx), static_cast<double>(ady));
}

inline int abs_diff(int a, int b) noexcept { return a >= b ? a - b : b - a; }

struct Step {
  int dx;
  int dy;
};

// Same neighbour order as planner.py NEIGHBORS_8; step cost is 1 for axis moves and
// sqrt(2) for diagonals.
constexpr Step kSteps[8] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

}  // namespace

void AStarWorkspace::reset(std::size_t cells) {
  g_score.assign(cells, std::numeric_limits<double>::infinity());
  came_from.assign(cells, -1);
  closed.assign(cells, 0);
  heap.clear();
}

AStarResult astar(const GridView& grid, Cell start, Cell goal, Heuristic heuristic,
                  AStarWorkspace& ws) {
  AStarResult result;
  if (!grid.in_bounds(start.x, start.y) || !grid.in_bounds(goal.x, goal.y)) return result;
  if (grid.blocked(start.x, start.y) || grid.blocked(goal.x, goal.y)) return result;
  if (start == goal) {
    result.found = true;
    result.path.push_back(start);
    result.nodes_expanded = 1;
    return result;
  }

  const int w = grid.width;
  const int h = grid.height;
  const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  ws.reset(total);

  const std::int32_t start_idx = static_cast<std::int32_t>(start.y * w + start.x);
  const std::int32_t goal_idx = static_cast<std::int32_t>(goal.y * w + goal.x);
  const std::uint8_t* const blocked = grid.data;

  ws.g_score[static_cast<std::size_t>(start_idx)] = 0.0;
  ws.heap.push_back({heuristic_value(heuristic, abs_diff(goal.x, start.x),
                                     abs_diff(goal.y, start.y)),
                     0.0, start_idx});

  const NodeGreater cmp;
  std::int64_t nodes_expanded = 0;
  bool found = false;
  double goal_cost = 0.0;

  while (!ws.heap.empty()) {
    std::pop_heap(ws.heap.begin(), ws.heap.end(), cmp);
    const AStarWorkspace::Node cur = ws.heap.back();
    ws.heap.pop_back();

    const std::size_t cur_u = static_cast<std::size_t>(cur.idx);
    if (ws.closed[cur_u]) continue;
    ws.closed[cur_u] = 1;
    ++nodes_expanded;

    if (cur.idx == goal_idx) {
      found = true;
      goal_cost = cur.g;
      break;
    }

    const int cx = cur.idx % w;
    const int cy = cur.idx / w;

    for (const Step& s : kSteps) {
      const int nx = cx + s.dx;
      const int ny = cy + s.dy;
      if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
      const std::size_t n_idx = static_cast<std::size_t>(ny * w + nx);
      if (ws.closed[n_idx] || blocked[n_idx]) continue;
      const bool diagonal = s.dx != 0 && s.dy != 0;
      // Prevent diagonal moves from cutting across obstacle corners.
      if (diagonal && (blocked[static_cast<std::size_t>(cy * w + nx)] ||
                       blocked[static_cast<std::size_t>(ny * w + cx)])) {
        continue;
      }

      const double tentative_g = cur.g + (diagonal ? kSqrt2 : 1.0);
      if (tentative_g < ws.g_score[n_idx]) {
        ws.g_score[n_idx] = tentative_g;
        ws.came_from[n_idx] = cur.idx;
        const double h_val =
            heuristic_value(heuristic, abs_diff(goal.x, nx), abs_diff(goal.y, ny));
        ws.heap.push_back({tentative_g + h_val, tentative_g, static_cast<std::int32_t>(n_idx)});
        std::push_heap(ws.heap.begin(), ws.heap.end(), cmp);
      }
    }
  }

  result.nodes_expanded = nodes_expanded;
  if (!found) return result;

  result.found = true;
  result.cost = goal_cost;
  for (std::int32_t trace = goal_idx; trace != -1;
       trace = ws.came_from[static_cast<std::size_t>(trace)]) {
    result.path.push_back({trace % w, trace / w});
  }
  std::reverse(result.path.begin(), result.path.end());
  return result;
}

std::vector<Cell> supercover_line(Cell start, Cell end) {
  std::vector<Cell> cells;
  visit_supercover(start, end, [&cells](int x, int y) {
    cells.push_back({x, y});
    return true;
  });
  return cells;
}

bool has_line_of_sight(const GridView& grid, Cell start, Cell end) noexcept {
  return visit_supercover(start, end, [&grid](int x, int y) noexcept {
    return grid.in_bounds(x, y) && !grid.blocked(x, y);
  });
}

std::vector<Cell> smooth_path(const GridView& grid, const std::vector<Cell>& raw_path) {
  if (raw_path.size() <= 2) return raw_path;

  std::vector<Cell> smoothed;
  smoothed.reserve(raw_path.size());
  smoothed.push_back(raw_path.front());
  std::size_t anchor = 0;
  const std::size_t last = raw_path.size() - 1;

  while (anchor < last) {
    // Scan backward from the goal so greedy string-pulling finds the farthest visible node.
    std::size_t next = anchor + 1;
    for (std::size_t probe = last; probe > anchor + 1; --probe) {
      if (has_line_of_sight(grid, raw_path[anchor], raw_path[probe])) {
        next = probe;
        break;
      }
    }
    smoothed.push_back(raw_path[next]);
    anchor = next;
  }
  return smoothed;
}

}  // namespace aeronav
