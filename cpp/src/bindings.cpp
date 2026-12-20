// pybind11 bindings: `import aeronav_core`.
//
// Grids are passed as C-contiguous uint8 NumPy arrays of shape (height, width) and are
// read in place (zero copy) while the GIL is released.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "aeronav/grid_astar.hpp"

namespace py = pybind11;
using aeronav::Cell;
using aeronav::GridView;

namespace {

using GridArray = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using CellPair = std::pair<int, int>;

GridView view_of(const GridArray& grid) {
  if (grid.ndim() != 2) throw std::invalid_argument("grid must be a 2-D (height, width) array");
  GridView v;
  v.data = grid.data();
  v.height = static_cast<int>(grid.shape(0));
  v.width = static_cast<int>(grid.shape(1));
  return v;
}

aeronav::Heuristic parse_heuristic(const std::string& name) {
  if (name == "octile") return aeronav::Heuristic::Octile;
  if (name == "euclidean") return aeronav::Heuristic::Euclidean;
  throw std::invalid_argument("heuristic must be 'octile' or 'euclidean'");
}

std::vector<CellPair> to_pairs(const std::vector<Cell>& cells) {
  std::vector<CellPair> out;
  out.reserve(cells.size());
  for (const Cell& c : cells) out.emplace_back(c.x, c.y);
  return out;
}

std::vector<Cell> from_pairs(const std::vector<CellPair>& pairs) {
  std::vector<Cell> out;
  out.reserve(pairs.size());
  for (const CellPair& p : pairs) out.push_back({p.first, p.second});
  return out;
}

// One scratch workspace per thread: the search runs without the GIL.
aeronav::AStarWorkspace& thread_workspace() {
  thread_local aeronav::AStarWorkspace ws;
  return ws;
}

std::tuple<bool, std::vector<CellPair>, double, std::int64_t> py_astar(
    const GridArray& grid, CellPair start, CellPair goal, const std::string& heuristic) {
  const GridView view = view_of(grid);
  const aeronav::Heuristic h = parse_heuristic(heuristic);
  aeronav::AStarResult res;
  {
    py::gil_scoped_release release;
    res = aeronav::astar(view, {start.first, start.second}, {goal.first, goal.second}, h,
                         thread_workspace());
  }
  return {res.found, to_pairs(res.path), res.cost, res.nodes_expanded};
}

std::vector<CellPair> py_smooth_path(const GridArray& grid, const std::vector<CellPair>& path) {
  const GridView view = view_of(grid);
  const std::vector<Cell> raw = from_pairs(path);
  std::vector<Cell> out;
  {
    py::gil_scoped_release release;
    out = aeronav::smooth_path(view, raw);
  }
  return to_pairs(out);
}

bool py_has_line_of_sight(const GridArray& grid, CellPair a, CellPair b) {
  const GridView view = view_of(grid);
  return aeronav::has_line_of_sight(view, {a.first, a.second}, {b.first, b.second});
}

}  // namespace

PYBIND11_MODULE(aeronav_core, m) {
  m.doc() = "AeroNav C++ motion-planning core (grid A*, line of sight, path smoothing).";
  m.attr("__version__") = AERONAV_CORE_VERSION;

  m.def("astar", &py_astar, py::arg("grid"), py::arg("start"), py::arg("goal"),
        py::arg("heuristic") = "octile",
        "8-connected A*. Returns (found, raw_path, cost_in_cells, nodes_expanded).");
  m.def("smooth_path", &py_smooth_path, py::arg("grid"), py::arg("path"),
        "Greedy line-of-sight string pulling over a raw path.");
  m.def("has_line_of_sight", &py_has_line_of_sight, py::arg("grid"), py::arg("start"),
        py::arg("end"), "Supercover line-of-sight test between two cells.");
}
