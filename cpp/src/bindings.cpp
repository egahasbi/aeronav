// pybind11 bindings: `import aeronav_core`.
//
// Grids are passed as C-contiguous uint8 NumPy arrays of shape (height, width) and are
// read in place (zero copy) while the GIL is released.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "aeronav/arm.hpp"
#include "aeronav/grid_astar.hpp"

namespace py = pybind11;
using aeronav::Cell;
using aeronav::GridView;
using aeronav::JointVec;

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

// ------------------------------------------------------------------------------- planar arm

using Triple = std::array<double, 3>;

JointVec to_joint(const Triple& t) { return JointVec(t[0], t[1], t[2]); }
Triple from_joint(const JointVec& q) { return {q[0], q[1], q[2]}; }

// Immutable arm + obstacle scene; planning and collision queries run without the GIL.
class ArmScene {
 public:
  ArmScene(const Triple& link_lengths, const std::pair<double, double>& base, double link_radius,
           const Triple& joint_min, const Triple& joint_max,
           const std::vector<std::array<double, 3>>& circles,
           const std::vector<std::array<double, 4>>& rects) {
    for (double len : link_lengths) {
      if (!(len > 0.0)) throw std::invalid_argument("link lengths must be positive");
    }
    if (!(link_radius >= 0.0)) throw std::invalid_argument("link_radius must be non-negative");
    model_.link_lengths = link_lengths;
    model_.base = aeronav::Vec2(base.first, base.second);
    model_.link_radius = link_radius;
    model_.joint_min = to_joint(joint_min);
    model_.joint_max = to_joint(joint_max);
    if (!(model_.joint_min.array() < model_.joint_max.array()).all()) {
      throw std::invalid_argument("joint_min must be below joint_max for every joint");
    }
    for (const auto& c : circles) {
      if (!(c[2] >= 0.0)) throw std::invalid_argument("circle radius must be non-negative");
      ws_.circles.push_back({aeronav::Vec2(c[0], c[1]), c[2]});
    }
    for (const auto& r : rects) {
      if (!(r[0] <= r[2] && r[1] <= r[3])) {
        throw std::invalid_argument("rect must satisfy x_min <= x_max and y_min <= y_max");
      }
      ws_.rects.push_back({aeronav::Vec2(r[0], r[1]), aeronav::Vec2(r[2], r[3])});
    }
  }

  std::vector<std::pair<double, double>> forward_kinematics(const Triple& q) const {
    const aeronav::ArmPoints pts = aeronav::forward_kinematics(model_, to_joint(q));
    std::vector<std::pair<double, double>> out;
    for (const auto& p : pts) out.emplace_back(p.x(), p.y());
    return out;
  }

  bool in_collision(const Triple& q) const {
    return aeronav::in_collision(model_, ws_, to_joint(q));
  }

  bool within_limits(const Triple& q) const { return aeronav::within_limits(model_, to_joint(q)); }

  bool edge_free(const Triple& a, const Triple& b, double resolution) const {
    if (!(resolution > 0.0)) throw std::invalid_argument("resolution must be positive");
    return aeronav::edge_free(model_, ws_, to_joint(a), to_joint(b), resolution);
  }

  std::tuple<std::string, std::vector<Triple>, int, int> plan(const Triple& start,
                                                              const Triple& goal,
                                                              std::uint64_t seed,
                                                              int max_iterations,
                                                              double step_size,
                                                              double edge_resolution,
                                                              int smoothing_iterations) const {
    aeronav::RrtParams params;
    params.seed = seed;
    params.max_iterations = max_iterations;
    params.step_size = step_size;
    params.edge_resolution = edge_resolution;
    params.smoothing_iterations = smoothing_iterations;
    const JointVec qs = to_joint(start);
    const JointVec qg = to_joint(goal);
    aeronav::ArmPlanResult res;
    {
      py::gil_scoped_release release;
      res = aeronav::plan_rrt_connect(model_, ws_, qs, qg, params);
    }
    std::vector<Triple> path;
    path.reserve(res.path.size());
    for (const JointVec& q : res.path) path.push_back(from_joint(q));
    return {aeronav::to_string(res.status), std::move(path), res.iterations, res.tree_nodes};
  }

 private:
  aeronav::ArmModel model_;
  aeronav::Workspace ws_;
};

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

  py::class_<ArmScene>(m, "ArmScene",
                       "Planar 3-link arm (capsule links) in a workspace of circle / rectangle "
                       "obstacles, with RRT-Connect planning in joint space.")
      .def(py::init<const Triple&, const std::pair<double, double>&, double, const Triple&,
                    const Triple&, const std::vector<std::array<double, 3>>&,
                    const std::vector<std::array<double, 4>>&>(),
           py::arg("link_lengths"), py::arg("base"), py::arg("link_radius"), py::arg("joint_min"),
           py::arg("joint_max"), py::arg("circles"), py::arg("rects"))
      .def("forward_kinematics", &ArmScene::forward_kinematics, py::arg("q"),
           "Base, joint 1, joint 2 and end-effector positions.")
      .def("in_collision", &ArmScene::in_collision, py::arg("q"))
      .def("within_limits", &ArmScene::within_limits, py::arg("q"))
      .def("edge_free", &ArmScene::edge_free, py::arg("a"), py::arg("b"), py::arg("resolution"))
      .def("plan", &ArmScene::plan, py::arg("start"), py::arg("goal"), py::arg("seed") = 1,
           py::arg("max_iterations") = 5000, py::arg("step_size") = 0.3,
           py::arg("edge_resolution") = 0.02, py::arg("smoothing_iterations") = 200,
           "RRT-Connect. Returns (status, path, iterations, tree_nodes).");
}
