#include "aeronav/arm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace aeronav {

namespace {

double cross(const Vec2& a, const Vec2& b) { return a.x() * b.y() - a.y() * b.x(); }

// Proper crossing only (endpoints strictly on opposite sides of each other's line). Touching
// and collinear-overlap cases are handled by the endpoint-to-segment distances below.
bool segments_cross(const Vec2& p1, const Vec2& p2, const Vec2& p3, const Vec2& p4) {
  const double d1 = cross(p4 - p3, p1 - p3);
  const double d2 = cross(p4 - p3, p2 - p3);
  const double d3 = cross(p2 - p1, p3 - p1);
  const double d4 = cross(p2 - p1, p4 - p1);
  return ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) &&
         ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0));
}

bool point_in_rect(const Vec2& p, const Rect& r) {
  return p.x() >= r.min.x() && p.x() <= r.max.x() && p.y() >= r.min.y() && p.y() <= r.max.y();
}

// Uniform double in [0, 1) from a 64-bit engine. std::uniform_real_distribution is not
// specified bit-for-bit across standard libraries, so map the raw bits ourselves to keep
// seeded runs reproducible across compilers.
double unit_random(std::mt19937_64& rng) {
  return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
}

std::size_t index_random(std::mt19937_64& rng, std::size_t n) {
  return static_cast<std::size_t>(rng() % static_cast<std::uint64_t>(n));
}

struct Tree {
  std::vector<JointVec> q;
  std::vector<int> parent;

  int add(const JointVec& config, int parent_index) {
    q.push_back(config);
    parent.push_back(parent_index);
    return static_cast<int>(q.size()) - 1;
  }

  int nearest(const JointVec& target) const {
    int best = 0;
    double best_d2 = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < q.size(); ++i) {
      const double d2 = (q[i] - target).squaredNorm();
      if (d2 < best_d2) {
        best_d2 = d2;
        best = static_cast<int>(i);
      }
    }
    return best;
  }

  // root -> node
  std::vector<JointVec> trace(int node) const {
    std::vector<JointVec> out;
    for (int i = node; i != -1; i = parent[static_cast<std::size_t>(i)]) {
      out.push_back(q[static_cast<std::size_t>(i)]);
    }
    std::reverse(out.begin(), out.end());
    return out;
  }
};

enum class Extend { Trapped, Advanced, Reached };

Extend extend_tree(const ArmModel& model, const Workspace& ws, Tree& tree, const JointVec& target,
                   const RrtParams& params, int& new_index) {
  const int near_index = tree.nearest(target);
  const JointVec& q_near = tree.q[static_cast<std::size_t>(near_index)];
  const JointVec delta = target - q_near;
  const double dist = delta.norm();

  JointVec q_new;
  bool reached = false;
  if (dist <= params.step_size) {
    q_new = target;
    reached = true;
  } else {
    q_new = q_near + delta * (params.step_size / dist);
  }
  if (!edge_free(model, ws, q_near, q_new, params.edge_resolution)) return Extend::Trapped;
  new_index = tree.add(q_new, near_index);
  return reached ? Extend::Reached : Extend::Advanced;
}

Extend connect_tree(const ArmModel& model, const Workspace& ws, Tree& tree, const JointVec& target,
                    const RrtParams& params, int& last_index) {
  Extend status = Extend::Advanced;
  while (status == Extend::Advanced) {
    status = extend_tree(model, ws, tree, target, params, last_index);
  }
  return status;
}

void shortcut_smooth(const ArmModel& model, const Workspace& ws, std::vector<JointVec>& path,
                     const RrtParams& params, std::mt19937_64& rng) {
  for (int it = 0; it < params.smoothing_iterations && path.size() > 2; ++it) {
    const std::size_t n = path.size();
    const std::size_t i = index_random(rng, n - 2);                     // 0 .. n-3
    const std::size_t j = i + 2 + index_random(rng, n - (i + 2));       // i+2 .. n-1
    if (edge_free(model, ws, path[i], path[j], params.edge_resolution)) {
      path.erase(path.begin() + static_cast<std::ptrdiff_t>(i) + 1,
                 path.begin() + static_cast<std::ptrdiff_t>(j));
    }
  }
}

}  // namespace

const char* to_string(PlanStatus status) noexcept {
  switch (status) {
    case PlanStatus::Success: return "success";
    case PlanStatus::InvalidInput: return "invalid_input";
    case PlanStatus::StartInCollision: return "start_in_collision";
    case PlanStatus::GoalInCollision: return "goal_in_collision";
    case PlanStatus::MaxIterations: return "max_iterations";
  }
  return "unknown";
}

ArmPoints forward_kinematics(const ArmModel& model, const JointVec& q) {
  ArmPoints pts;
  pts[0] = model.base;
  double angle = 0.0;
  for (std::size_t i = 0; i < static_cast<std::size_t>(kArmDof); ++i) {
    angle += q[static_cast<Eigen::Index>(i)];
    pts[i + 1] = pts[i] + model.link_lengths[i] * Vec2(std::cos(angle), std::sin(angle));
  }
  return pts;
}

bool within_limits(const ArmModel& model, const JointVec& q) {
  return (q.array() >= model.joint_min.array()).all() && (q.array() <= model.joint_max.array()).all();
}

double point_segment_distance(const Vec2& p, const Vec2& a, const Vec2& b) {
  const Vec2 ab = b - a;
  const double len2 = ab.squaredNorm();
  if (len2 <= 0.0) return (p - a).norm();
  const double t = std::clamp((p - a).dot(ab) / len2, 0.0, 1.0);
  return (p - (a + t * ab)).norm();
}

double segment_segment_distance(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d) {
  if (segments_cross(a, b, c, d)) return 0.0;
  return std::min(std::min(point_segment_distance(a, c, d), point_segment_distance(b, c, d)),
                  std::min(point_segment_distance(c, a, b), point_segment_distance(d, a, b)));
}

double segment_rect_distance(const Vec2& a, const Vec2& b, const Rect& rect) {
  if (point_in_rect(a, rect) || point_in_rect(b, rect)) return 0.0;
  const Vec2 c00 = rect.min;
  const Vec2 c10(rect.max.x(), rect.min.y());
  const Vec2 c11 = rect.max;
  const Vec2 c01(rect.min.x(), rect.max.y());
  return std::min(std::min(segment_segment_distance(a, b, c00, c10),
                           segment_segment_distance(a, b, c10, c11)),
                  std::min(segment_segment_distance(a, b, c11, c01),
                           segment_segment_distance(a, b, c01, c00)));
}

bool in_collision(const ArmModel& model, const Workspace& ws, const JointVec& q) {
  const ArmPoints p = forward_kinematics(model, q);
  for (std::size_t i = 0; i < static_cast<std::size_t>(kArmDof); ++i) {
    const Vec2& a = p[i];
    const Vec2& b = p[i + 1];
    for (const Circle& c : ws.circles) {
      if (point_segment_distance(c.center, a, b) <= c.radius + model.link_radius) return true;
    }
    for (const Rect& r : ws.rects) {
      if (segment_rect_distance(a, b, r) <= model.link_radius) return true;
    }
  }
  // Non-adjacent links: link 0 vs link 2.
  return segment_segment_distance(p[0], p[1], p[2], p[3]) <= 2.0 * model.link_radius;
}

bool edge_free(const ArmModel& model, const Workspace& ws, const JointVec& a, const JointVec& b,
               double resolution) {
  const double dist = (b - a).norm();
  const int steps = std::max(1, static_cast<int>(std::ceil(dist / resolution)));
  for (int i = 1; i <= steps; ++i) {
    const JointVec q = a + (b - a) * (static_cast<double>(i) / static_cast<double>(steps));
    if (in_collision(model, ws, q)) return false;
  }
  return true;
}

ArmPlanResult plan_rrt_connect(const ArmModel& model, const Workspace& ws, const JointVec& start,
                               const JointVec& goal, const RrtParams& params) {
  ArmPlanResult result;
  if (params.max_iterations < 0 || !(params.step_size > 0.0) || !(params.edge_resolution > 0.0) ||
      params.smoothing_iterations < 0 || !within_limits(model, start) ||
      !within_limits(model, goal) || !start.allFinite() || !goal.allFinite()) {
    result.status = PlanStatus::InvalidInput;
    return result;
  }
  if (in_collision(model, ws, start)) {
    result.status = PlanStatus::StartInCollision;
    return result;
  }
  if (in_collision(model, ws, goal)) {
    result.status = PlanStatus::GoalInCollision;
    return result;
  }

  std::mt19937_64 rng(params.seed);

  if ((goal - start).norm() <= 1e-12) {
    result.status = PlanStatus::Success;
    result.path = {start};
    return result;
  }
  if (edge_free(model, ws, start, goal, params.edge_resolution)) {
    result.status = PlanStatus::Success;
    result.path = {start, goal};
    result.tree_nodes = 2;
    return result;
  }

  Tree start_tree;
  Tree goal_tree;
  start_tree.add(start, -1);
  goal_tree.add(goal, -1);

  Tree* ta = &start_tree;
  Tree* tb = &goal_tree;
  bool a_is_start = true;

  for (int iter = 1; iter <= params.max_iterations; ++iter) {
    result.iterations = iter;
    JointVec q_rand;
    for (Eigen::Index k = 0; k < kArmDof; ++k) {
      q_rand[k] = model.joint_min[k] + unit_random(rng) * (model.joint_max[k] - model.joint_min[k]);
    }

    int a_new = -1;
    if (extend_tree(model, ws, *ta, q_rand, params, a_new) != Extend::Trapped) {
      int b_last = -1;
      const JointVec target = ta->q[static_cast<std::size_t>(a_new)];
      if (connect_tree(model, ws, *tb, target, params, b_last) == Extend::Reached) {
        const std::vector<JointVec> from_a = ta->trace(a_new);
        const std::vector<JointVec> from_b = tb->trace(b_last);
        const std::vector<JointVec>& start_side = a_is_start ? from_a : from_b;
        const std::vector<JointVec>& goal_side = a_is_start ? from_b : from_a;
        std::vector<JointVec> path = start_side;
        // The two meeting nodes are the same configuration; skip the duplicate.
        for (std::size_t i = goal_side.size() - 1; i-- > 0;) path.push_back(goal_side[i]);

        shortcut_smooth(model, ws, path, params, rng);
        result.status = PlanStatus::Success;
        result.path = std::move(path);
        result.tree_nodes = static_cast<int>(start_tree.q.size() + goal_tree.q.size());
        return result;
      }
    }
    std::swap(ta, tb);
    a_is_start = !a_is_start;
  }

  result.status = PlanStatus::MaxIterations;
  result.tree_nodes = static_cast<int>(start_tree.q.size() + goal_tree.q.size());
  return result;
}

}  // namespace aeronav
