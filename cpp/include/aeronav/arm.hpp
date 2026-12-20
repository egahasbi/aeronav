// Planar 3-link robot arm: forward kinematics, capsule collision checking against
// circular / axis-aligned rectangular obstacles, and RRT-Connect motion planning in
// joint space with random-shortcut smoothing.
//
// Software simulation only: this models an idealised planar arm, not a real robot.
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <vector>

namespace aeronav {

inline constexpr int kArmDof = 3;
inline constexpr double kPi = 3.14159265358979323846;

using JointVec = Eigen::Matrix<double, kArmDof, 1>;
using Vec2 = Eigen::Vector2d;

// Links are capsules: the segment between consecutive joint positions, inflated by
// `link_radius`. Joint 0 sits at `base`; joint angles are relative to the previous link.
struct ArmModel {
  std::array<double, kArmDof> link_lengths{1.0, 0.8, 0.5};
  Vec2 base{0.0, 0.0};
  double link_radius{0.05};
  JointVec joint_min{JointVec::Constant(-kPi)};
  JointVec joint_max{JointVec::Constant(kPi)};
};

struct Circle {
  Vec2 center;
  double radius;
};

// Axis-aligned rectangle.
struct Rect {
  Vec2 min;
  Vec2 max;
};

struct Workspace {
  std::vector<Circle> circles;
  std::vector<Rect> rects;
};

// Base, joint 1, joint 2 and end-effector positions in the world frame.
using ArmPoints = std::array<Vec2, kArmDof + 1>;

ArmPoints forward_kinematics(const ArmModel& model, const JointVec& q);
bool within_limits(const ArmModel& model, const JointVec& q);

// Geometry helpers (exposed for tests).
double point_segment_distance(const Vec2& p, const Vec2& a, const Vec2& b);
double segment_segment_distance(const Vec2& a, const Vec2& b, const Vec2& c, const Vec2& d);
// 0 when the segment touches or lies inside the rectangle.
double segment_rect_distance(const Vec2& a, const Vec2& b, const Rect& rect);

// True if any link capsule overlaps an obstacle, or link 0 overlaps link 2 (self collision).
bool in_collision(const ArmModel& model, const Workspace& ws, const JointVec& q);

// Checks configurations spaced at most `resolution` radians apart (Euclidean joint
// distance) along the straight joint-space segment a -> b, including b but not a.
bool edge_free(const ArmModel& model, const Workspace& ws, const JointVec& a, const JointVec& b,
               double resolution);

enum class PlanStatus {
  Success,
  InvalidInput,
  StartInCollision,
  GoalInCollision,
  MaxIterations,
};

const char* to_string(PlanStatus status) noexcept;

struct RrtParams {
  int max_iterations{5000};
  double step_size{0.3};         // max tree extension, radians (Euclidean in joint space)
  double edge_resolution{0.02};  // collision-check spacing along edges, radians
  int smoothing_iterations{200};
  std::uint64_t seed{1};
};

struct ArmPlanResult {
  PlanStatus status{PlanStatus::MaxIterations};
  std::vector<JointVec> path;  // start .. goal inclusive, every edge checked at edge_resolution
  int iterations{0};
  int tree_nodes{0};
};

ArmPlanResult plan_rrt_connect(const ArmModel& model, const Workspace& ws, const JointVec& start,
                               const JointVec& goal, const RrtParams& params);

}  // namespace aeronav
