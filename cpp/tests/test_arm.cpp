#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "aeronav/arm.hpp"

using aeronav::ArmModel;
using aeronav::ArmPlanResult;
using aeronav::Circle;
using aeronav::JointVec;
using aeronav::PlanStatus;
using aeronav::Rect;
using aeronav::RrtParams;
using aeronav::Vec2;
using aeronav::Workspace;

namespace {

constexpr double kPiHalf = aeronav::kPi / 2.0;

ArmModel unit_arm(double radius = 0.1) {
  ArmModel m;
  m.link_lengths = {1.0, 1.0, 1.0};
  m.link_radius = radius;
  return m;
}

JointVec q3(double a, double b, double c) { return JointVec(a, b, c); }

void expect_point(const Vec2& p, double x, double y) {
  EXPECT_NEAR(p.x(), x, 1e-12);
  EXPECT_NEAR(p.y(), y, 1e-12);
}

// Independent edge validator: re-implements uniform joint-space interpolation at `resolution`.
bool path_is_collision_free(const ArmModel& m, const Workspace& ws,
                            const std::vector<JointVec>& path, double resolution) {
  if (path.empty() || aeronav::in_collision(m, ws, path.front())) return false;
  for (std::size_t i = 1; i < path.size(); ++i) {
    const double dist = (path[i] - path[i - 1]).norm();
    const int n = std::max(1, static_cast<int>(std::ceil(dist / resolution)));
    for (int k = 0; k <= n; ++k) {
      const JointVec q = path[i - 1] + (path[i] - path[i - 1]) * (static_cast<double>(k) / n);
      if (aeronav::in_collision(m, ws, q)) return false;
    }
  }
  return true;
}

// Circle that sits on the 45-degree line, blocking the direct start -> goal sweep.
Workspace blocked_scene() {
  Workspace ws;
  ws.circles.push_back({Vec2(1.5, 1.5), 0.4});
  return ws;
}

}  // namespace

// ----------------------------------------------------------------------- forward kinematics

TEST(ArmFk, StraightAlongX) {
  const auto p = aeronav::forward_kinematics(unit_arm(), q3(0, 0, 0));
  expect_point(p[0], 0, 0);
  expect_point(p[1], 1, 0);
  expect_point(p[2], 2, 0);
  expect_point(p[3], 3, 0);
}

TEST(ArmFk, StraightAlongY) {
  const auto p = aeronav::forward_kinematics(unit_arm(), q3(kPiHalf, 0, 0));
  expect_point(p[3], 0, 3);
}

TEST(ArmFk, ElbowBend) {
  // Link 1 up, link 2 turns -90 deg (to +x), link 3 continues: (0,1) -> (1,1) -> (2,1).
  const auto p = aeronav::forward_kinematics(unit_arm(), q3(kPiHalf, -kPiHalf, 0));
  expect_point(p[1], 0, 1);
  expect_point(p[2], 1, 1);
  expect_point(p[3], 2, 1);
}

TEST(ArmFk, AnglesAccumulateAlongTheChain) {
  // 45 deg, then +45 (absolute 90, up), then -90 (absolute 0, +x).
  const auto p = aeronav::forward_kinematics(unit_arm(), q3(kPiHalf / 2, kPiHalf / 2, -kPiHalf));
  const double s = std::sqrt(2.0) / 2.0;
  expect_point(p[1], s, s);
  expect_point(p[2], s, s + 1.0);
  expect_point(p[3], s + 1.0, s + 1.0);
}

TEST(ArmFk, UnequalLinksAndBaseOffset) {
  ArmModel m;
  m.link_lengths = {1.0, 0.8, 0.5};
  m.base = Vec2(1.0, 2.0);
  const auto p = aeronav::forward_kinematics(m, q3(0, 0, 0));
  expect_point(p[3], 1.0 + 2.3, 2.0);
}

TEST(ArmFk, JointLimits) {
  ArmModel m = unit_arm();
  m.joint_min = JointVec::Constant(-1.0);
  m.joint_max = JointVec::Constant(1.0);
  EXPECT_TRUE(aeronav::within_limits(m, q3(0, 1.0, -1.0)));
  EXPECT_FALSE(aeronav::within_limits(m, q3(0, 1.01, 0)));
}

// ------------------------------------------------------------------------------ geometry

TEST(ArmGeometry, PointAndSegmentDistances) {
  EXPECT_NEAR(aeronav::point_segment_distance(Vec2(1, 1), Vec2(0, 0), Vec2(2, 0)), 1.0, 1e-12);
  // Beyond the end: distance to the endpoint, not the infinite line.
  EXPECT_NEAR(aeronav::point_segment_distance(Vec2(3, 1), Vec2(0, 0), Vec2(2, 0)), std::sqrt(2.0),
              1e-12);
  EXPECT_NEAR(aeronav::point_segment_distance(Vec2(3, 4), Vec2(0, 0), Vec2(0, 0)), 5.0, 1e-12);
  // Crossing segments have distance 0; parallel ones report the gap.
  EXPECT_EQ(aeronav::segment_segment_distance(Vec2(0, 0), Vec2(2, 2), Vec2(0, 2), Vec2(2, 0)), 0.0);
  EXPECT_NEAR(aeronav::segment_segment_distance(Vec2(0, 0), Vec2(2, 0), Vec2(0, 1), Vec2(2, 1)),
              1.0, 1e-12);
}

// ----------------------------------------------------------------------------- collision

TEST(ArmCollision, FreeWorkspaceIsFree) {
  Workspace ws;
  EXPECT_FALSE(aeronav::in_collision(unit_arm(), ws, q3(0, 0, 0)));
}

TEST(ArmCollision, CircleBoundaryIncludesLinkRadius) {
  // Arm lies on y=0 from x=0..3; circle r=0.3, link radius 0.1 -> contact at centre height 0.4.
  const ArmModel m = unit_arm(0.1);
  Workspace ws;
  ws.circles.push_back({Vec2(1.5, 0.4 + 1e-6), 0.3});
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
  ws.circles[0].center = Vec2(1.5, 0.4 - 1e-6);
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
}

TEST(ArmCollision, CircleBeyondArmTipUsesEndpointDistance) {
  const ArmModel m = unit_arm(0.1);
  Workspace ws;
  ws.circles.push_back({Vec2(3.5, 0.0), 0.3});  // 0.5 from the tip, needs <= 0.4
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
  ws.circles[0].center = Vec2(3.35, 0.0);
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
}

TEST(ArmCollision, RectangleCases) {
  const ArmModel m = unit_arm(0.1);
  Workspace ws;
  // Entirely above the arm with a 0.2 gap (> link radius): free.
  ws.rects.push_back({Vec2(2.0, 0.2), Vec2(2.5, 0.5)});
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
  // Gap 0.05 (< link radius 0.1): collision.
  ws.rects[0] = {Vec2(2.0, 0.05), Vec2(2.5, 0.5)};
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
  // Link passes straight through the rectangle (no endpoint inside).
  ws.rects[0] = {Vec2(1.2, -0.5), Vec2(1.4, 0.5)};
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
  // Arm tip inside the rectangle.
  ws.rects[0] = {Vec2(2.9, -0.1), Vec2(3.5, 0.1)};
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
}

TEST(ArmCollision, SelfCollisionWhenFoldedBackOnItself) {
  const ArmModel m = unit_arm(0.05);
  Workspace ws;
  // Link 1 out, link 2 straight back to the base, link 3 continues past it: link 0 meets link 2.
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(0, aeronav::kPi, 0)));
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(0, 0, 0)));
}

TEST(ArmCollision, RotatingChangesOutcome) {
  const ArmModel m = unit_arm(0.05);
  Workspace ws = blocked_scene();
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(0, 0, 0)));        // along +x
  EXPECT_FALSE(aeronav::in_collision(m, ws, q3(kPiHalf, 0, 0)));  // along +y
  EXPECT_TRUE(aeronav::in_collision(m, ws, q3(kPiHalf / 2, 0, 0)));  // through the circle
}

// ---------------------------------------------------------------------------------- RRT

TEST(ArmPlanner, FreeSpaceUsesDirectConnection) {
  const ArmModel m = unit_arm(0.05);
  Workspace ws;
  RrtParams params;
  const ArmPlanResult r = aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(1.0, -0.5, 0.2), params);
  ASSERT_EQ(r.status, PlanStatus::Success);
  EXPECT_EQ(r.path.size(), 2U);
  EXPECT_EQ(r.iterations, 0);
}

TEST(ArmPlanner, RejectsBadInputsAndCollidingEndpoints) {
  const ArmModel m = unit_arm(0.05);
  const Workspace ws = blocked_scene();
  RrtParams params;
  EXPECT_EQ(aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(10.0, 0, 0), params).status,
            PlanStatus::InvalidInput);
  EXPECT_EQ(aeronav::plan_rrt_connect(m, ws, q3(kPiHalf / 2, 0, 0), q3(0, 0, 0), params).status,
            PlanStatus::StartInCollision);
  EXPECT_EQ(aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf / 2, 0, 0), params).status,
            PlanStatus::GoalInCollision);
  RrtParams bad;
  bad.step_size = 0.0;
  EXPECT_EQ(aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf, 0, 0), bad).status,
            PlanStatus::InvalidInput);
}

TEST(ArmPlanner, ZeroIterationsReportsMaxIterationsWhenDirectEdgeBlocked) {
  const ArmModel m = unit_arm(0.05);
  RrtParams params;
  params.max_iterations = 0;
  EXPECT_EQ(
      aeronav::plan_rrt_connect(m, blocked_scene(), q3(0, 0, 0), q3(kPiHalf, 0, 0), params).status,
      PlanStatus::MaxIterations);
}

TEST(ArmPlanner, FindsCollisionFreePathAroundObstacle) {
  const ArmModel m = unit_arm(0.05);
  const Workspace ws = blocked_scene();
  const JointVec start = q3(0, 0, 0);
  const JointVec goal = q3(kPiHalf, 0, 0);
  ASSERT_FALSE(aeronav::edge_free(m, ws, start, goal, 0.02));  // direct sweep is blocked

  RrtParams params;
  params.seed = 7;
  const ArmPlanResult r = aeronav::plan_rrt_connect(m, ws, start, goal, params);
  ASSERT_EQ(r.status, PlanStatus::Success);
  ASSERT_GE(r.path.size(), 3U);
  EXPECT_EQ(r.path.front(), start);
  EXPECT_EQ(r.path.back(), goal);
  for (const JointVec& q : r.path) EXPECT_TRUE(aeronav::within_limits(m, q));
  // The guarantee is collision-free at the planner's interpolation resolution; this loop is
  // an independent implementation of that sampling, not a call into edge_free().
  EXPECT_TRUE(path_is_collision_free(m, ws, r.path, params.edge_resolution));
}

TEST(ArmPlanner, SameSeedIsReproducible) {
  const ArmModel m = unit_arm(0.05);
  const Workspace ws = blocked_scene();
  RrtParams params;
  params.seed = 123;
  const auto a = aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf, 0, 0), params);
  const auto b = aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf, 0, 0), params);
  ASSERT_EQ(a.status, PlanStatus::Success);
  ASSERT_EQ(a.path.size(), b.path.size());
  for (std::size_t i = 0; i < a.path.size(); ++i) EXPECT_EQ(a.path[i], b.path[i]);
  EXPECT_EQ(a.iterations, b.iterations);
  EXPECT_EQ(a.tree_nodes, b.tree_nodes);
}

TEST(ArmPlanner, SmoothingNeverLengthensAndKeepsValidity) {
  const ArmModel m = unit_arm(0.05);
  const Workspace ws = blocked_scene();
  RrtParams raw;
  raw.seed = 99;
  raw.smoothing_iterations = 0;
  RrtParams smooth = raw;
  smooth.smoothing_iterations = 300;
  const auto a = aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf, 0, 0), raw);
  const auto b = aeronav::plan_rrt_connect(m, ws, q3(0, 0, 0), q3(kPiHalf, 0, 0), smooth);
  ASSERT_EQ(a.status, PlanStatus::Success);
  ASSERT_EQ(b.status, PlanStatus::Success);
  EXPECT_LE(b.path.size(), a.path.size());
  EXPECT_TRUE(path_is_collision_free(m, ws, b.path, smooth.edge_resolution));
}
