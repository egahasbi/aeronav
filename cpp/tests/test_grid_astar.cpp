#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "aeronav/grid_astar.hpp"

using aeronav::AStarWorkspace;
using aeronav::Cell;
using aeronav::GridView;
using aeronav::Heuristic;

namespace {

// Owning test grid (row-major, 0 = free).
class TestGrid {
 public:
  TestGrid(int w, int h) : w_(w), h_(h), cells_(static_cast<std::size_t>(w) * h, 0) {}
  void set(int x, int y, bool occupied = true) {
    cells_[static_cast<std::size_t>(y) * static_cast<std::size_t>(w_) +
           static_cast<std::size_t>(x)] = occupied ? 1 : 0;
  }
  GridView view() const { return GridView{cells_.data(), w_, h_}; }

 private:
  int w_;
  int h_;
  std::vector<std::uint8_t> cells_;
};

double path_cost(const std::vector<Cell>& path) {
  double total = 0.0;
  for (std::size_t i = 1; i < path.size(); ++i) {
    total += std::hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
  }
  return total;
}

}  // namespace

TEST(GridAStar, EmptyGridOptimalCost) {
  TestGrid g(20, 20);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {1, 1}, {11, 6}, Heuristic::Octile, ws);
  ASSERT_TRUE(res.found);
  // dx=10, dy=5 -> 5 diagonal + 5 straight steps.
  EXPECT_NEAR(res.cost, 5.0 * std::sqrt(2.0) + 5.0, 1e-9);
  EXPECT_NEAR(path_cost(res.path), res.cost, 1e-9);
  EXPECT_EQ(res.path.front(), (Cell{1, 1}));
  EXPECT_EQ(res.path.back(), (Cell{11, 6}));
  EXPECT_EQ(res.path.size(), 11U);
}

TEST(GridAStar, EuclideanHeuristicFindsSameCost) {
  TestGrid g(20, 20);
  AStarWorkspace ws;
  const auto a = aeronav::astar(g.view(), {1, 1}, {11, 6}, Heuristic::Octile, ws);
  const auto b = aeronav::astar(g.view(), {1, 1}, {11, 6}, Heuristic::Euclidean, ws);
  ASSERT_TRUE(a.found);
  ASSERT_TRUE(b.found);
  EXPECT_NEAR(a.cost, b.cost, 1e-9);
}

TEST(GridAStar, PureDiagonalUsesDiagonalMoves) {
  TestGrid g(10, 10);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {0, 0}, {5, 5}, Heuristic::Octile, ws);
  ASSERT_TRUE(res.found);
  EXPECT_NEAR(res.cost, 5.0 * std::sqrt(2.0), 1e-9);
  ASSERT_EQ(res.path.size(), 6U);
  for (int i = 0; i <= 5; ++i) EXPECT_EQ(res.path[static_cast<std::size_t>(i)], (Cell{i, i}));
}

TEST(GridAStar, StartEqualsGoal) {
  TestGrid g(10, 10);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {3, 3}, {3, 3}, Heuristic::Octile, ws);
  ASSERT_TRUE(res.found);
  EXPECT_EQ(res.path.size(), 1U);
  EXPECT_EQ(res.cost, 0.0);
  EXPECT_EQ(res.nodes_expanded, 1);
}

TEST(GridAStar, BlockedGoalOrStartOrOutOfBounds) {
  TestGrid g(12, 12);
  g.set(5, 5);
  AStarWorkspace ws;
  const auto blocked_goal = aeronav::astar(g.view(), {1, 1}, {5, 5}, Heuristic::Octile, ws);
  EXPECT_FALSE(blocked_goal.found);
  EXPECT_EQ(blocked_goal.nodes_expanded, 0);
  const auto blocked_start = aeronav::astar(g.view(), {5, 5}, {1, 1}, Heuristic::Octile, ws);
  EXPECT_FALSE(blocked_start.found);
  EXPECT_FALSE(aeronav::astar(g.view(), {-1, 0}, {5, 6}, Heuristic::Octile, ws).found);
  EXPECT_FALSE(aeronav::astar(g.view(), {0, 0}, {12, 3}, Heuristic::Octile, ws).found);
}

TEST(GridAStar, NoPathThroughFullWall) {
  TestGrid g(20, 20);
  for (int y = 0; y < 20; ++y) g.set(10, y);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {2, 10}, {17, 10}, Heuristic::Octile, ws);
  EXPECT_FALSE(res.found);
  EXPECT_TRUE(res.path.empty());
  EXPECT_GT(res.nodes_expanded, 0);
}

TEST(GridAStar, NoDiagonalCornerCutting) {
  TestGrid g(10, 10);
  // Checkerboard pinch blocks the diagonal (4,4) -> (5,5).
  g.set(4, 5);
  g.set(5, 4);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {4, 4}, {5, 5}, Heuristic::Octile, ws);
  // Both orthogonal neighbours of the pinch are blocked, so (5,5) is only reachable by going around.
  ASSERT_TRUE(res.found);
  EXPECT_GT(res.cost, std::sqrt(2.0));
  for (std::size_t i = 1; i < res.path.size(); ++i) {
    const Cell a = res.path[i - 1];
    const Cell b = res.path[i];
    if (a.x != b.x && a.y != b.y) {
      EXPECT_FALSE(g.view().blocked(b.x, a.y));
      EXPECT_FALSE(g.view().blocked(a.x, b.y));
    }
  }
}

TEST(GridAStar, DeterministicAcrossWorkspaceReuse) {
  TestGrid big(60, 60);
  for (int y = 5; y < 50; ++y) big.set(30, y);
  TestGrid small(8, 8);
  AStarWorkspace ws;
  const auto first = aeronav::astar(big.view(), {2, 2}, {57, 57}, Heuristic::Octile, ws);
  // Shrink and regrow the workspace between runs; results must not change.
  (void)aeronav::astar(small.view(), {0, 0}, {7, 7}, Heuristic::Octile, ws);
  const auto second = aeronav::astar(big.view(), {2, 2}, {57, 57}, Heuristic::Octile, ws);
  ASSERT_TRUE(first.found);
  ASSERT_EQ(first.path.size(), second.path.size());
  for (std::size_t i = 0; i < first.path.size(); ++i) EXPECT_EQ(first.path[i], second.path[i]);
  EXPECT_EQ(first.nodes_expanded, second.nodes_expanded);
  EXPECT_EQ(first.cost, second.cost);
}

TEST(Supercover, DiagonalCornerIncludesBothNeighbours) {
  const auto line = aeronav::supercover_line({0, 0}, {2, 2});
  auto has = [&line](int x, int y) {
    for (const Cell& c : line) {
      if (c.x == x && c.y == y) return true;
    }
    return false;
  };
  EXPECT_TRUE(has(0, 0));
  EXPECT_TRUE(has(2, 2));
  EXPECT_TRUE(has(1, 0));
  EXPECT_TRUE(has(0, 1));
}

TEST(Supercover, StraightLineAndSinglePoint) {
  const auto horiz = aeronav::supercover_line({0, 3}, {4, 3});
  ASSERT_EQ(horiz.size(), 5U);
  for (int i = 0; i < 5; ++i) EXPECT_EQ(horiz[static_cast<std::size_t>(i)], (Cell{i, 3}));
  EXPECT_EQ(aeronav::supercover_line({2, 2}, {2, 2}).size(), 1U);
}

TEST(LineOfSight, BlockedByObstacleAndBounds) {
  TestGrid g(10, 10);
  EXPECT_TRUE(aeronav::has_line_of_sight(g.view(), {0, 0}, {9, 9}));
  g.set(5, 5);
  EXPECT_FALSE(aeronav::has_line_of_sight(g.view(), {0, 0}, {9, 9}));
  EXPECT_FALSE(aeronav::has_line_of_sight(g.view(), {0, 0}, {10, 0}));
}

TEST(SmoothPath, ShortensAndKeepsLineOfSight) {
  TestGrid g(30, 30);
  for (int y = 4; y < 22; ++y) g.set(14, y);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {3, 12}, {26, 12}, Heuristic::Octile, ws);
  ASSERT_TRUE(res.found);
  const auto smoothed = aeronav::smooth_path(g.view(), res.path);
  EXPECT_LT(smoothed.size(), res.path.size());
  EXPECT_EQ(smoothed.front(), (Cell{3, 12}));
  EXPECT_EQ(smoothed.back(), (Cell{26, 12}));
  for (std::size_t i = 1; i < smoothed.size(); ++i) {
    EXPECT_TRUE(aeronav::has_line_of_sight(g.view(), smoothed[i - 1], smoothed[i]));
  }
}

TEST(SmoothPath, OpenGridCollapsesToEndpoints) {
  TestGrid g(20, 20);
  AStarWorkspace ws;
  const auto res = aeronav::astar(g.view(), {1, 1}, {11, 6}, Heuristic::Octile, ws);
  const auto smoothed = aeronav::smooth_path(g.view(), res.path);
  ASSERT_EQ(smoothed.size(), 2U);
  EXPECT_EQ(smoothed.front(), (Cell{1, 1}));
  EXPECT_EQ(smoothed.back(), (Cell{11, 6}));
}
