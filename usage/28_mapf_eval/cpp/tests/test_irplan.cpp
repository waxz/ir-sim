// Unit tests (no framework): exit code 0 when all pass.
#include <cmath>
#include <cstdio>
#include <random>

#include "irplan/astar.hpp"
#include "irplan/grid.hpp"
#include "irplan/mapf.hpp"
#include "irplan/refine.hpp"

using namespace irplan;

static int failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);      \
      ++failures;                                                      \
    }                                                                  \
  } while (0)

static void empty_grid_octile() {
  Grid g(20, 10);
  AStar a(g);
  auto r = a.plan(0, 0, 19, 9);
  CHECK(r.found);
  CHECK(std::abs(r.cost - (9 * std::sqrt(2.0) + 10)) < 1e-9);
  AStar a4(g, 4);
  CHECK(std::abs(a4.plan(0, 0, 19, 9).cost - 28) < 1e-9);
}

static void no_corner_cutting() {
  // . #
  // # .     diagonal between two blocked cells is forbidden -> no path
  Grid g(2, 2);
  g.blocked[g.idx(1, 0)] = 1;
  g.blocked[g.idx(0, 1)] = 1;
  AStar a(g);
  CHECK(!a.plan(0, 0, 1, 1).found);
  // one blocked side is also enough to forbid the diagonal: cost 2, not sqrt 2
  Grid h(2, 2);
  h.blocked[h.idx(1, 0)] = 1;
  AStar b(h);
  auto r = b.plan(0, 0, 1, 1);
  CHECK(r.found && std::abs(r.cost - 2.0) < 1e-9);
}

static void unreachable_and_blocked_endpoints() {
  Grid g(5, 5);
  for (int j = 0; j < 5; ++j) g.blocked[g.idx(2, j)] = 1;
  AStar a(g);
  CHECK(!a.plan(0, 0, 4, 4).found);
  CHECK(!a.plan(2, 2, 4, 4).found);
  CHECK(a.plan(0, 0, 1, 4).found);  // buffers reused after failures
}

static void edt_matches_brute_force() {
  std::mt19937 rng(1);
  for (int trial = 0; trial < 20; ++trial) {
    Grid g(17 + trial, 13);
    for (auto& b : g.blocked) b = (rng() % 10) == 0;
    auto d = distance_cells(g, true);
    for (int i = 0; i < g.W; ++i)
      for (int j = 0; j < g.H; ++j) {
        double best = 1e18;
        for (int a = -1; a <= g.W; ++a)
          for (int b = -1; b <= g.H; ++b) {
            bool blk = !g.inside(a, b) || g.blocked[g.idx(a, b)];
            if (blk) best = std::min(best, std::hypot(a - i, b - j));
          }
        CHECK(std::abs(d[g.idx(i, j)] - best) < 1e-9);
      }
  }
}

static void astar_optimal_vs_dijkstra() {
  // random maps: A* cost equals a plain Dijkstra with the same move rules
  std::mt19937 rng(7);
  for (int trial = 0; trial < 30; ++trial) {
    Grid g(30, 25);
    for (auto& b : g.blocked) b = (rng() % 4) == 0;
    g.blocked[g.idx(0, 0)] = 0;
    g.blocked[g.idx(29, 24)] = 0;
    AStar a(g);
    auto r = a.plan(0, 0, 29, 24);
    // Dijkstra
    std::vector<double> dist(g.blocked.size(), 1e18);
    using QI = std::pair<double, int>;
    std::priority_queue<QI, std::vector<QI>, std::greater<QI>> q;
    dist[0] = 0;
    q.push({0, 0});
    const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1}, DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    while (!q.empty()) {
      auto [d, id] = q.top();
      q.pop();
      if (d > dist[id]) continue;
      int x = g.xi(id), y = g.yj(id);
      for (int k = 0; k < 8; ++k) {
        int nx = x + DX[k], ny = y + DY[k];
        if (!g.free(nx, ny)) continue;
        if (k >= 4 && (!g.free(x + DX[k], y) || !g.free(x, y + DY[k]))) continue;
        double nd = d + (k >= 4 ? std::sqrt(2.0) : 1.0);
        if (nd < dist[g.idx(nx, ny)]) {
          dist[g.idx(nx, ny)] = nd;
          q.push({nd, g.idx(nx, ny)});
        }
      }
    }
    double ref = dist[g.idx(29, 24)];
    CHECK(r.found == (ref < 1e17));
    if (r.found) CHECK(std::abs(r.cost - ref) < 1e-9);
  }
}

static void line_of_sight() {
  Grid g(10, 10);
  g.blocked[g.idx(5, 5)] = 1;
  CHECK(!line_free(g, 0.5, 0.5, 9.5, 9.5));  // through the blocked cell's corners
  CHECK(line_free(g, 0.5, 0.5, 9.5, 0.5));
  CHECK(!line_free(g, 4.5, 5.5, 6.5, 5.5));
  // exact corner crossing next to a blocked side cell
  Grid h(3, 3);
  h.blocked[h.idx(1, 0)] = 1;
  CHECK(!line_free(h, 0.5, 0.5, 2.5, 2.5));  // crosses the corner (1,1) next to blocked side cell (1,0)
  Grid e(3, 3);
  CHECK(line_free(e, 0.5, 0.5, 2.5, 2.5));   // same segment, nothing blocked
  CHECK(!line_free(h, 0.5, 0.5, 2.5, 0.5));
}

static void inflation() {
  Grid g(21, 21, 0.1);
  g.blocked[g.idx(10, 10)] = 1;
  Grid c = inflate(g, 0.3, false);
  // cell (13,10): centre distance 3 cells -> clearance (3-0.5)*0.1 = 0.25 < 0.3 -> blocked
  CHECK(c.blocked[c.idx(13, 10)]);
  // cell (14,10): clearance 0.35 -> free
  CHECK(!c.blocked[c.idx(14, 10)]);
}

static void mapf_small() {
  // corridor swap with a side pocket: two agents must exchange ends of a corridor
  //  y=1:  . # . # .
  //  y=0:  . . . . .
  Grid g(5, 2);
  g.blocked[g.idx(1, 1)] = 1;
  g.blocked[g.idx(3, 1)] = 1;
  MapfGraph G(g);
  Config S{g.idx(0, 0), g.idx(4, 0)}, T{g.idx(4, 0), g.idx(0, 0)};
  LaCAM l(G, S, T, 0);
  auto r = l.solve(5.0);
  CHECK(r.solved);
  CHECK(check_plan(G, S, T, r.plan).empty());
  // pure corridor without pocket: unsolvable; LaCAM must exhaust the search and report it
  Grid c(4, 1);
  MapfGraph Gc(c);
  Config S2{c.idx(0, 0), c.idx(3, 0)}, T2{c.idx(3, 0), c.idx(0, 0)};
  LaCAM l2(Gc, S2, T2, 0);
  auto r2 = l2.solve(5.0);
  CHECK(!r2.solved);
  CHECK(r2.reason == "no solution (search exhausted)");
}

static void mapf_random() {
  // random 16x16 maps, 20 agents: every solution must pass the independent checker
  std::mt19937 rng(3);
  int solved = 0;
  for (int trial = 0; trial < 20; ++trial) {
    Grid g(16, 16);
    for (auto& b : g.blocked) b = (rng() % 6) == 0;
    MapfGraph G(g);
    // free cells of the largest component reachable from a random free cell
    std::vector<int> fr;
    for (int k = 0; k < int(g.blocked.size()); ++k)
      if (!g.blocked[k]) fr.push_back(k);
    int root = fr[rng() % fr.size()];
    auto d = G.bfs(root);
    std::vector<int> comp;
    for (int k : fr)
      if (d[k] != INT32_MAX) comp.push_back(k);
    if (comp.size() < 60) continue;
    std::shuffle(comp.begin(), comp.end(), rng);
    Config S(comp.begin(), comp.begin() + 20), T(comp.begin() + 20, comp.begin() + 40);
    for (int variant = 0; variant < 3; ++variant) {
      LaCAM l(G, S, T, trial, false, variant >= 1, variant == 2 ? 5 : 1);
      auto r = l.solve(5.0);
      if (r.solved) {
        ++solved;
        CHECK(check_plan(G, S, T, r.plan).empty());
        CHECK(r.sum_of_loss >= r.sum_of_loss_lb);
        if (variant == 1) {  // LNS refinement: still valid, never worse in sum of costs
          RefineStats rs;
          MapfResult q;
          q.plan = refine_lns(G, S, T, l.distances(), r.plan, 0.2, trial, &rs);
          fill_metrics(q, T);
          CHECK(check_plan(G, S, T, q.plan).empty());
          CHECK(q.sum_of_costs <= r.sum_of_costs);
          CHECK(rs.cost_after == q.sum_of_costs);
          // SIPP with the sum-of-loss objective: valid, never worse in sum of loss
          RefineStats rl;
          MapfResult w;
          w.plan = refine_lns(G, S, T, l.distances(), r.plan, 0.2, trial, &rl, true, true);
          fill_metrics(w, T);
          CHECK(check_plan(G, S, T, w.plan).empty());
          CHECK(w.sum_of_loss <= r.sum_of_loss);
          CHECK(rl.cost_after == w.sum_of_loss);
        }
      }
    }
  }
  CHECK(solved > 0);
}


static void sipp_equals_astar() {
  // on collision tables built from LaCAM plans, SIPP and space-time A* give the same arrival time, and SIPP's path
  // is conflict-free against the table
  std::mt19937 rng(11);
  int compared = 0;
  for (int trial = 0; trial < 15; ++trial) {
    Grid g(14, 14);
    for (auto& b : g.blocked) b = (rng() % 6) == 0;
    MapfGraph G(g);
    std::vector<int> fr;
    for (int k = 0; k < int(g.blocked.size()); ++k)
      if (!g.blocked[k]) fr.push_back(k);
    auto d = G.bfs(fr[rng() % fr.size()]);
    std::vector<int> comp;
    for (int k : fr)
      if (d[k] != INT32_MAX) comp.push_back(k);
    if (comp.size() < 60) continue;
    std::shuffle(comp.begin(), comp.end(), rng);
    Config S(comp.begin(), comp.begin() + 25), T(comp.begin() + 25, comp.begin() + 50);
    LaCAM l(G, S, T, trial, false, true);
    auto r = l.solve(5.0);
    if (!r.solved) continue;
    const int n = int(S.size());
    std::vector<std::vector<int>> paths(n);
    for (int i = 0; i < n; ++i) {
      int last = int(r.plan.size()) - 1;
      while (last > 0 && r.plan[last - 1][i] == T[i]) --last;
      for (int t = 0; t <= last; ++t) paths[i].push_back(r.plan[t][i]);
    }
    CollisionTable CT(g.blocked.size());
    for (int i = 0; i < n; ++i) CT.enroll(i, paths[i]);
    for (int i = 0; i < n; ++i) {
      CT.clear(i, paths[i]);
      auto a = st_astar(G, CT, l.distances()[i], S[i], T[i], 1 << 20, 400);
      auto b = sipp(G, CT, l.distances()[i], S[i], T[i], 1 << 20);
      CHECK(a.size() == b.size());
      if (!b.empty()) {
        ++compared;
        CHECK(b.front() == S[i] && b.back() == T[i]);
        for (size_t t = 1; t < b.size(); ++t) {
          CHECK(CT.vertex_free(b[t], int(t)));
          if (b[t] != b[t - 1]) CHECK(CT.edge_free(b[t - 1], b[t], int(t) - 1));
        }
      }
      CT.enroll(i, paths[i]);
    }
  }
  CHECK(compared > 100);
}

int main() {
  mapf_small();
  mapf_random();
  sipp_equals_astar();
  empty_grid_octile();
  no_corner_cutting();
  unreachable_and_blocked_endpoints();
  edt_matches_brute_force();
  astar_optimal_vs_dijkstra();
  line_of_sight();
  inflation();
  if (failures == 0) std::printf("all tests passed\n");
  return failures == 0 ? 0 : 1;
}
