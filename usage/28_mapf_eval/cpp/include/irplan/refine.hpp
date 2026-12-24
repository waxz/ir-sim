// Large neighbourhood search refinement of a MAPF plan (MAPF-LNS, Li et al. 2021; as used by lacam3's refiner):
// repeatedly remove the paths of a random group of 1..30 agents and replan them one by one around all others with
// space-time A*; keep the new paths when the group's sum of costs does not increase.
// Differences from lacam3: space-time A* instead of SIPP, sum of costs (arrival times) instead of sum of loss,
// single-threaded passes after the first solution.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <vector>

#include "irplan/mapf.hpp"

namespace irplan {

class CollisionTable {
 public:
  explicit CollisionTable(size_t V) : body_(V), rest_(V) {}

  // path[t] for t = 0..T; the agent rests at path.back() from T on
  void enroll(int i, const std::vector<int>& path) {
    for (size_t t = 0; t < path.size(); ++t) {
      auto& b = body_[path[t]];
      if (b.size() <= t) b.resize(t + 1);
      b[t].push_back(i);
    }
    rest_[path.back()].push_back(int(path.size()) - 1);
  }
  void clear(int i, const std::vector<int>& path) {
    for (size_t t = 0; t < path.size(); ++t) {
      auto& e = body_[path[t]][t];
      e.erase(std::find(e.begin(), e.end(), i));
    }
    auto& r = rest_[path.back()];
    r.erase(std::find(r.begin(), r.end(), int(path.size()) - 1));
  }
  bool vertex_free(int v, int t) const {
    const auto& b = body_[v];
    if (size_t(t) < b.size() && !b[t].empty()) return false;
    for (int T : rest_[v])
      if (t >= T) return false;  // someone rests there
    return true;
  }
  bool edge_free(int u, int v, int t) const {  // move u -> v between t and t+1: no agent doing v -> u
    const auto& bu = body_[u];
    const auto& bv = body_[v];
    if (size_t(t + 1) >= bu.size() || size_t(t) >= bv.size()) return true;
    for (int j : bu[t + 1])
      for (int k : bv[t])
        if (j == k) return false;
    return true;
  }
  // the agent may stop at v only after every other visit of v; -1 if nobody visits; INT32_MAX if someone rests there
  int last_visit(int v) const {
    if (!rest_[v].empty()) return INT32_MAX;
    const auto& b = body_[v];
    for (int t = int(b.size()) - 1; t >= 0; --t)
      if (!b[t].empty()) return t;
    return -1;
  }

 private:
  std::vector<std::vector<std::vector<int>>> body_;  // body_[v][t]: agents at v at t
  std::vector<std::vector<int>> rest_;               // rest_[v]: arrival times of agents resting at v
};

// Space-time A*: shortest arrival time at goal under the collision table; empty if none with arrival <= bound.
inline std::vector<int> st_astar(const MapfGraph& G, const CollisionTable& CT, const std::vector<int>& dist, int s,
                                 int g, int bound, int horizon) {
  const int after = CT.last_visit(g);
  if (after == INT32_MAX) return {};
  struct Node {
    int f, t, v;
  };
  auto cmp = [](const Node& a, const Node& b) { return a.f > b.f || (a.f == b.f && a.t < b.t); };
  std::priority_queue<Node, std::vector<Node>, decltype(cmp)> open(cmp);
  std::unordered_map<int64_t, int64_t> parent;  // key(v, t) -> key(parent)
  const int64_t TT = int64_t(horizon) + 2;
  auto key = [&](int v, int t) { return int64_t(v) * TT + t; };
  if (!CT.vertex_free(s, 0)) return {};
  open.push({dist[s], 0, s});
  parent[key(s, 0)] = -1;
  while (!open.empty()) {
    Node n = open.top();
    open.pop();
    if (n.v == g && n.t > after) {
      std::vector<int> path(n.t + 1);
      for (int64_t k = key(n.v, n.t); k != -1; k = parent[k]) path[k % TT] = int(k / TT);
      return path;
    }
    if (n.t >= horizon) continue;
    auto try_move = [&](int u) {
      const int t1 = n.t + 1;
      if (t1 + dist[u] > bound) return;
      if (!CT.vertex_free(u, t1) || (u != n.v && !CT.edge_free(n.v, u, n.t))) return;
      const int64_t k = key(u, t1);
      if (parent.count(k)) return;
      parent[k] = key(n.v, n.t);
      open.push({t1 + dist[u], t1, u});
    };
    try_move(n.v);
    for (int u : G.nbr[n.v]) try_move(u);
  }
  return {};
}

struct RefineStats {
  int64_t iterations = 0, accepted = 0, cost_before = 0, cost_after = 0;
};

// plan: configurations (plan[t][i]); returns the refined plan (same format), never worse in sum of costs.
inline std::vector<Config> refine_lns(const MapfGraph& G, const Config& starts, const Config& goals,
                                      const std::vector<std::vector<int>>& dist, std::vector<Config> plan,
                                      double seconds, int seed, RefineStats* stats = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  const int n = int(starts.size());
  // configurations -> paths truncated at final arrival
  std::vector<std::vector<int>> paths(n);
  const int T = int(plan.size()) - 1;
  for (int i = 0; i < n; ++i) {
    int last = T;
    while (last > 0 && plan[last - 1][i] == goals[i]) --last;
    for (int t = 0; t <= last; ++t) paths[i].push_back(plan[t][i]);
  }
  auto cost = [&](const std::vector<int>& p) { return int64_t(p.size()) - 1; };
  CollisionTable CT(G.g.blocked.size());
  for (int i = 0; i < n; ++i) CT.enroll(i, paths[i]);
  RefineStats st;
  for (auto& p : paths) st.cost_before += cost(p);
  std::mt19937 rng(seed);
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  while (elapsed() < seconds) {
    std::shuffle(order.begin(), order.end(), rng);
    const int m = std::max(1, std::min(int(std::uniform_int_distribution<int>(1, 30)(rng)), n / 4));
    for (int k = 0; (k + 1) * m <= n && elapsed() < seconds; ++k) {
      ++st.iterations;
      int64_t old_cost = 0, new_cost = 0;
      int horizon = 0;
      for (auto& p : paths) horizon = std::max(horizon, int(p.size()));
      horizon = 2 * horizon + 20;
      for (int a = 0; a < m; ++a) {
        int i = order[k * m + a];
        old_cost += cost(paths[i]);
        CT.clear(i, paths[i]);
      }
      std::vector<std::vector<int>> np(m);
      bool ok = true;
      for (int a = 0; a < m; ++a) {
        int i = order[k * m + a];
        int bound = int(old_cost - new_cost);  // this agent's arrival may use what is left of the group's budget
        np[a] = st_astar(G, CT, dist[i], starts[i], goals[i], bound, horizon);
        if (np[a].empty()) {
          ok = false;
          for (int b = 0; b < a; ++b) CT.clear(order[k * m + b], np[b]);
          break;
        }
        new_cost += cost(np[a]);
        CT.enroll(i, np[a]);
      }
      if (ok && new_cost <= old_cost) {
        for (int a = 0; a < m; ++a) paths[order[k * m + a]] = np[a];
        ++st.accepted;
      } else {
        if (ok)
          for (int a = 0; a < m; ++a) CT.clear(order[k * m + a], np[a]);
        for (int a = 0; a < m; ++a) CT.enroll(order[k * m + a], paths[order[k * m + a]]);
      }
    }
  }
  for (auto& p : paths) st.cost_after += cost(p);
  if (stats) *stats = st;
  // paths -> configurations
  int Tn = 0;
  for (auto& p : paths) Tn = std::max(Tn, int(p.size()) - 1);
  std::vector<Config> out(Tn + 1, Config(n));
  for (int i = 0; i < n; ++i)
    for (int t = 0; t <= Tn; ++t) out[t][i] = paths[i][std::min(t, int(paths[i].size()) - 1)];
  return out;
}

}  // namespace irplan
