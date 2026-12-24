// Multi-agent path finding on a 4-connected grid (MovingAI MAPF benchmark rules: vertex and swap conflicts
// forbidden, agents stay at their goals after arrival).
//   PIBT  : priority inheritance with backtracking, one-step configuration generator (Okumura et al. 2022)
//   LaCAM : lazy constraints addition search over configurations, PIBT as generator (Okumura, AAAI 2023)
// Written from the papers' descriptions; vanilla LaCAM (no anytime refinement, no LaCAM* rewiring).
#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <deque>
#include <memory>
#include <random>
#include <stack>
#include <unordered_map>
#include <vector>

#include "irplan/grid.hpp"

namespace irplan {

using Config = std::vector<int>;  // vertex (cell index) per agent

struct ConfigHash {
  size_t operator()(const Config& c) const {
    size_t h = c.size();
    for (int v : c) h ^= std::hash<int>()(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct MapfGraph {
  const Grid& g;
  std::vector<std::vector<int>> nbr;  // 4-connected free neighbours of each free cell
  explicit MapfGraph(const Grid& grid) : g(grid), nbr(grid.blocked.size()) {
    static const int DX[4] = {1, -1, 0, 0}, DY[4] = {0, 0, 1, -1};
    for (int i = 0; i < g.W; ++i)
      for (int j = 0; j < g.H; ++j) {
        if (!g.free(i, j)) continue;
        for (int k = 0; k < 4; ++k)
          if (g.free(i + DX[k], j + DY[k])) nbr[g.idx(i, j)].push_back(g.idx(i + DX[k], j + DY[k]));
      }
  }
  std::vector<int> bfs(int src) const {
    std::vector<int> d(g.blocked.size(), INT32_MAX);
    std::deque<int> q{src};
    d[src] = 0;
    while (!q.empty()) {
      int u = q.front();
      q.pop_front();
      for (int v : nbr[u])
        if (d[v] == INT32_MAX) {
          d[v] = d[u] + 1;
          q.push_back(v);
        }
    }
    return d;
  }
};

struct MapfResult {
  bool solved = false;
  std::vector<Config> plan;  // plan[t][i]
  // sum_of_loss: lacam3's definition, steps where an agent is not resting at its goal (waits at the goal before
  //              leaving it again are free). sum_of_costs: steps until each agent's final arrival (stricter).
  int64_t sum_of_loss = 0, sum_of_costs = 0, sum_of_loss_lb = 0, makespan = 0, makespan_lb = 0;
  double seconds = 0.0;
  int64_t high_nodes = 0, low_nodes = 0, pibt_calls = 0;
  double first_solution_seconds = -1.0;
  int64_t first_solution_cost = -1;
  bool optimal = false;  // anytime search exhausted: no better plan exists (for the edge cost used)
  std::string reason;
};

// Validity check of a plan (independent of the solver).
inline std::string check_plan(const MapfGraph& G, const Config& starts, const Config& goals,
                              const std::vector<Config>& plan) {
  if (plan.empty()) return "empty plan";
  const size_t n = starts.size();
  if (plan.front() != starts) return "plan does not start at starts";
  if (plan.back() != goals) return "plan does not end at goals";
  for (size_t t = 0; t < plan.size(); ++t) {
    if (plan[t].size() != n) return "wrong config size";
    std::unordered_map<int, int> at;
    for (size_t i = 0; i < n; ++i) {
      if (!at.emplace(plan[t][i], int(i)).second) return "vertex conflict at t=" + std::to_string(t);
      if (t > 0) {
        int u = plan[t - 1][i], v = plan[t][i];
        if (u != v && std::find(G.nbr[u].begin(), G.nbr[u].end(), v) == G.nbr[u].end())
          return "invalid move at t=" + std::to_string(t);
      }
    }
    if (t > 0) {
      std::unordered_map<int, int> prev;
      for (size_t i = 0; i < n; ++i) prev[plan[t - 1][i]] = int(i);
      for (size_t i = 0; i < n; ++i) {
        auto it = prev.find(plan[t][i]);
        if (it != prev.end() && size_t(it->second) != i && plan[t][it->second] == plan[t - 1][i])
          return "swap conflict at t=" + std::to_string(t);
      }
    }
  }
  return "";
}

// makespan, sum of costs (until final arrival) and sum of loss (lacam3's definition) of r.plan
inline void fill_metrics(MapfResult& r, const Config& goals) {
  r.makespan = int64_t(r.plan.size()) - 1;
  r.sum_of_costs = r.sum_of_loss = 0;
  for (size_t i = 0; i < goals.size(); ++i) {
    int64_t last = r.makespan;
    while (last > 0 && r.plan[last - 1][i] == goals[i]) --last;
    r.sum_of_costs += last;
    for (int64_t t = 1; t <= r.makespan; ++t)
      r.sum_of_loss += (r.plan[t - 1][i] != goals[i] || r.plan[t][i] != goals[i]);
  }
}

class LaCAM {
 public:
  LaCAM(const MapfGraph& G, Config starts, Config goals, int seed = 0, bool anytime = false, bool swap = false,
        int pibt_num = 1)
      : G_(G), S_(std::move(starts)), T_(std::move(goals)), n_(S_.size()), rng_(seed), anytime_(anytime), swap_(swap),
        pibt_num_(std::max(1, pibt_num)) {
    dist_.reserve(n_);
    for (int i = 0; i < n_; ++i) dist_.push_back(G_.bfs(T_[i]));
    const size_t V = G_.g.blocked.size();
    occ_now_.assign(V, -1);
    occ_next_.assign(V, -1);
  }

  // run_pibt_only: plain PIBT rollout (no search) for comparison
  MapfResult solve(double time_limit_s, bool pibt_only = false) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    MapfResult r;
    for (int i = 0; i < n_; ++i) {
      int d = dist_[i][S_[i]];
      if (d == INT32_MAX) {
        r.reason = "goal unreachable";
        return r;
      }
      r.sum_of_loss_lb += d;
      r.makespan_lb = std::max<int64_t>(r.makespan_lb, d);
    }
    std::vector<Config> plan;
    if (pibt_only)
      plan = pibt_rollout(time_limit_s, elapsed, r);
    else
      plan = search(time_limit_s, elapsed, r);
    r.seconds = elapsed();
    if (plan.empty()) {
      if (r.reason.empty()) r.reason = "time limit";
      return r;
    }
    r.solved = true;
    r.plan = std::move(plan);
    fill_metrics(r, T_);
    return r;
  }

  const std::vector<std::vector<int>>& distances() const { return dist_; }

 private:
  // ------------------------------------------------------------------ PIBT
  // Q_from: current config; Q_to: next config, entries may be pre-set (constraints), -1 = free to choose.
  bool pibt_step(const Config& Q_from, Config& Q_to, const std::vector<int>& order, bool reject_on_fail = true) {
    for (int i = 0; i < n_; ++i) occ_now_[Q_from[i]] = i;
    bool ok = true;
    // constrained agents first: check their fixed moves for vertex and swap conflicts
    for (int i = 0; i < n_ && ok; ++i) {
      if (Q_to[i] < 0) continue;
      int v = Q_to[i];
      if (occ_next_[v] != -1) ok = false;  // vertex conflict between constraints
      int k = occ_now_[v];
      if (ok && k != -1 && k != i && Q_to[k] == Q_from[i]) ok = false;  // swap between constraints
      if (ok) occ_next_[v] = i;
    }
    for (int idx = 0; idx < n_ && ok; ++idx) {
      int i = order[idx];
      if (Q_to[i] < 0 && !funcPIBT(i, Q_from, Q_to) && reject_on_fail) ok = false;  // as in the reference: top-level failure rejects
    }
    for (int i = 0; i < n_; ++i) {
      occ_now_[Q_from[i]] = -1;
      if (Q_to[i] >= 0) occ_next_[Q_to[i]] = -1;
    }
    if (!ok) return false;
    // validate: every agent assigned, no vertex conflict, no swap
    for (int i = 0; i < n_; ++i) {
      if (Q_to[i] < 0 || occ_next_[Q_to[i]] != -1) {
        ok = false;
        break;
      }
      occ_next_[Q_to[i]] = i;
      occ_now_[Q_from[i]] = i;
    }
    if (ok)
      for (int i = 0; i < n_; ++i) {
        int k = occ_now_[Q_to[i]];
        if (k != -1 && k != i && Q_to[k] == Q_from[i]) {
          ok = false;
          break;
        }
      }
    for (int i = 0; i < n_; ++i) {
      if (Q_to[i] >= 0) occ_next_[Q_to[i]] = -1;
      occ_now_[Q_from[i]] = -1;
    }
    return ok;
  }

  bool funcPIBT(int i, const Config& Q_from, Config& Q_to) {
    ++pibt_calls_;
    const int u = Q_from[i];
    cand_.clear();
    cand_.push_back(u);
    for (int v : G_.nbr[u]) cand_.push_back(v);
    std::shuffle(cand_.begin(), cand_.end(), rng_);  // random tie-breaking
    const auto& D = dist_[i];
    // closer to the goal first, random tie-breaking (shuffled above, stable sort)
    std::stable_sort(cand_.begin(), cand_.end(), [&](int a, int b) { return D[a] < D[b]; });
    std::vector<int> C(cand_);  // cand_ is reused by recursive calls
    // swap operation (LaCAM*, IJCAI 2023; as in lacam3's pibt.cpp): if i and the agent in its way must pass each
    // other in a corridor-like region, reverse i's preferences and pull that agent into i's vertex
    int swap_agent = -1;
    if (swap_) {
      swap_agent = swap_required_and_possible(i, Q_from, Q_to, C[0]);
      if (swap_agent != -1) std::reverse(C.begin(), C.end());
    }
    for (size_t idx = 0; idx < C.size(); ++idx) {
      int v = C[idx];
      if (occ_next_[v] != -1) continue;
      int k = occ_now_[v];
      if (k != -1 && Q_to[k] == u) continue;  // k would swap with i
      Q_to[i] = v;
      occ_next_[v] = i;
      if (k != -1 && k != i && Q_to[k] < 0) {
        if (!funcPIBT(k, Q_from, Q_to)) continue;  // occupancy of v stays with i; try the next candidate
      }
      if (swap_ && idx == 0 && swap_agent != -1 && Q_to[swap_agent] < 0 && occ_next_[u] == -1) {
        occ_next_[u] = swap_agent;  // pull the swap agent into i's vertex
        Q_to[swap_agent] = u;
      }
      return true;
    }
    // stay; occ_next_[u] may have been taken above only by i itself
    Q_to[i] = u;
    occ_next_[u] = i;
    return false;
  }

  int degree_free(int v, int pusher_v, int& other) const {
    // neighbours of v that an agent could step aside to: not the pusher's vertex, not a dead end holding an agent at
    // its own goal
    int n = int(G_.nbr[v].size());
    for (int w : G_.nbr[v]) {
      int a = occ_now_[w];
      if (w == pusher_v || (G_.nbr[w].size() == 1 && a != -1 && T_[a] == w))
        --n;
      else
        other = w;
    }
    return n;
  }

  bool swap_required(int pusher, int puller, int v_pusher, int v_puller) const {
    const auto& Dp = dist_[pusher];
    int tmp = -1;
    while (Dp[v_puller] < Dp[v_pusher]) {
      int n = degree_free(v_puller, v_pusher, tmp);
      if (n >= 2) return false;  // the pair can pass each other at v_puller
      if (n <= 0) break;
      v_pusher = v_puller;
      v_puller = tmp;
    }
    const auto& Dq = dist_[puller];
    return Dq[v_pusher] < Dq[v_puller] && (Dp[v_pusher] == 0 || Dp[v_puller] < Dp[v_pusher]);
  }

  bool swap_possible(int v_pusher_origin, int v_puller_origin) const {
    int v_pusher = v_pusher_origin, v_puller = v_puller_origin, tmp = -1;
    while (v_puller != v_pusher_origin) {  // simulate pulling
      int n = degree_free(v_puller, v_pusher, tmp);
      if (n >= 2) return true;  // room to swap
      if (n <= 0) return false;
      v_pusher = v_puller;
      v_puller = tmp;
    }
    return false;
  }

  int swap_required_and_possible(int i, const Config& Q_from, const Config& Q_to, int best) const {
    int j = occ_now_[best];
    if (j != -1 && j != i && Q_to[j] < 0 && swap_required(i, j, Q_from[i], Q_from[j]) &&
        swap_possible(Q_from[j], Q_from[i]))
      return j;
    if (best != Q_from[i]) {  // clear operation (cf. push and swap)
      for (int w : G_.nbr[Q_from[i]]) {
        int k = occ_now_[w];
        if (k != -1 && best != Q_from[k] && swap_required(k, i, Q_from[i], best) && swap_possible(best, Q_from[i]))
          return k;
      }
    }
    return -1;
  }

  // agents sorted by priority: not at goal first, larger elapsed time first, then distance to goal
  std::vector<int> make_order(const std::vector<double>& prio) const {
    std::vector<int> o(n_);
    for (int i = 0; i < n_; ++i) o[i] = i;
    std::sort(o.begin(), o.end(), [&](int a, int b) { return prio[a] > prio[b]; });
    return o;
  }
  void update_prio(const Config& Q, std::vector<double>& prio) const {
    for (int i = 0; i < n_; ++i) {
      if (Q[i] != T_[i])
        prio[i] += 1.0;
      else
        prio[i] -= std::floor(prio[i]);
    }
  }
  std::vector<double> init_prio() const {
    std::vector<double> p(n_);
    for (int i = 0; i < n_; ++i) p[i] = double(dist_[i][S_[i]]) / 10000.0;  // as in the reference implementation
    return p;
  }

  template <class F>
  std::vector<Config> pibt_rollout(double tl, F elapsed, MapfResult& r) {
    std::vector<Config> plan{S_};
    auto prio = init_prio();
    while (elapsed() < tl) {
      if (plan.back() == T_) {
        r.pibt_calls = pibt_calls_;
        return plan;
      }
      Config Q_to(n_, -1);
      if (!pibt_step(plan.back(), Q_to, make_order(prio), false)) {
        r.reason = "invalid PIBT step";
        r.pibt_calls = pibt_calls_;
        return {};
      }
      plan.push_back(Q_to);
      update_prio(Q_to, prio);
    }
    r.pibt_calls = pibt_calls_;
    return {};
  }

  // ------------------------------------------------------------------ LaCAM
  struct Low {
    Low* parent;
    int who, where, depth;
  };
  struct High {
    Config Q;
    High* parent;
    std::vector<double> prio;
    std::vector<int> order;
    std::deque<Low*> tree;
    int64_t g = 0, h = 0, f = 0;  // g: cost from start (edge cost below), h: sum of distances to goals
    std::vector<High*> nbr;       // explored transitions, used by rewiring
  };

  // edge cost between consecutive configurations: agents that are not resting at their goal
  int64_t edge_cost(const Config& A, const Config& B) const {
    int64_t c = 0;
    for (int i = 0; i < n_; ++i) c += (A[i] != T_[i] || B[i] != T_[i]);
    return c;
  }
  int64_t heuristic(const Config& Q) const {
    int64_t h = 0;
    for (int i = 0; i < n_; ++i) h += dist_[i][Q[i]];
    return h;
  }
  static void link(High* a, High* b) {
    if (std::find(a->nbr.begin(), a->nbr.end(), b) == a->nbr.end()) a->nbr.push_back(b);
  }

  // LaCAM search. Always rewires the explored graph on revisits (Dijkstra update of g and parent), as the
  // reference implementation does; anytime_ keeps searching after the first solution (LaCAM*) until the time limit.
  template <class F>
  std::vector<Config> search(double tl, F elapsed, MapfResult& r) {
    std::vector<std::unique_ptr<High>> highs;
    std::vector<std::unique_ptr<Low>> lows;
    std::unordered_map<Config, High*, ConfigHash> explored;
    High* goal = nullptr;
    auto new_low = [&](Low* p, int who, int where) {
      lows.push_back(std::make_unique<Low>(Low{p, who, where, p ? p->depth + 1 : 0}));
      return lows.back().get();
    };
    auto new_high = [&](const Config& Q, High* parent) {
      auto h = std::make_unique<High>();
      h->Q = Q;
      h->parent = parent;
      h->prio = parent ? parent->prio : init_prio();
      if (parent) update_prio(Q, h->prio);
      h->order = make_order(h->prio);
      h->tree.push_back(new_low(nullptr, -1, -1));
      h->g = parent ? parent->g + edge_cost(parent->Q, Q) : 0;
      h->h = heuristic(Q);
      h->f = h->g + h->h;
      High* raw = h.get();
      if (parent) {
        link(raw, parent);
        link(parent, raw);
      }
      highs.push_back(std::move(h));
      explored[Q] = raw;
      return raw;
    };
    std::vector<High*> open{new_high(S_, nullptr)};
    auto rewire = [&](High* from, High* to) {
      link(from, to);
      std::deque<High*> q{from};
      while (!q.empty()) {
        High* a = q.front();
        q.pop_front();
        for (High* b : a->nbr) {
          int64_t gv = a->g + edge_cost(a->Q, b->Q);
          if (gv < b->g) {
            b->g = gv;
            b->f = b->g + b->h;
            b->parent = a;
            q.push_back(b);
            if (goal && b->f < goal->f) open.push_back(b);
          }
        }
      }
    };
    Config Q_to(n_), Q_try(n_);
    int64_t iter = 0;
    while (!open.empty()) {
      if ((++iter & 255) == 0 && elapsed() > tl) break;
      High* N = open.back();
      if (goal && N->f >= goal->f) {  // cannot improve the incumbent
        open.pop_back();
        continue;
      }
      if (!goal && N->Q == T_) {
        goal = N;
        r.first_solution_seconds = elapsed();
        r.first_solution_cost = goal->g;
        if (!anytime_) break;
        continue;
      }
      if (N->tree.empty()) {
        open.pop_back();
        continue;
      }
      Low* C = N->tree.front();
      N->tree.pop_front();
      if (C->depth < n_) {  // lazily add successors of this constraint node
        int i = N->order[C->depth];
        int u = N->Q[i];
        cand_.clear();
        cand_.push_back(u);
        for (int v : G_.nbr[u]) cand_.push_back(v);
        std::shuffle(cand_.begin(), cand_.end(), rng_);
        for (int v : cand_) N->tree.push_back(new_low(C, i, v));
      }
      // Monte-Carlo configuration generation (lacam3's pibt-num): several PIBT runs with different random
      // tie-breaks under the same constraints; keep the one with the lowest edge cost + sum of distances
      bool found = false;
      int64_t best_f = INT64_MAX;
      for (int k = 0; k < pibt_num_; ++k) {
        std::fill(Q_try.begin(), Q_try.end(), -1);
        for (Low* c = C; c && c->who >= 0; c = c->parent) Q_try[c->who] = c->where;
        if (!pibt_step(N->Q, Q_try, N->order)) continue;
        int64_t f = pibt_num_ > 1 ? edge_cost(N->Q, Q_try) + heuristic(Q_try) : 0;
        if (!found || f < best_f) {
          best_f = f;
          Q_to = Q_try;
          found = true;
        }
      }
      if (!found) continue;
      auto it = explored.find(Q_to);
      if (it != explored.end()) {
        rewire(N, it->second);
        open.push_back(it->second);  // revisit (keeps the search complete)
        continue;
      }
      open.push_back(new_high(Q_to, N));
    }
    r.high_nodes = int64_t(highs.size());
    r.low_nodes = int64_t(lows.size());
    r.pibt_calls = pibt_calls_;
    r.optimal = goal && open.empty();
    std::vector<Config> plan;
    if (goal) {
      for (High* h = goal; h; h = h->parent) plan.push_back(h->Q);
      std::reverse(plan.begin(), plan.end());
    } else if (open.empty()) {
      r.reason = "no solution (search exhausted)";
    }
    return plan;
  }

  const MapfGraph& G_;
  Config S_, T_;
  int n_;
  std::mt19937 rng_;
  bool anytime_ = false;
  bool swap_ = false;  // PIBT swap operation
  int pibt_num_ = 1;   // Monte-Carlo configuration generation: PIBT runs per successor
  std::vector<std::vector<int>> dist_;
  std::vector<int> occ_now_, occ_next_, cand_;
  int64_t pibt_calls_ = 0;
};

}  // namespace irplan
