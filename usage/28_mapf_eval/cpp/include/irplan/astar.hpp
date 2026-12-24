// Grid A* (4- or 8-connected, octile costs, no corner cutting) and line-of-sight path shortcut.
// The search object keeps its buffers between queries; a generation counter resets them in O(1).
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>

#include "irplan/grid.hpp"

namespace irplan {

struct SearchStats {
  int64_t expanded = 0;
  double seconds = 0.0;
};

struct PathResult {
  bool found = false;
  double cost = 0.0;           // in cells (1 per straight move, sqrt(2) per diagonal)
  std::vector<int> cells;      // start .. goal, cell indices
  SearchStats stats;
};

class AStar {
 public:
  explicit AStar(const Grid& g, int connectivity = 8) : g_(g), conn_(connectivity) {
    if (conn_ != 4 && conn_ != 8) throw std::invalid_argument("connectivity must be 4 or 8");
    const size_t n = g_.blocked.size();
    gcost_.assign(n, 0.0);
    parent_.assign(n, -1);
    seen_.assign(n, 0);
    closed_.assign(n, 0);
  }

  const Grid& grid() const { return g_; }

  PathResult plan(int si, int sj, int gi, int gj) {
    auto t0 = std::chrono::steady_clock::now();
    PathResult r;
    if (!g_.free(si, sj) || !g_.free(gi, gj)) return finish(r, t0);
    if (++gen_ == 0) {  // wrapped: clear stamps
      std::fill(seen_.begin(), seen_.end(), 0);
      std::fill(closed_.begin(), closed_.end(), 0);
      gen_ = 1;
    }
    const int s = g_.idx(si, sj), goal = g_.idx(gi, gj);
    struct Item {
      double f, g;
      int id;
    };
    auto cmp = [](const Item& a, const Item& b) { return a.f > b.f || (a.f == b.f && a.g < b.g); };
    std::priority_queue<Item, std::vector<Item>, decltype(cmp)> open(cmp);
    touch(s, 0.0, -1);
    open.push({h(si, sj, gi, gj), 0.0, s});
    static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static const int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
    const double SQ2 = std::sqrt(2.0);
    while (!open.empty()) {
      Item it = open.top();
      open.pop();
      if (closed_[it.id] == gen_) continue;
      if (it.g > gcost_[it.id]) continue;  // stale
      closed_[it.id] = gen_;
      ++r.stats.expanded;
      if (it.id == goal) {
        r.found = true;
        r.cost = it.g;
        for (int c = goal; c != -1; c = parent_[c]) r.cells.push_back(c);
        std::reverse(r.cells.begin(), r.cells.end());
        return finish(r, t0);
      }
      const int x = g_.xi(it.id), y = g_.yj(it.id);
      for (int k = 0; k < conn_; ++k) {
        const int nx = x + DX[k], ny = y + DY[k];
        if (!g_.free(nx, ny)) continue;
        const bool diag = k >= 4;
        if (diag && (!g_.free(x + DX[k], y) || !g_.free(x, y + DY[k]))) continue;  // no corner cutting
        const int nid = g_.idx(nx, ny);
        if (closed_[nid] == gen_) continue;
        const double ng = it.g + (diag ? SQ2 : 1.0);
        if (seen_[nid] != gen_ || ng < gcost_[nid]) {
          touch(nid, ng, it.id);
          open.push({ng + h(nx, ny, gi, gj), ng, nid});
        }
      }
    }
    return finish(r, t0);
  }

 private:
  double h(int x, int y, int gx, int gy) const {
    const double dx = std::abs(x - gx), dy = std::abs(y - gy);
    if (conn_ == 4) return dx + dy;
    return (std::sqrt(2.0) - 1.0) * std::min(dx, dy) + std::max(dx, dy);
  }
  void touch(int id, double gv, int par) {
    seen_[id] = gen_;
    gcost_[id] = gv;
    parent_[id] = par;
  }
  static PathResult& finish(PathResult& r, std::chrono::steady_clock::time_point t0) {
    r.stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
  }

  const Grid& g_;
  int conn_;
  std::vector<double> gcost_;
  std::vector<int> parent_;
  std::vector<uint32_t> seen_, closed_;
  uint32_t gen_ = 0;
};

// True when the segment between two world points crosses only free cells (every cell the segment touches,
// including both cells at an exact corner crossing).
inline bool line_free(const Grid& g, double x0, double y0, double x1, double y1) {
  // Amanatides-Woo traversal in cell units
  double ax = (x0 - g.ox) / g.res, ay = (y0 - g.oy) / g.res;
  double bx = (x1 - g.ox) / g.res, by = (y1 - g.oy) / g.res;
  int i = static_cast<int>(std::floor(ax)), j = static_cast<int>(std::floor(ay));
  const int ie = static_cast<int>(std::floor(bx)), je = static_cast<int>(std::floor(by));
  if (!g.free(i, j)) return false;
  const double dx = bx - ax, dy = by - ay;
  const int sx = dx > 0 ? 1 : (dx < 0 ? -1 : 0), sy = dy > 0 ? 1 : (dy < 0 ? -1 : 0);
  const double INF = std::numeric_limits<double>::infinity();
  double tdx = sx ? std::abs(1.0 / dx) : INF, tdy = sy ? std::abs(1.0 / dy) : INF;
  double tmx = sx > 0 ? (std::floor(ax) + 1 - ax) * tdx : (sx < 0 ? (ax - std::floor(ax)) * tdx : INF);
  double tmy = sy > 0 ? (std::floor(ay) + 1 - ay) * tdy : (sy < 0 ? (ay - std::floor(ay)) * tdy : INF);
  int guard = std::abs(ie - i) + std::abs(je - j) + 2;
  while ((i != ie || j != je) && guard-- > 0) {
    if (std::abs(tmx - tmy) < 1e-12) {  // passes exactly through a corner: both side cells must be free
      if (!g.free(i + sx, j) || !g.free(i, j + sy)) return false;
      i += sx;
      j += sy;
      tmx += tdx;
      tmy += tdy;
    } else if (tmx < tmy) {
      i += sx;
      tmx += tdx;
    } else {
      j += sy;
      tmy += tdy;
    }
    if (!g.free(i, j)) return false;
  }
  return true;
}

// Greedy line-of-sight shortcut over a polyline of world points: from each kept point, jump to the farthest
// later point that is visible.
inline std::vector<std::pair<double, double>> shortcut(const Grid& g, const std::vector<std::pair<double, double>>& p) {
  if (p.size() <= 2) return p;
  std::vector<std::pair<double, double>> out{p.front()};
  size_t a = 0;
  while (a + 1 < p.size()) {
    size_t b = p.size() - 1;
    while (b > a + 1 && !line_free(g, p[a].first, p[a].second, p[b].first, p[b].second)) --b;
    out.push_back(p[b]);
    a = b;
  }
  return out;
}

}  // namespace irplan
