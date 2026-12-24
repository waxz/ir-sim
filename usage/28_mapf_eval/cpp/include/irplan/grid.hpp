// Occupancy grid with one cell convention for everything:
//   cell (i, j) covers [ox + i*res, ox + (i+1)*res) x [oy + j*res, oy + (j+1)*res), its centre is at (i+0.5)*res.
// Data are stored x-major: index = i * H + j, matching numpy arrays indexed [x, y] (ir-sim's grid layout).
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace irplan {

struct Grid {
  int W = 0, H = 0;           // cells along x and y
  double res = 1.0;           // metres per cell
  double ox = 0.0, oy = 0.0;  // world position of the corner of cell (0, 0)
  std::vector<uint8_t> blocked;

  Grid() = default;
  Grid(int w, int h, double r = 1.0, double x0 = 0.0, double y0 = 0.0)
      : W(w), H(h), res(r), ox(x0), oy(y0), blocked(static_cast<size_t>(w) * h, 0) {
    if (w <= 0 || h <= 0 || r <= 0) throw std::invalid_argument("grid size and resolution must be positive");
  }

  int idx(int i, int j) const { return i * H + j; }
  int xi(int id) const { return id / H; }
  int yj(int id) const { return id % H; }
  bool inside(int i, int j) const { return i >= 0 && j >= 0 && i < W && j < H; }
  bool free(int i, int j) const { return inside(i, j) && !blocked[idx(i, j)]; }

  // world -> cell (floor); returns false outside the map
  bool cell_of(double x, double y, int& i, int& j) const {
    i = static_cast<int>(std::floor((x - ox) / res));
    j = static_cast<int>(std::floor((y - oy) / res));
    return inside(i, j);
  }
  double cx(int i) const { return ox + (i + 0.5) * res; }
  double cy(int j) const { return oy + (j + 0.5) * res; }
};

namespace detail {
// 1-D squared Euclidean distance transform (Felzenszwalb and Huttenlocher 2012), f = 0 on sites, INF elsewhere.
inline void edt_1d(const double* f, int n, double* d, int* v, double* z) {
  const double INF = std::numeric_limits<double>::infinity();
  int k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (int q = 1; q < n; ++q) {
    if (f[q] == INF) continue;
    if (f[v[k]] == INF) {  // first finite site
      v[k] = q;
      continue;
    }
    double s;
    while (true) {
      s = ((f[q] + double(q) * q) - (f[v[k]] + double(v[k]) * v[k])) / (2.0 * q - 2.0 * v[k]);
      if (s <= z[k] && k > 0) {
        --k;
      } else {
        break;
      }
    }
    if (s <= z[k]) {  // k == 0 and q dominates
      v[k] = q;
      z[k + 1] = INF;
      continue;
    }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  if (f[v[0]] == INF) {
    for (int q = 0; q < n; ++q) d[q] = INF;
    return;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) ++k;
    d[q] = double(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}
}  // namespace detail

// Distance, in cells, from each cell centre to the nearest blocked cell centre (0 on blocked cells).
// The map border counts as blocked when border_blocked is true.
inline std::vector<double> distance_cells(const Grid& g, bool border_blocked = true) {
  const double INF = std::numeric_limits<double>::infinity();
  const int pad = border_blocked ? 1 : 0;
  const int W = g.W + 2 * pad, H = g.H + 2 * pad;
  std::vector<double> f(static_cast<size_t>(W) * H, INF);
  for (int i = 0; i < W; ++i)
    for (int j = 0; j < H; ++j) {
      int gi = i - pad, gj = j - pad;
      bool b = !g.inside(gi, gj) || g.blocked[g.idx(gi, gj)];
      if (b) f[static_cast<size_t>(i) * H + j] = 0.0;
    }
  const int n = std::max(W, H);
  std::vector<double> fin(n), dout(n), z(n + 1);
  std::vector<int> v(n);
  // along y (contiguous), then along x
  for (int i = 0; i < W; ++i) {
    double* col = &f[static_cast<size_t>(i) * H];
    for (int j = 0; j < H; ++j) fin[j] = col[j];
    detail::edt_1d(fin.data(), H, dout.data(), v.data(), z.data());
    for (int j = 0; j < H; ++j) col[j] = dout[j];
  }
  for (int j = 0; j < H; ++j) {
    for (int i = 0; i < W; ++i) fin[i] = f[static_cast<size_t>(i) * H + j];
    detail::edt_1d(fin.data(), W, dout.data(), v.data(), z.data());
    for (int i = 0; i < W; ++i) f[static_cast<size_t>(i) * H + j] = dout[i];
  }
  std::vector<double> out(static_cast<size_t>(g.W) * g.H);
  for (int i = 0; i < g.W; ++i)
    for (int j = 0; j < g.H; ++j) out[g.idx(i, j)] = std::sqrt(f[static_cast<size_t>(i + pad) * H + (j + pad)]);
  return out;
}

// Clearance (m) of each cell centre: distance to the nearest blocked cell's edge, lower bound (d - 0.5 cells).
inline std::vector<double> clearance(const Grid& g, bool border_blocked = true) {
  auto d = distance_cells(g, border_blocked);
  for (auto& x : d) x = std::max(0.0, x - 0.5) * g.res;
  return d;
}

// Configuration-space grid: a cell is blocked when its centre's clearance is below radius.
// A straight segment that only crosses free cells of this grid keeps at least radius - 0.71*res from obstacles,
// so callers add a margin of at least 0.71*res.
inline Grid inflate(const Grid& g, double radius, bool border_blocked = true) {
  Grid out = g;
  if (radius <= 0) return out;
  auto c = clearance(g, border_blocked);
  for (size_t k = 0; k < c.size(); ++k) out.blocked[k] = g.blocked[k] || c[k] < radius;
  return out;
}

}  // namespace irplan
