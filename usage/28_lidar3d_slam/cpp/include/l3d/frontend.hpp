// Front-end modules: preprocess, odometry, deskew, local map, point-to-plane
// ICP, keyframe policy.
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>

#include "interfaces.hpp"

namespace l3d {

inline uint64_t voxel_key(const Vec3 &p, double size) {
  const int64_t off = 1 << 20;
  const auto k = [&](double v) {
    return (uint64_t)((int64_t)std::floor(v / size) + off) & 0x1FFFFF;
  };
  return (k(p.x()) << 42) | (k(p.y()) << 21) | k(p.z());
}
// One point per voxel (the first one), order preserved.
inline std::vector<int> voxel_first(const Cloud &pts, double size) {
  std::unordered_set<uint64_t> seen;
  std::vector<int> keep;
  for (int i = 0; i < (int)pts.size(); ++i)
    if (seen.insert(voxel_key(pts[i], size)).second)
      keep.push_back(i);
  return keep;
}
// Voxel centroids, ordered by key (deterministic).
inline Cloud voxel_centroid(const Cloud &pts, double size) {
  std::unordered_map<uint64_t, std::pair<Vec3, int>> m;
  m.reserve(pts.size());
  for (const auto &p : pts) {
    auto &e = m[voxel_key(p, size)];
    if (e.second == 0)
      e.first.setZero();
    e.first += p;
    ++e.second;
  }
  std::vector<std::pair<uint64_t, Vec3>> v;
  v.reserve(m.size());
  for (auto &kv : m)
    v.emplace_back(kv.first, kv.second.first / kv.second.second);
  std::sort(v.begin(), v.end(),
            [](auto &a, auto &b) { return a.first < b.first; });
  Cloud out;
  out.reserve(v.size());
  for (auto &kv : v)
    out.push_back(kv.second);
  return out;
}

struct VoxelPreprocessor : IPreprocessor {
  double voxel, rmin, rmax;
  explicit VoxelPreprocessor(const Params &p)
      : voxel(p.get("voxel", 0.3)), rmin(p.get("rmin", 0.8)),
        rmax(p.get("rmax", 25.0)) {}
  void run(const Frame &f, Cloud &pts,
           std::vector<double> &frac) const override {
    Cloud c;
    std::vector<double> fr;
    for (size_t i = 0; i < f.points.size(); ++i) {
      const double r = f.points[i].norm();
      if (r > rmin && r < rmax) {
        c.push_back(f.points[i]);
        fr.push_back(f.frac[i]);
      }
    }
    pts.clear();
    frac.clear();
    for (int i : voxel_first(c, voxel)) {
      pts.push_back(c[i]);
      frac.push_back(fr[i]);
    }
  }
};
L3D_REGISTER(IPreprocessor, "voxel", VoxelPreprocessor);

struct WheelOdometry : IOdometry {
  Mat4 last = Mat4::Identity();
  explicit WheelOdometry(const Params &) {}
  Mat4 delta(const Frame &f) override { return f.odom ? *f.odom : last; }
  void feedback(const Frame &, const Mat4 &s) override { last = s; }
};
L3D_REGISTER(IOdometry, "wheel", WheelOdometry);

struct ConstantVelocity : IOdometry { // no odometry: the previous interval's
                                      // estimated motion repeats
  Mat4 last = Mat4::Identity();
  explicit ConstantVelocity(const Params &) {}
  Mat4 delta(const Frame &) override { return last; }
  void feedback(const Frame &, const Mat4 &s) override { last = s; }
};
L3D_REGISTER(IOdometry, "constvel", ConstantVelocity);

struct NoOdometry : IOdometry {
  explicit NoOdometry(const Params &) {}
  Mat4 delta(const Frame &) override { return Mat4::Identity(); }
};
L3D_REGISTER(IOdometry, "none", NoOdometry);

struct NoDeskew : IDeskewer {
  explicit NoDeskew(const Params &) {}
  Cloud run(const Cloud &pts, const std::vector<double> &,
            const Mat4 &) const override {
    return pts;
  }
};
L3D_REGISTER(IDeskewer, "none", NoDeskew);

// Each point is moved by the fraction of the sweep motion elapsed when it was
// fired; a static sweep is untouched.
struct MotionDeskew : IDeskewer {
  double st, sr;
  explicit MotionDeskew(const Params &p)
      : st(p.get("static_trans", 1e-4)), sr(p.get("static_rot", 1e-5)) {}
  Cloud run(const Cloud &pts, const std::vector<double> &frac,
            const Mat4 &D) const override {
    const Vec3 w = logSO3(rot(D));
    if (trans(D).norm() < st && w.norm() < sr)
      return pts;
    const Vec3 t = trans(D);
    Cloud out(pts.size());
    for (size_t i = 0; i < pts.size(); ++i)
      out[i] = expSO3(frac[i] * w) * pts[i] + frac[i] * t;
    return out;
  }
};
L3D_REGISTER(IDeskewer, "motion", MotionDeskew);

// The last n_scans inserted sweeps, voxel merged, with a k-d tree rebuilt on
// each insertion. A sweep is inserted only after the robot moved min_dist or
// turned min_angle since the previous insertion.
struct WindowMap : ILocalMap {
  size_t n;
  double voxel, min_dist, min_angle, radius;
  std::deque<Cloud> clouds;
  Cloud pts;
  KdTree kd;
  bool have_last = false, built = false;
  Mat4 last_T = Mat4::Identity();
  explicit WindowMap(const Params &p)
      : n((size_t)p.get("n_scans", 30)), voxel(p.get("voxel", 0.2)),
        min_dist(p.get("min_dist", 0.3)),
        min_angle(p.get("min_angle_deg", 5.0) * M_PI / 180.0),
        radius(p.get("radius", 35.0)) {}
  bool empty() const override { return !built; }
  const Cloud &points() const override { return pts; }
  const KdTree &tree() const override { return kd; }
  bool insert(const Cloud &world, const Mat4 &T) override {
    if (have_last && (trans(T) - trans(last_T)).norm() <= min_dist &&
        rotAngle(inv(last_T) * T) <= min_angle)
      return false;
    clouds.push_back(world);
    if (clouds.size() > n)
      clouds.pop_front();
    last_T = T;
    have_last = true;
    Cloud all;
    for (auto &c : clouds)
      for (auto &p : c)
        if ((p - trans(T)).norm() < radius)
          all.push_back(p);
    pts = voxel_centroid(all, voxel);
    kd.build(&pts);
    built = true;
    return true;
  }
};
L3D_REGISTER(ILocalMap, "window", WindowMap);
// WindowMap owns `pts`; kd holds a pointer to it, so it must not be copied or
// moved after construction.

struct DistAngle
    : IKeyframePolicy { // a keyframe every `dist` metres or `angle_deg` degrees
  double dist, angle;
  explicit DistAngle(const Params &p)
      : dist(p.get("dist", 1.0)),
        angle(p.get("angle_deg", 15.0) * M_PI / 180.0) {}
  bool want(const Mat4 &T, const Mat4 *last) const override {
    if (!last)
      return true;
    return (trans(T) - trans(*last)).norm() > dist ||
           rotAngle(inv(*last) * T) > angle;
  }
};
L3D_REGISTER(IKeyframePolicy, "dist_angle", DistAngle);

// Point-to-plane ICP against the map: planes fitted on the k nearest map
// points, Gauss-Newton on SE(3) with a left perturbation (Jacobian row [p x n,
// n]) and Huber weights; the maximum correspondence distance shrinks over the
// iterations; with degen_remap the translation update is projected onto the
// observable directions.
struct PointToPlaneICP : IScanMatcher {
  int k, max_iter, min_matches;
  std::vector<double> schedule;
  double planarity, huber, degen_ratio, neigh_radius;
  bool degen_remap;
  double reassoc_t, reassoc_r; // neighbours and planes are searched again after
                               // the pose moved this far (or a new stage)
  explicit PointToPlaneICP(const Params &p)
      : k((int)p.get("k", 8)), max_iter((int)p.get("max_iter", 15)),
        min_matches((int)p.get("min_matches", 40)),
        schedule({p.get("d0", 1.0), p.get("d1", 0.6), p.get("d2", 0.4)}),
        planarity(p.get("planarity", 0.1)), huber(p.get("huber", 0.1)),
        degen_ratio(p.get("degen_ratio", 0.02)),
        neigh_radius(p.get("neigh_radius", 1.0)),
        degen_remap(p.get("degen_remap", 1) != 0),
        reassoc_t(p.get("reassoc_t", 0.03)),
        reassoc_r(p.get("reassoc_r", 0.005)) {
    if (p.num.count("d3"))
      schedule.push_back(p.get("d3", 0.5));
  }
  static bool weak(const Mat6 &H, double ratio) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(
        H.bottomRightCorner<3, 3>());
    return es.eigenvalues()(0) < ratio * es.eigenvalues()(2);
  }
  MatchOut match(const Cloud &pts, const Mat4 &T0, const Cloud &map,
                 const KdTree &tree) const override {
    MatchOut out;
    Mat4 T = T0;
    out.T = T0;
    Mat6 H = Mat6::Zero();
    std::vector<Eigen::Matrix<double, 6, 1>> rows;
    std::vector<double> res;
    double rms = 0, med = 0;
    int it = 0;
    const int np = (int)pts.size();
    std::vector<char> good(np, 0);
    std::vector<Vec3> pc(np),
        pn(np); // plane (centroid, normal) of each point's neighbours, kept
                // between iterations
    Mat4 T_assoc = T0;
    double prev_dmax = -1;
    for (; it < max_iter; ++it) {
      const double dmax = schedule[std::min<size_t>(
          it * schedule.size() / max_iter, schedule.size() - 1)];
      const double reach2 = std::pow(std::max(dmax, neigh_radius), 2);
      // neighbours and plane fits depend on the pose only through which map
      // points are near: they are redone when the gate changes or the pose
      // moved by more than reassoc_*, otherwise the residuals use the kept
      // planes
      const Mat4 dT = inv(T_assoc) * T;
      const bool research = it == 0 || dmax != prev_dmax ||
                            trans(dT).norm() > reassoc_t ||
                            rotAngle(dT) > reassoc_r;
      std::vector<Vec6> Jv(np);
      std::vector<double> rv(np);
      if (research) {
        T_assoc = T;
        prev_dmax = dmax;
#pragma omp parallel
        {
          std::vector<int> idx(k);
          std::vector<double> d2(k);
#pragma omp for schedule(static)
          for (int a = 0; a < np; ++a) {
            good[a] = 0;
            const Vec3 pw = apply(T, pts[a]);
            if (tree.knn(pw, k, reach2, idx.data(), d2.data()) < k ||
                d2[0] >= dmax * dmax)
              continue;
            Vec3 c = Vec3::Zero();
            for (int b = 0; b < k; ++b)
              c += map[idx[b]];
            c /= k;
            Mat3 cov = Mat3::Zero();
            for (int b = 0; b < k; ++b) {
              const Vec3 d = map[idx[b]] - c;
              cov += d * d.transpose();
            }
            cov /= k;
            Eigen::SelfAdjointEigenSolver<Mat3> es(cov);
            const auto &w = es.eigenvalues();
            if (!(w(0) < planarity * w(1)))
              continue;
            pn[a] = es.eigenvectors().col(0);
            pc[a] = c;
            good[a] = 1;
          }
        }
      }
#pragma omp parallel for schedule(static)
      for (int a = 0; a < np; ++a)
        if (good[a]) {
          const Vec3 pw = apply(T, pts[a]);
          Jv[a] << pw.cross(pn[a]), pn[a];
          rv[a] = pn[a].dot(pw - pc[a]);
        }
      rows.clear();
      res.clear();
      for (int a = 0; a < np; ++a)
        if (good[a]) {
          rows.push_back(Jv[a]);
          res.push_back(rv[a]);
        }
      if ((int)rows.size() < min_matches) {
        out.iters = it;
        return out;
      }
      H.setZero();
      Vec6 g = Vec6::Zero();
      double s2 = 0;
      std::vector<double> ar(res.size());
      for (size_t a = 0; a < res.size(); ++a) {
        const double ra = std::abs(res[a]);
        const double wt = ra < huber ? 1.0 : huber / std::max(ra, 1e-9);
        H += wt * rows[a] * rows[a].transpose();
        g += wt * res[a] * rows[a];
        s2 += res[a] * res[a];
        ar[a] = ra;
      }
      rms = std::sqrt(s2 / res.size());
      std::nth_element(ar.begin(), ar.begin() + ar.size() / 2, ar.end());
      med = ar[ar.size() / 2];
      Vec6 delta = -(H + 1e-6 * Mat6::Identity()).ldlt().solve(g);
      if (!delta.allFinite()) {
        out.iters = it;
        return out;
      }
      if (weak(H, degen_ratio) && degen_remap) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(
            H.bottomRightCorner<3, 3>());
        Vec3 keep = Vec3::Zero();
        for (int a = 0; a < 3; ++a)
          if (es.eigenvalues()(a) > degen_ratio * es.eigenvalues()(2))
            keep += es.eigenvectors().col(a) *
                    es.eigenvectors().col(a).dot(delta.tail<3>());
        delta.tail<3>() = keep;
      }
      delta.head<3>() =
          delta.head<3>().cwiseMax(-0.1).cwiseMin(0.1); // trust region
      delta.tail<3>() = delta.tail<3>().cwiseMax(-0.5).cwiseMin(0.5);
      T = perturb(T, delta);
      if (delta.head<3>().norm() < 1e-5 && delta.tail<3>().norm() < 1e-4) {
        ++it;
        break;
      }
    }
    out.T = T;
    out.ok = true;
    out.rms = rms;
    out.med = med;
    out.n_eff = (int)res.size();
    out.iters = it;
    out.H = H;
    out.degenerate = weak(H, degen_ratio);
    return out;
  }
};
L3D_REGISTER(IScanMatcher, "p2plane", PointToPlaneICP);
} // namespace l3d
