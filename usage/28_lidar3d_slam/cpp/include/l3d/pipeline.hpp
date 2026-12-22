// The SLAM pipeline: wires the front-end modules and the optional back end from a Params table.
//   preprocessor / odometry / deskewer / matcher / local_map / keyframe_policy : module names (strings)
//   pre.* odo.* desk.* match.* map.* kf.* : the options of each module      be.* : back-end options (backend=1)
#pragma once
#include <chrono>

#include "backend.hpp"

namespace l3d {
struct SweepInfo {
  double ms = 0, rms = 0;
  int n = 0;
  bool degenerate = false;
};

class SlamPipeline {
 public:
  std::vector<Mat4> poses, poses_opt;  // front-end pose of every sweep (start of sweep), and after the final solve
  std::vector<SweepInfo> info;
  std::unique_ptr<PoseGraphBackend> backend;
  int rejected = 0;

  explicit SlamPipeline(const Params& p) {
    pre_ = Registry<IPreprocessor>::get().build(p.gets("preprocessor", "voxel"), sub(p, "pre."));
    odom_ = Registry<IOdometry>::get().build(p.gets("odometry", "wheel"), sub(p, "odo."));
    desk_ = Registry<IDeskewer>::get().build(p.gets("deskewer", "motion"), sub(p, "desk."));
    matcher_ = Registry<IScanMatcher>::get().build(p.gets("matcher", "p2plane"), sub(p, "match."));
    lmap_ = Registry<ILocalMap>::get().build(p.gets("local_map", "window"), sub(p, "map."));
    policy_ = Registry<IKeyframePolicy>::get().build(p.gets("keyframe_policy", "dist_angle"), sub(p, "kf."));
    if (p.get("backend", 1) != 0) backend = std::make_unique<PoseGraphBackend>(sub(p, "be."));
    passes_ = (int)p.get("passes", 1);
    max_t_ = p.get("max_corr_t", 1.0);
    max_r_ = p.get("max_corr_r", 0.35);
  }

  Mat4 process(const Frame& f) {
    const auto t0 = std::chrono::steady_clock::now();
    Cloud pts;
    std::vector<double> frac;
    pre_->run(f, pts, frac);
    const bool first = poses.empty();
    Mat4 T;
    if (first) {  // gravity-aligned start: world z is up, yaw 0
      const Eigen::Vector2d g = f.gravity ? *f.gravity : Eigen::Vector2d::Zero();
      T = makeT(rpyMat(g(0), g(1), 0.0), Vec3::Zero());
    } else {
      T = T_ * prev_delta_;
    }
    Mat4 delta = odom_->delta(f);
    prev_delta_ = delta;
    Cloud body = desk_->run(pts, frac, delta);
    MatchOut out;
    bool matched = false, tried = false;
    if (!lmap_->empty()) {
      tried = true;
      const Mat4 T_pred = T;
      out = matcher_->match(body, T, lmap_->points(), lmap_->tree());
      if (out.ok && plausible(T_pred, out.T)) {
        T = out.T;
        matched = true;
      } else {
        out.ok = false;
        ++rejected;
      }
      for (int pass = 1; pass < passes_ && matched; ++pass) {  // re-deskew with the estimated motion, match again
        body = desk_->run(pts, frac, inv(T_) * T);
        MatchOut o2 = matcher_->match(body, T, lmap_->points(), lmap_->tree());
        if (o2.ok && plausible(T_pred, o2.T)) {
          T = o2.T;
          out = o2;
        } else {
          matched = false;
          out.ok = false;
        }
      }
    }
    Mat4 step = Mat4::Identity();
    if (!first) step = inv(T_) * T;
    if (tried && !out.ok) step = Mat4::Identity();  // lost the map: assume stopped rather than extrapolate
    odom_->feedback(f, step);
    T_ = T;
    Cloud world;
    world.reserve(body.size());
    for (const Vec3& q : body) world.push_back(apply(T, q));
    lmap_->insert(world, T);
    if (backend && policy_->want(T, have_kf_ ? &last_kf_T_ : nullptr)) {
      backend->add_keyframe(f.index, f.stamp, T, voxel_centroid(body, 0.4), f.gravity);
      last_kf_T_ = T;
      have_kf_ = true;
    }
    poses.push_back(T);
    SweepInfo si;
    si.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    si.rms = out.rms;
    si.n = out.n_eff;
    si.degenerate = out.degenerate;
    info.push_back(si);
    return T;
  }

  // The back end's final solve; every sweep's pose is re-expressed through its preceding keyframe's correction.
  void finalize() {
    poses_opt = poses;
    if (!backend || backend->kfs.empty()) return;
    backend->finalize();
    const auto& kfs = backend->kfs;
    for (size_t n = 0; n < poses.size(); ++n) {
      int k = 0;
      for (int a = 0; a < (int)kfs.size(); ++a)
        if (kfs[a].frame_index <= (int)n) k = a;
      poses_opt[n] = kfs[k].T_opt * inv(kfs[k].T_odom) * poses[n];
    }
  }
  Cloud map_points(bool optimized = true, double voxel = 0.2) const {
    Cloud all;
    if (!backend) return all;
    for (auto& k : backend->kfs)
      for (const Vec3& p : k.cloud) all.push_back(apply(optimized ? k.T_opt : k.T_odom, p));
    return voxel_centroid(all, voxel);
  }

 private:
  bool plausible(const Mat4& Tp, const Mat4& T) const {
    const Mat4 d = inv(Tp) * T;
    return trans(d).norm() < max_t_ && logSO3(rot(d)).norm() < max_r_;
  }
  std::unique_ptr<IPreprocessor> pre_;
  std::unique_ptr<IOdometry> odom_;
  std::unique_ptr<IDeskewer> desk_;
  std::unique_ptr<IScanMatcher> matcher_;
  std::unique_ptr<ILocalMap> lmap_;
  std::unique_ptr<IKeyframePolicy> policy_;
  Mat4 T_ = Mat4::Identity(), prev_delta_ = Mat4::Identity(), last_kf_T_ = Mat4::Identity();
  bool have_kf_ = false;
  int passes_ = 1;
  double max_t_ = 1.0, max_r_ = 0.35;
};
}  // namespace l3d
