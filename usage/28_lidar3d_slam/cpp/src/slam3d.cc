// slam3d: run the modular 3-D lidar SLAM on a recorded sequence and score it against ground truth.
//   slam3d seq.l3s [--gt gt.txt] [--out poses.txt] [--out-opt poses_opt.txt] [--map map.xyz]
//          [--set key=value ...]   module names and options, e.g. --set odometry=constvel --set match.k=10
//          [--n frames] [--no-backend] [--list]
#include <cstring>
#include <iostream>

#include "l3d/evaluate.hpp"
#include "l3d/io.hpp"
#include "l3d/pipeline.hpp"

using namespace l3d;

int main(int argc, char** argv) {
  std::string seq, gt, out, out_opt, map_out;
  Params p;
  int nmax = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
      return argv[++i];
    };
    if (a == "--gt") gt = next();
    else if (a == "--out") out = next();
    else if (a == "--out-opt") out_opt = next();
    else if (a == "--map") map_out = next();
    else if (a == "--set") p.set(next());
    else if (a == "--n") nmax = std::stoi(next());
    else if (a == "--no-backend") p.num["backend"] = 0;
    else if (a == "--list") {
      auto show = [](const char* k, std::vector<std::string> v) {
        std::cout << k << ":";
        for (auto& s : v) std::cout << " " << s;
        std::cout << "\n";
      };
      show("preprocessor", Registry<IPreprocessor>::get().names());
      show("odometry", Registry<IOdometry>::get().names());
      show("deskewer", Registry<IDeskewer>::get().names());
      show("matcher", Registry<IScanMatcher>::get().names());
      show("local_map", Registry<ILocalMap>::get().names());
      show("keyframe_policy", Registry<IKeyframePolicy>::get().names());
      show("detector", Registry<IDetector>::get().names());
      show("verifier", Registry<IVerifier>::get().names());
      show("optimizer", Registry<IOptimizer>::get().names());
      return 0;
    } else seq = a;
  }
  if (seq.empty()) {
    std::cerr << "usage: slam3d seq.l3s [--gt gt.txt] [--out poses.txt] [--set key=value]... [--list]\n";
    return 2;
  }
  try {
    const auto frames = load_sequence(seq, nmax);
    SlamPipeline pipe(p);
    for (const auto& f : frames) pipe.process(f);
    pipe.finalize();
    double ms = 0;
    for (auto& s : pipe.info) ms += s.ms;
    std::cout << frames.size() << " sweeps, " << ms / frames.size() << " ms/sweep (front end), " << pipe.rejected << " rejected matches\n";
    if (!out.empty()) save_poses(out, pipe.poses);
    if (!out_opt.empty()) save_poses(out_opt, pipe.poses_opt);
    if (!map_out.empty()) {
      std::ofstream m(map_out);
      for (const Vec3& q : pipe.map_points(true, 0.15)) m << q.x() << " " << q.y() << " " << q.z() << "\n";
    }
    if (!gt.empty()) {
      auto g = load_poses(gt);
      const Ate a = evaluate(pipe.poses, g);
      std::printf("front end   : ATE first-pose %.1f cm, rigid %.1f cm, end drift %.1f cm\n", a.first * 100, a.rigid * 100, a.end * 100);
      if (pipe.backend) {
        const Ate b = evaluate(pipe.poses_opt, g);
        std::printf("with backend: ATE first-pose %.1f cm, rigid %.1f cm, end drift %.1f cm, %zu keyframes, %zu loop edges (%zu dropped)\n",
                    b.first * 100, b.rigid * 100, b.end * 100, pipe.backend->kfs.size(), pipe.backend->loops.size(), pipe.backend->dropped.size());
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
