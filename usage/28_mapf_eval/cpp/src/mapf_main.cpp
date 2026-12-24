// irplan_mapf: run our LaCAM or PIBT on a MovingAI MAPF instance and print one JSON line.
//   irplan_mapf <map> <scen> <num_agents> <time_limit_s> [seed=0] [lacam|pibt]
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "irplan/mapf.hpp"
#include "irplan/refine.hpp"

using namespace irplan;

static Grid read_map(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open map " + path);
  std::string line, key;
  int H = 0, W = 0;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    ss >> key;
    if (key == "height") ss >> H;
    if (key == "width") ss >> W;
    if (key == "map") break;
  }
  Grid g(W, H);
  for (int y = 0; y < H && std::getline(f, line); ++y)
    for (int x = 0; x < W && x < int(line.size()); ++x) {
      char c = line[x];
      g.blocked[g.idx(x, y)] = !(c == '.' || c == 'G' || c == 'S');
    }
  return g;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "usage: irplan_mapf <map> <scen> <num_agents> <time_limit_s> [seed] [lacam|pibt]\n";
    return 2;
  }
  Grid g = read_map(argv[1]);
  const int N = std::stoi(argv[3]);
  const double tl = std::stod(argv[4]);
  const int seed = argc > 5 ? std::stoi(argv[5]) : 0;
  const std::string mode = argc > 6 ? argv[6] : "lacam";
  std::ifstream sf(argv[2]);
  std::string line;
  std::getline(sf, line);  // version
  Config S, T;
  while ((int)S.size() < N && std::getline(sf, line)) {
    std::istringstream ss(line);
    std::string bucket, mapname;
    int w, h, sx, sy, gx, gy;
    ss >> bucket >> mapname >> w >> h >> sx >> sy >> gx >> gy;
    S.push_back(g.idx(sx, sy));
    T.push_back(g.idx(gx, gy));
  }
  MapfGraph G(g);
  const bool swap = mode.find("swap") != std::string::npos;
  const auto mc = mode.find("mc");
  const int pibt_num = mc == std::string::npos ? 1 : std::max(1, std::atoi(mode.c_str() + mc + 2));
  LaCAM solver(G, S, T, seed, mode.rfind("lacamstar", 0) == 0, swap, pibt_num);
  MapfResult r = solver.solve(tl, mode.rfind("pibt", 0) == 0);
  RefineStats rs;
  const bool lns = mode.find("lns") != std::string::npos;
  if (lns && r.solved && r.seconds < tl) {
    auto t0 = std::chrono::steady_clock::now();
    r.plan = refine_lns(G, S, T, solver.distances(), std::move(r.plan), tl - r.seconds, seed, &rs,
                        mode.find("lnssipp") != std::string::npos, mode.find("_sol") != std::string::npos);
    r.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fill_metrics(r, T);
  }
  std::string valid = r.solved ? check_plan(G, S, T, r.plan) : "n/a";
  std::cout << "{\"solver\": \"irplan_" << mode << "\", \"agents\": " << S.size() << ", \"solved\": " << (r.solved ? 1 : 0)
            << ", \"valid\": \"" << (valid.empty() ? "ok" : valid) << "\", \"sum_of_loss\": " << r.sum_of_loss
            << ", \"sum_of_costs\": " << r.sum_of_costs << ", \"sum_of_loss_lb\": " << r.sum_of_loss_lb << ", \"makespan\": " << r.makespan
            << ", \"makespan_lb\": " << r.makespan_lb << ", \"seconds\": " << r.seconds
            << ", \"high_nodes\": " << r.high_nodes << ", \"low_nodes\": " << r.low_nodes
            << ", \"pibt_calls\": " << r.pibt_calls << ", \"first_solution_seconds\": " << r.first_solution_seconds << ", \"optimal\": " << (r.optimal ? 1 : 0) << ", \"lns_iterations\": " << rs.iterations << ", \"lns_accepted\": " << rs.accepted << ", \"reason\": \"" << r.reason << "\"}" << std::endl;
  return 0;
}
