// Python bindings: irplan.GridPlanner
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <memory>

#include "irplan/astar.hpp"
#include "irplan/grid.hpp"
#include "irplan/mapf.hpp"
#include "irplan/refine.hpp"

namespace py = pybind11;
using namespace irplan;

namespace {

Grid grid_from_numpy(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> occ, double res, double ox,
                     double oy) {
  if (occ.ndim() != 2) throw std::invalid_argument("occupancy must be a 2-D array indexed [x, y]");
  Grid g(static_cast<int>(occ.shape(0)), static_cast<int>(occ.shape(1)), res, ox, oy);
  auto a = occ.unchecked<2>();
  for (int i = 0; i < g.W; ++i)
    for (int j = 0; j < g.H; ++j) g.blocked[g.idx(i, j)] = a(i, j) != 0;
  return g;
}

py::array_t<uint8_t> grid_to_numpy(const Grid& g) {
  py::array_t<uint8_t> out({g.W, g.H});
  auto a = out.mutable_unchecked<2>();
  for (int i = 0; i < g.W; ++i)
    for (int j = 0; j < g.H; ++j) a(i, j) = g.blocked[g.idx(i, j)];
  return out;
}

class GridPlanner {
 public:
  // occupancy: [x, y] array, non-zero = blocked. radius + margin inflate the obstacles (configuration space).
  GridPlanner(py::array occupancy, double res, double ox, double oy, double radius, double margin, int connectivity,
              bool border_blocked)
      : raw_(grid_from_numpy(occupancy, res, ox, oy)),
        cspace_(inflate(raw_, radius + margin, border_blocked)),
        astar_(std::make_unique<AStar>(cspace_, connectivity)) {}

  // Plan between world points. Returns (N, 2) array of world points (empty if no path) and a stats dict.
  py::tuple plan(std::pair<double, double> start, std::pair<double, double> goal, bool smooth) {
    int si, sj, gi, gj;
    py::dict info;
    if (!cspace_.cell_of(start.first, start.second, si, sj) || !cspace_.cell_of(goal.first, goal.second, gi, gj)) {
      info["reason"] = "outside map";
      return py::make_tuple(py::array_t<double>(std::vector<py::ssize_t>{0, 2}), info);
    }
    PathResult r;
    {
      py::gil_scoped_release nogil;
      r = astar_->plan(si, sj, gi, gj);
    }
    info["expanded"] = r.stats.expanded;
    info["search_s"] = r.stats.seconds;
    info["found"] = r.found;
    if (!r.found) {
      info["reason"] = !cspace_.free(si, sj) ? "start blocked" : (!cspace_.free(gi, gj) ? "goal blocked" : "no path");
      return py::make_tuple(py::array_t<double>(std::vector<py::ssize_t>{0, 2}), info);
    }
    std::vector<std::pair<double, double>> pts;
    pts.reserve(r.cells.size() + 2);
    pts.push_back(start);
    for (size_t k = 1; k + 1 < r.cells.size(); ++k)
      pts.emplace_back(cspace_.cx(cspace_.xi(r.cells[k])), cspace_.cy(cspace_.yj(r.cells[k])));
    pts.push_back(goal);
    if (smooth) pts = shortcut(cspace_, pts);
    py::array_t<double> out({static_cast<py::ssize_t>(pts.size()), static_cast<py::ssize_t>(2)});
    auto a = out.mutable_unchecked<2>();
    for (size_t k = 0; k < pts.size(); ++k) {
      a(k, 0) = pts[k].first;
      a(k, 1) = pts[k].second;
    }
    info["grid_cost_cells"] = r.cost;
    return py::make_tuple(out, info);
  }

  // Cell-index query (MovingAI style): returns (cost in cells, list of (i, j)); cost -1 when no path.
  py::tuple plan_cells(int si, int sj, int gi, int gj) {
    PathResult r;
    {
      py::gil_scoped_release nogil;
      r = astar_->plan(si, sj, gi, gj);
    }
    py::list cells;
    for (int c : r.cells) cells.append(py::make_tuple(cspace_.xi(c), cspace_.yj(c)));
    return py::make_tuple(r.found ? r.cost : -1.0, cells, r.stats.expanded, r.stats.seconds);
  }

  py::array_t<uint8_t> cspace() const { return grid_to_numpy(cspace_); }
  py::array_t<double> clearance_map() const {
    auto c = clearance(raw_);
    py::array_t<double> out({raw_.W, raw_.H});
    auto a = out.mutable_unchecked<2>();
    for (int i = 0; i < raw_.W; ++i)
      for (int j = 0; j < raw_.H; ++j) a(i, j) = c[raw_.idx(i, j)];
    return out;
  }
  bool line_free_world(double x0, double y0, double x1, double y1) const { return line_free(cspace_, x0, y0, x1, y1); }

 private:
  Grid raw_, cspace_;
  std::unique_ptr<AStar> astar_;
};

// MAPF on a 4-connected grid. starts/goals: lists of (i, j) cells. Returns dict with plan (T+1, n, 2) cells.
py::dict solve_mapf(py::array occupancy, const std::vector<std::pair<int, int>>& starts,
                    const std::vector<std::pair<int, int>>& goals, double time_limit, int seed, const std::string& mode) {
  if (starts.size() != goals.size()) throw std::invalid_argument("starts and goals differ in length");
  Grid g = grid_from_numpy(occupancy, 1.0, 0.0, 0.0);
  Config S, T;
  for (auto [i, j] : starts) {
    if (!g.free(i, j)) throw std::invalid_argument("start cell blocked or outside");
    S.push_back(g.idx(i, j));
  }
  for (auto [i, j] : goals) {
    if (!g.free(i, j)) throw std::invalid_argument("goal cell blocked or outside");
    T.push_back(g.idx(i, j));
  }
  MapfGraph G(g);
  MapfResult r;
  std::string valid;
  {
    py::gil_scoped_release nogil;
    const bool swap = mode.find("swap") != std::string::npos;
  const auto mc = mode.find("mc");
  const int pibt_num = mc == std::string::npos ? 1 : std::max(1, std::atoi(mode.c_str() + mc + 2));
  LaCAM solver(G, S, T, seed, mode.rfind("lacamstar", 0) == 0, swap, pibt_num);
    r = solver.solve(time_limit, mode.rfind("pibt", 0) == 0);
    if (mode.find("lns") != std::string::npos && r.solved && r.seconds < time_limit) {
      auto t0 = std::chrono::steady_clock::now();
      r.plan = refine_lns(G, S, T, solver.distances(), std::move(r.plan), time_limit - r.seconds, seed, nullptr,
                          mode.find("lnssipp") != std::string::npos, mode.find("_sol") != std::string::npos);
      r.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      fill_metrics(r, T);
    }
    if (r.solved) valid = check_plan(G, S, T, r.plan);
  }
  py::dict d;
  d["solved"] = r.solved;
  d["valid"] = r.solved ? (valid.empty() ? std::string("ok") : valid) : std::string("n/a");
  d["sum_of_loss"] = r.sum_of_loss;
  d["sum_of_costs"] = r.sum_of_costs;
  d["sum_of_loss_lb"] = r.sum_of_loss_lb;
  d["makespan"] = r.makespan;
  d["makespan_lb"] = r.makespan_lb;
  d["seconds"] = r.seconds;
  d["reason"] = r.reason;
  d["first_solution_seconds"] = r.first_solution_seconds;
  d["optimal"] = r.optimal;
  py::array_t<int> plan({static_cast<py::ssize_t>(r.plan.size()), static_cast<py::ssize_t>(S.size()), static_cast<py::ssize_t>(2)});
  auto a = plan.mutable_unchecked<3>();
  for (size_t t = 0; t < r.plan.size(); ++t)
    for (size_t i = 0; i < S.size(); ++i) {
      a(t, i, 0) = g.xi(r.plan[t][i]);
      a(t, i, 1) = g.yj(r.plan[t][i]);
    }
  d["plan"] = plan;
  return d;
}

}  // namespace

PYBIND11_MODULE(irplan, m) {
  m.doc() = "C++ grid planner: configuration-space A* (no corner cutting) with line-of-sight shortcut";
  py::class_<GridPlanner>(m, "GridPlanner")
      .def(py::init<py::array, double, double, double, double, double, int, bool>(), py::arg("occupancy"),
           py::arg("res") = 1.0, py::arg("ox") = 0.0, py::arg("oy") = 0.0, py::arg("radius") = 0.0,
           py::arg("margin") = 0.0, py::arg("connectivity") = 8, py::arg("border_blocked") = true)
      .def("plan", &GridPlanner::plan, py::arg("start"), py::arg("goal"), py::arg("smooth") = true)
      .def("plan_cells", &GridPlanner::plan_cells)
      .def("cspace", &GridPlanner::cspace)
      .def("clearance", &GridPlanner::clearance_map)
      .def("line_free", &GridPlanner::line_free_world);
  m.def("solve_mapf", &solve_mapf, py::arg("occupancy"), py::arg("starts"), py::arg("goals"),
        py::arg("time_limit") = 10.0, py::arg("seed") = 0, py::arg("mode") = "lacam",
        "MAPF on a 4-connected grid (mode: lacam, lacamstar = anytime until time_limit, pibt); occupancy [x, y], cells (i, j)");
}
