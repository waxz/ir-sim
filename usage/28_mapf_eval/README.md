# path-planner-dev: collision-free planning from one robot to many

**Benchmark report and docs:** https://waxz.github.io/path-planner-dev/

A C++ planner with Python bindings, benchmarks against published results, and a beginner-to-PhD
[cookbook](docs/cookbook/README.md) that mirrors the experiments. Testbed: the [ir-sim](https://github.com/hanruihua/ir-sim)
robot simulator.

| part | what | where |
|---|---|---|
| single robot | grid A\* on an inflated map (exact distance transform), no corner cutting, line-of-sight shortcut | [`cpp/include/irplan/grid.hpp`](cpp/include/irplan/grid.hpp), [`astar.hpp`](cpp/include/irplan/astar.hpp) |
| many robots | PIBT (with swap), LaCAM / LaCAM\*, Monte-Carlo generation, LNS refinement with SIPP | [`mapf.hpp`](cpp/include/irplan/mapf.hpp), [`refine.hpp`](cpp/include/irplan/refine.hpp) |
| interfaces | CLI `irplan_mapf` (MovingAI files), Python module `irplan` | [`cpp/README.md`](cpp/README.md) |
| benchmarks | ir-sim maps with execution, MovingAI optima, the lacam3 paper, CP-SAT, OR-Tools/cuOpt allocation, simulator speed | scripts in this folder, results in [`results/`](results) |
| book | 23 chapters with self-checking demos | [`cookbook/`](docs/cookbook/README.md) |

## Gallery

32 robots in the ir-sim simulator, executing a plan from our planner in a warehouse with 1 m aisles (0 contacts):

![32 robots in ir-sim](docs/media/warehouse/warehouse_32_irsim.gif)

Multi-agent plans on benchmark maps (blue: moving, gray: arrived): 1,000 agents on Berlin_1_256, and a hard maze
where the last few agents queue through one corridor.

<img src="docs/media/mapf/Berlin_1_256.gif" width="48%"> <img src="docs/media/mapf/maze-32-32-4.gif" width="48%">

![quality per map](docs/media/plots/quality_per_map.png)

Every map, every plot, and the single-robot comparisons: **[media/README.md](docs/media/README.md)** (regenerate with
`python make_media.py all`).

## Results in one table

| benchmark | result | source |
|---|---|---|
| MovingAI grid optima (6 maps, 5,140 queries) | all reproduced (max error 7e-8), about 1 ms on 194 × 194 | [reproduction.md](docs/reports/reproduction.md) §1 |
| ir-sim maps, one robot (30 queries, executed) | best safe path on 30/30, 0 contacts with a 0.15 m margin | [single_robot.md](docs/reports/single_robot.md), [reproduction.md](docs/reports/reproduction.md) §3 |
| MAPF, 32 MovingAI maps, up to 1,000 agents, 30 s | 32/32 solved; sum of loss / LB 1.305 (lacam3 full: 1.266) on one core (lacam3: 4.6–7.5) | [gap_report.md](docs/reports/gap_report.md) |
| warehouse with 1 m aisles, 16–48 robots | 0.999 × CP-SAT's sum of costs in 10 s on one core (CP-SAT: 60 s, 8 workers) | [gap_report.md](docs/reports/gap_report.md) |
| where it stands, and the lessons | [cookbook chapter 23](docs/cookbook/23-progress-and-lessons.md) | |

## Setup

```sh
# Python 3.12 environment with the testbed and the tools used by the benchmarks
pip install ir-sim numpy scipy shapely matplotlib pyyaml ortools pyrvo pybind11

# C++ core, tests, CLI and Python module (CMake >= 3.16, C++17)
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$(which python) -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
make -C cpp/build -j && ./cpp/build/test_irplan

# cookbook demos (each checks its own claims)
python docs/cookbook/code/run_all.py
```

Benchmark data and the reference solver live outside the repository, in `$PLANNING_BENCH` (default
`/mnt/disk-1/dev/planning_bench`):

```sh
mkdir -p $PLANNING_BENCH/data/mapf $PLANNING_BENCH/data/movingai_grid $PLANNING_BENCH/ext
cd $PLANNING_BENCH/data/mapf && curl -LO https://movingai.com/benchmarks/mapf/mapf-map.zip \
  && curl -LO https://movingai.com/benchmarks/mapf/mapf-scen-random.zip \
  && unzip -q mapf-map.zip -d maps && unzip -q mapf-scen-random.zip -d scen
cd $PLANNING_BENCH/data/movingai_grid && curl -LO https://movingai.com/benchmarks/dao/dao-map.zip \
  && curl -LO https://movingai.com/benchmarks/dao/dao-scen.zip && unzip -q dao-map.zip -d maps && unzip -q dao-scen.zip -d scen
cd $PLANNING_BENCH/ext && git clone --recursive https://github.com/Kei18/lacam3.git \
  && cmake -S lacam3 -B lacam3/build -DCMAKE_BUILD_TYPE=Release && make -C lacam3/build -j
```

Scripts read `PLANNING_BENCH`, `MOVINGAI_GRID` and `MAPF_DATA` if set. Tested with Python 3.12, ir-sim 2.11, NumPy 2.3,
OR-Tools 9.15, GCC 16, CMake 4.5. cuOpt (only for `task_alloc.py cuopt`) needs an NVIDIA GPU: `pip install cuopt-cu13
--extra-index-url=https://pypi.nvidia.com`.

## Layout

| file | role |
|---|---|
| `mapf_core.py`, `mapf_eval.py` | Python MAPF baselines (prioritized planning, CP-SAT) and ir-sim execution |
| `single_bench.py`, `movingai_single.py`, `movingai_cpp.py` | single-robot benchmarks |
| `run_lacam3.py`, `mapf_bench_cpp.py`, `mapf_vs_lacam3.py`, `warehouse_vs_cpsat.py`, `scale_plan.py` | multi-robot benchmarks |
| `task_alloc.py`, `sim_speed.py` | task allocation (OR-Tools, cuOpt); simulator speed |
| `make_media.py`, `media/` | images, plots and animations of the results ([gallery](docs/media/README.md)) |
| `README.md` (below), `single_robot.md`, `reproduction.md`, `gap_report.md`, `sim_speed.md` | case files and reports |

## License

MIT, see [LICENSE](LICENSE).

