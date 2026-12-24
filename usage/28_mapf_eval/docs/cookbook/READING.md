# Reading list, and what was read

## Books
- S. M. LaValle, *Planning Algorithms*, Cambridge 2006 (free online). The reference for chapters 2, 6, 7, 19.
- H. Choset et al., *Principles of Robot Motion*, MIT Press 2005. Configuration space, roadmaps, potentials.
- J.-C. Latombe, *Robot Motion Planning*, Kluwer 1991. Classical complexity results.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge 2017. Kinematics, motion planning, control.
- S. Russell and P. Norvig, *Artificial Intelligence: A Modern Approach*. Search (chapter 4).

## Papers by chapter
| ch | papers |
|---|---|
| 3 | Felzenszwalb and Huttenlocher, "Distance transforms of sampled functions", Theory of Computing 2012. Amanatides and Woo, "A fast voxel traversal algorithm", Eurographics 1987 |
| 4 | Hart, Nilsson and Raphael 1968 (A\*). Pohl 1970 (weighted A\*). Likhachev, Gordon and Thrun 2003 (ARA\*). Sturtevant, "Benchmarks for grid-based pathfinding", IEEE TCIAIG 2012 |
| 5 | Harabor and Grastien 2011 (JPS). Nash et al. 2007 (Theta\*). Botea, Müller and Schaeffer 2004 (HPA\*). Koenig and Likhachev 2002 (D\* Lite) |
| 6 | Kavraki et al. 1996 (PRM). LaValle 1998 (RRT). Kuffner and LaValle 2000 (RRT-Connect). Karaman and Frazzoli, IJRR 2011 (RRT\*, PRM\*). Gammell et al. 2014 (Informed RRT\*), 2015 (BIT\*). Janson et al. 2015 (FMT\*) |
| 7 | Dubins 1957. Reeds and Shepp 1990. Shkel and Lumelsky 2001 (Dubins classification). Laumond et al. 1994. Dolgov et al. 2010 (Hybrid A\*). Pivtoraiko and Kelly 2009 (lattices). LaValle and Kuffner 2001 (kinodynamic) |
| 8 | Bobrow, Dubowsky and Gibson 1985; Pham 2018 (TOPP-RA). Ratliff et al. 2009 (CHOMP). Kalakrishnan et al. 2011 (STOMP). Schulman et al. 2014 (TrajOpt). Mellinger and Kumar 2011 (minimum snap). Marcucci et al. 2023 (graphs of convex sets) |
| 9 | Khatib 1986. Rimon and Koditschek 1992. Fox, Burgard and Thrun 1997 (DWA). van den Berg, Guy, Lin and Manocha 2011 (ORCA). Ames et al. 2017, 2019 (CBF) |
| 10 | Coulter 1992 (pure pursuit). Thrun et al. 2006 (Stanley). Kanayama et al. 1990 |
| 11 | Stern et al., "MAPF: definitions, variants, and benchmarks", SoCS 2019. Kornhauser, Miller and Spirakis 1984. Yu and LaValle 2013. Standley 2010. Wagner and Choset 2011 (M\*) |
| 12 | Erdmann and Lozano-Pérez 1987. Silver 2005 (cooperative A\*). Phillips and Likhachev 2011 (SIPP). Ma et al. 2019 (PBS) |
| 13 | Sharon et al. 2015 (CBS). Boyarski et al. 2015 (ICBS). Felner et al. 2018; Li et al. 2019 (CBSH2, symmetry). Barer et al. 2014 (ECBS). Li, Ruml and Koenig 2021 (EECBS). Sharon et al. 2013 (ICTS) |
| 14 | Yu and LaValle 2016 (ILP). Surynek et al. 2016 (MDD-SAT). Lam et al. 2019 (BCP) |
| 15 | Okumura et al., AIJ 2022 (PIBT). Okumura, AAAI 2023 (LaCAM); IJCAI 2023 (LaCAM\*); AAMAS 2024 (engineered LaCAM\*, lacam3). Li et al. 2021, 2022 (MAPF-LNS, LNS2) |
| 16 | Kuhn 1955. Ma et al. 2017 (MAPD). Hönig et al. 2018 (CBS-TA). Li et al. 2021 (RHCR). Choi, Brunet and How 2009 (CBBA) |
| 17 | Hönig et al., RA-L 2019 (ADG). Hönig et al. 2016 (MAPF-POST). Andreychuk et al. 2022 (CCBS). Atzmon et al. 2018 (k-robust). Berndt et al. 2020 (switchable ADG) |
| 18 | Yonetani et al. 2021 (Neural A\*). Qureshi et al. 2019 (MPNet). Sartoretti et al. 2019 (PRIMAL). Andreychuk et al. 2025 (MAPF-GPT). Huang et al. 2021, 2022 (learning in CBS and LNS) |
| 19 | Reif 1979. Schwartz and Sharir 1983. Canny 1988. Canny and Reif 1987. Hopcroft, Schwartz and Sharir 1984. Surynek 2010. Banfi, Basilico and Amigoni 2017 |
| survey | Where Paths Collide: a survey of classic and learning-based MAPF, arXiv 2505.19219 (2025) |

## Code read or run for this book

| project | commit or version | how used |
|---|---|---|
| ir-sim (`irsim/lib/path_planners`) | the fork in `/mnt/disk-1/dev/ir-sim` | read and benchmarked; the half-cell offset, the radius, corner cutting |
| lacam3 (Kei18/lacam3, MIT) | 1c3ecf8 | built and run; `pibt.cpp`, `planner.cpp`, `hnode.cpp`, `metrics.cpp` read for chapter 15 |
| MovingAI grid benchmark (DAO maps) | downloaded 2026-12-24 | optimal lengths reproduced |
| MovingAI MAPF benchmark | downloaded 2026-12-24 | maps and random scenarios |
| OR-Tools | 9.15 | CP-SAT and routing |
| NVIDIA cuOpt | 26.10.1 | routing |
| RVO2 (via pyrvo) | as installed | the leg normal of ORCA (chapter 9) |
