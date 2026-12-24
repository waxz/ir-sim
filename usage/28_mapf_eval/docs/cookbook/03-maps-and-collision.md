# 3. Maps, distances, collision checking

*Level: beginner +. Needs: chapter 2. Code: [`code/ch03_maps.py`](code/ch03_maps.py); project:
[`cpp/include/irplan/grid.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/grid.hpp).*

## Two kinds of map

| | polygons (vector map) | occupancy grid (raster) |
|---|---|---|
| obstacle | list of polygons or circles | cell value: free, occupied, unknown |
| from sensors | hard | easy (a lidar scan marks cells) |
| collision test | geometry (exact) | look up cells (fast) |
| resolution | none | the cell size $\Delta$ |

Most mobile robots plan on grids. ir-sim supports both, and so does this book.

## One cell convention

A grid needs **one** rule for where a cell is. The rule used here and in [`grid.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/grid.hpp) is:

$$\text{cell }(i,j)\ \text{covers}\ [o_x+i\Delta,\ o_x+(i+1)\Delta)\times[o_y+j\Delta,\ o_y+(j+1)\Delta),\qquad
\text{its centre is at }o_x+(i+\tfrac12)\Delta .$$

A point $(x,y)$ is in cell $(\lfloor (x-o_x)/\Delta\rfloor,\ \lfloor (y-o_y)/\Delta\rfloor)$. A planner node *is* a
cell, and its position is the cell centre.

**What happens when two parts of a program disagree.** ir-sim's grid planners placed node $i$ at $o+i\Delta$, a
cell *corner*, and checked a one-cell square around it. The map stored cell $i$ from $o+i\Delta$. So every check
straddled four cells, and free cells next to a wall looked blocked. The demo builds a one-cell corridor: free for
cell-centred nodes, blocked for corner-placed squares. On MovingAI maps this made ir-sim's A\* fail 11 of 80
solvable queries (chapter 5, case 2 in chapter 21).

## Distance transforms

The **distance transform** gives, for every cell, the distance to the nearest occupied cell. With it, a disc of
radius $r$ at a cell centre is collision-free if that distance is at least $r$ (up to half a cell, below).

The exact Euclidean transform is computed in linear time by Felzenszwalb and Huttenlocher (2012). Squared distance
separates over the axes:

$$D^2(i,j)=\min_{k}\Big[(i-k)^2+\min_{l}\big((j-l)^2+f(k,l)\big)\Big],\qquad f=0\text{ on obstacles},\ \infty\text{ elsewhere}.$$

So two passes of a 1-D transform suffice: first along $y$, then along $x$. The 1-D transform is the lower envelope
of the parabolas $(q-k)^2+f(k)$, built from left to right with a stack. The parabolas from $v$ and $q$ intersect at

$$s=\frac{(f(q)+q^2)-(f(v)+v^2)}{2q-2v}.$$

The demo checks the transform against brute force and against `scipy.ndimage.distance_transform_edt` (error 0).

## Inflation and what it guarantees

**Clearance** of a cell centre is the distance from it to the nearest occupied *cell edge*. A lower bound is
$(D-\tfrac12)\Delta$, with $D$ the centre-to-centre distance in cells. The **configuration-space grid** blocks every
cell whose clearance is below $r$. A point robot on that grid is a disc robot on the real map.

A path is a sequence of straight segments, and segments pass through cells away from their centres. If a segment
crosses only free cells of the inflated grid, every point on it is within half a cell diagonal ($0.71\Delta$) of a free
cell centre. So:

$$\text{clearance along the segment}\ \ge\ r-0.71\,\Delta .$$

Plan with $r+m$, margin $m\ge0.71\Delta$, and the robot keeps $r$. The demo draws 400 random segments that are free
on a 0.05 m grid inflated by 0.3 m, and measures their true clearance on a raster eight times finer. The worst is
0.286 m, above the bound of 0.265 m.

## Line of sight on a grid

Is the straight segment from $a$ to $b$ free? Visit every cell it touches, in order. The Amanatides–Woo traversal
(1987) does this exactly. It steps to the next cell boundary along $x$ or $y$, whichever the segment reaches first,
using the parameters $t_{\max,x}$, $t_{\max,y}$ and the steps $t_{\Delta x}=\Delta/|d_x|$, $t_{\Delta y}=\Delta/|d_y|$.
One case needs care. When the segment passes *exactly* through a cell corner, it touches the two side cells too; a
robot cannot slip between two diagonal obstacles. Bresenham's line, made for drawing pixels, skips cells, and is
wrong for collision checking.

## Collision checks for other shapes

| robot / obstacle | test | cost |
|---|---|---|
| disc / grid | distance transform at the centre | O(1) |
| polygon / grid | cells under the footprint (rasterise), or several covering discs | O(footprint cells) |
| polygon / polygon | separating axis theorem (convex), GJK in general | O(edges) |
| moving body / anything | **swept volume**, or check at a spacing below the clearance | many checks |

A motion is safe only if the *whole* motion is safe. Checking at waypoints alone misses thin walls between them.

## Exercises
1. Derive the parabola intersection $s$ above.
2. Why is $(D-\tfrac12)\Delta$ a lower bound of the clearance and not the exact value? Find a configuration where it
   is off by the most.
3. Your grid is 0.1 m and the robot radius 0.25 m. Which margin do you plan with, and how much free space do you
   give up in a 1 m corridor?

## Mirror
| | |
|---|---|
| project code | [`grid.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/grid.hpp) (cell convention, `distance_cells`, `inflate`), `line_free` in [`astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp) |
| experiment | [`code/ch03_maps.py`](code/ch03_maps.py); C++ tests in [`cpp/tests/test_irplan.cpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/tests/test_irplan.cpp) (EDT against brute force, exact corner crossings) |
| what it taught us | the half-cell offset ([reproduction.md](../reports/reproduction.md)); the 0.71Δ bound, now part of the planner's interface ([cpp/README.md](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md)) |
