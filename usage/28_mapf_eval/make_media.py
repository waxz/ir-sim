"""Images, plots and animations of the planning results (written to media/).

python make_media.py single     # ir-sim maps: planned paths of every planner, and our robot executing its path
python make_media.py mapf       # 32 MovingAI maps + our warehouse: traffic image and animated plan (our planner)
python make_media.py warehouse  # our warehouse, 32 robots executed in ir-sim
python make_media.py plots      # quality and cost plots from results/
python make_media.py gallery    # media/README.md with everything
python make_media.py all

Colours: the validated reference palette of the dataviz guide (slots 1-3 for solver identity: blue = ours,
orange = reference LaCAM* + refiner, aqua = lacam3); one sequential blue for traffic density.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MEDIA = HERE / "docs" / "media"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cpp" / "build"))
DATA = os.environ.get(
    "MAPF_DATA",
    os.path.join(
        os.environ.get("PLANNING_BENCH", "/mnt/disk-1/dev/planning_bench"),
        "data",
        "mapf",
    ),
)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, OBST = "#191919", "#666666", "#e6e6e6", "#3a3a3a"
GRAY = "#9c9c9c"
TOP_MAPS = [
    "Berlin_1_256",
    "Boston_0_256",
    "brc202d",
    "Paris_1_256",
    "den312d",
    "den520d",
    "empty-16-16",
    "empty-32-32",
    "empty-48-48",
    "empty-8-8",
    "ht_chantry",
    "ht_mansion_n",
    "lak303d",
    "lt_gallowstemplar_n",
    "maze-128-128-10",
    "maze-128-128-2",
    "maze-32-32-2",
    "maze-32-32-4",
    "orz900d",
    "ost003d",
    "random-32-32-10",
    "random-32-32-20",
    "random-64-64-10",
    "random-64-64-20",
    "room-32-32-4",
    "room-64-64-16",
    "room-64-64-8",
    "w_woundedcoast",
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
    "warehouse-20-40-10-2-1",
    "warehouse-20-40-10-2-2",
]


def hex_rgb(h):
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )
    return plt


# ------------------------------------------------------------------ MAPF on MovingAI maps
def load_mapf(mp, n_max=1000):
    lines = Path(f"{DATA}/maps/{mp}.map").read_text().splitlines()
    H, W = int(lines[1].split()[1]), int(lines[2].split()[1])
    occ = ~np.array([[c in ".GS" for c in row[:W]] for row in lines[4 : 4 + H]]).T
    sc = (
        Path(f"{DATA}/scen/scen-random/{mp}-random-1.scen").read_text().splitlines()[1:]
    )
    sc = [line.split() for line in sc][:n_max]
    S = [(int(p[4]), int(p[5])) for p in sc]
    G = [(int(p[6]), int(p[7])) for p in sc]
    return occ, S, G


_FONT = None


def caption_font():
    """DejaVu Sans (shipped with matplotlib) at 11 px; PIL's bitmap default collapses spaces."""
    global _FONT
    if _FONT is None:
        from matplotlib import font_manager
        from PIL import ImageFont

        _FONT = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 11)
    return _FONT


def render_mapf_frame(occ, pos, at_goal, scale, label):
    """Pixel image: obstacles dark, agents blue (moving) or gray (at their goal), 2x2-cell agents for visibility."""
    from PIL import Image, ImageDraw

    W, H = occ.shape
    img = np.full((H, W, 3), 255, np.uint8)
    img[occ.T] = hex_rgb(OBST)
    big = max(W, H) >= 96
    for (x, y), g in zip(pos, at_goal, strict=True):
        c = hex_rgb(GRAY if g else BLUE)
        img[y, x] = c
        if big:  # make agents visible on large maps
            img[y, min(x + 1, W - 1)] = c
            img[min(y + 1, H - 1), x] = c
            img[min(y + 1, H - 1), min(x + 1, W - 1)] = c
    f = 400 / max(W, H)  # longest side about 400 px
    im = Image.fromarray(img).resize((round(W * f), round(H * f)), Image.NEAREST)
    canvas = Image.new("RGB", (max(im.width, 400), im.height + 32), (255, 255, 255))
    canvas.paste(im, (0, 32))
    draw = ImageDraw.Draw(canvas)
    font = caption_font()
    draw.text((4, 2), label, fill=hex_rgb(INK), font=font)
    draw.text(
        (4, 16),
        "blue: moving   gray: arrived at its goal   dark: obstacle",
        fill=hex_rgb(INK2),
        font=font,
    )
    return canvas


def mapf_media(maps, time_limit=10.0, mode="lacam_swap_lnssipp_sol", max_frames=120):
    import irplan
    from PIL import Image

    plt = plt_setup()
    out = MEDIA / "mapf"
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for mp in maps:
        if mp == "warehouse-case-study":
            from mapf_core import random_instance, warehouse

            occ = warehouse().T
            S, G = random_instance(occ, 32, 0)
            S = [tuple(map(int, c)) for c in S]
            G = [tuple(map(int, c)) for c in G]
        else:
            occ, S, G = load_mapf(mp)
        t0 = time.time()
        d = irplan.solve_mapf(occ.astype(np.uint8), S, G, time_limit, 0, mode)
        assert d["valid"] == "ok", (mp, d["valid"])
        plan = d["plan"]  # (T+1, n, 2)
        T, n = plan.shape[0] - 1, plan.shape[1]
        sol = d["sum_of_loss"] / d["sum_of_loss_lb"]
        W, H = occ.shape
        # --- traffic image: visits per cell over the whole plan, one sequential hue
        visits = np.zeros((W, H))
        for t in range(T + 1):
            np.add.at(visits, (plan[t, :, 0], plan[t, :, 1]), 1)
        fig, ax = plt.subplots(figsize=(4.2, 4.2 * H / W + 0.5))
        ax.imshow(
            np.where(occ.T, 1, np.nan),
            cmap="gray_r",
            vmin=0,
            vmax=1.4,
            interpolation="nearest",
        )
        v = np.ma.masked_where((visits.T == 0) | occ.T, np.log1p(visits.T))
        im = ax.imshow(v, cmap="Blues", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(
            f"{mp}: {n} agents, makespan {T}\nsum of loss / LB {sol:.3f}", loc="left"
        )
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("log(1 + agent-steps in cell)", color=INK2)
        cb.outline.set_visible(False)
        fig.tight_layout()
        fig.savefig(out / f"{mp}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        # --- animation: agents moving (blue) and at their goal (gray)
        target = 360
        k = max(1, round(target / max(W, H)))
        sx = sy = k
        if max(W, H) * k > 520:
            sx = sy = 1
        if max(W, H) < 96:
            sx = sy = max(2, target // max(W, H))
        stride = max(1, int(np.ceil((T + 1) / max_frames)))
        goals = np.array(G)
        frames = []
        for t in [*list(range(0, T + 1, stride)), T]:
            pos = plan[t]
            at_goal = np.all(pos == goals, axis=1)
            frames.append(
                render_mapf_frame(
                    occ,
                    pos,
                    at_goal,
                    (sx, sy),
                    f"{mp} | step {t} of {T} | arrived {at_goal.sum()} of {n}",
                )
            )
        pal = [frames[0].quantize(colors=16, method=Image.Quantize.MEDIANCUT)]
        q = [f.quantize(palette=pal[0], dither=Image.Dither.NONE) for f in frames]
        q[0].save(
            out / f"{mp}.gif",
            save_all=True,
            append_images=q[1:],
            duration=90,
            loop=0,
            optimize=True,
        )
        size_kb = (out / f"{mp}.gif").stat().st_size // 1024
        summary.append(
            {
                "map": mp,
                "agents": n,
                "makespan": T,
                "sol_lb": round(sol, 3),
                "seconds": round(d["seconds"], 1),
                "gif_kb": size_kb,
            }
        )
        print(
            f"{mp}: {n} agents, makespan {T}, SoL/LB {sol:.3f}, gif {size_kb} KB, {time.time() - t0:.0f} s",
            flush=True,
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ single robot on ir-sim maps
def single_media():
    from PIL import Image
    from single_bench import (
        PLANNERS,
        RASTER,
        clearance_raster,
        execute_traj,
        job,
        make_env,
        make_queries,
    )

    plt = plt_setup()
    out = MEDIA / "single"
    out.mkdir(parents=True, exist_ok=True)
    names = {
        "astar": "ir-sim A*",
        "jps": "ir-sim JPS",
        "rrt": "ir-sim RRT",
        "rrtstar": "ir-sim RRT*",
        "irrtstar": "ir-sim Informed RRT*",
        "prm": "ir-sim PRM",
        "cpp_m15": "ours (irplan, margin 0.15 m)",
    }
    style = {
        "astar": ("#b0b0b0", "--"),
        "jps": ("#b0b0b0", ":"),
        "rrt": ("#8a8a8a", "-."),
        "rrtstar": (ORANGE, "-"),
        "irrtstar": (AQUA, "-"),
        "prm": ("#6e6e6e", "--"),
        "cpp_m15": (BLUE, "-"),
    }
    for mp in ("warehouse", "perlin", "cave"):
        q = make_queries(mp, 1)[0]
        env, r = make_env(mp)
        D, (ox, oy) = clearance_raster(env.get_map(resolution=0.1))
        rows = {}
        for pl in [p for p in PLANNERS if p != "cpp"]:
            rows[pl] = job((mp, 0, q[0], q[1], pl, 0, False))
        ext = (ox, ox + D.shape[0] * RASTER, oy, oy + D.shape[1] * RASTER)
        fig, ax = plt.subplots(figsize=(6.4, 6.4 * D.shape[1] / D.shape[0] + 0.6))
        ax.imshow(
            (D <= 0).T,
            origin="lower",
            cmap="gray_r",
            vmin=0,
            vmax=1.4,
            extent=ext,
            interpolation="nearest",
        )
        xs = ox + (np.arange(D.shape[0]) + 0.5) * RASTER
        ys = oy + (np.arange(D.shape[1]) + 0.5) * RASTER
        ax.contour(xs, ys, D.T, [r], colors=[GRID], linewidths=0.8)
        for pl in [*[p for p in rows if p != "cpp_m15"], "cpp_m15"]:
            rr = rows[pl]
            if "path" not in rr:
                continue
            p = np.array(rr["path"])
            c, ls = style[pl]
            lab = (
                f"{names[pl]}: {rr['length']:.1f} m, clearance {rr['min_clear']:.2f} m"
            )
            ax.plot(
                p[:, 0],
                p[:, 1],
                color=c,
                ls=ls,
                lw=2.4 if pl == "cpp_m15" else 1.3,
                label=lab,
                zorder=5 if pl == "cpp_m15" else 3,
            )
        ax.plot(*q[0], "o", color=INK, ms=6)
        ax.plot(*q[1], "*", color=INK, ms=10)
        ax.set_title(
            f"{mp}: robot radius {r} m; light line = robot radius from obstacles",
            loc="left",
        )
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, -0.04), ncol=2)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(out / f"{mp}_paths.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        # animation of our robot executing its path in ir-sim
        path = np.array(rows["cpp_m15"]["path"])
        traj, contacts = execute_traj(env, path, r)
        env.end(0)
        stride = max(1, len(traj) // 90)
        frames = []
        for k in [*list(range(0, len(traj), stride)), len(traj) - 1]:
            fig, ax = plt.subplots(
                figsize=(4.6, 4.6 * D.shape[1] / D.shape[0] + 0.3), dpi=80
            )
            ax.imshow(
                (D <= 0).T,
                origin="lower",
                cmap="gray_r",
                vmin=0,
                vmax=1.4,
                extent=ext,
                interpolation="nearest",
            )
            ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=1, alpha=0.5)
            ax.plot(traj[: k + 1, 0], traj[: k + 1, 1], color=BLUE, lw=2)
            ax.add_patch(plt.Circle(traj[k], r, color=BLUE, zorder=5))
            ax.plot(*q[1], "*", color=INK, ms=9)
            ax.set_title(
                f"{mp}: ours executed in ir-sim, t={k * env.step_time:.1f} s, contacts {contacts}",
                loc="left",
                fontsize=8,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            fig.tight_layout()
            fig.canvas.draw()
            frames.append(
                Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3])
            )
            plt.close(fig)
        q8 = [f.quantize(colors=32, method=Image.Quantize.MEDIANCUT) for f in frames]
        q8[0].save(
            out / f"{mp}_ours.gif",
            save_all=True,
            append_images=q8[1:],
            duration=70,
            loop=0,
            optimize=True,
        )
        print(f"single {mp}: done, contacts {contacts}", flush=True)


# ------------------------------------------------------------------ warehouse, many robots in ir-sim
def warehouse_media():
    import irplan
    from mapf_core import random_instance
    from mapf_eval import RADIUS, irsim_grid, layout, make_env, run
    from PIL import Image

    plt = plt_setup()
    out = MEDIA / "warehouse"
    out.mkdir(parents=True, exist_ok=True)
    occ = layout()
    S, G = random_instance(occ, 32, 0)
    S = [tuple(map(int, c)) for c in S]
    G = [tuple(map(int, c)) for c in G]
    env = make_env(occ, S, G)
    occ_ir, (ox, oy), _ = irsim_grid(env)
    si = [(s[0] - ox, s[1] - oy) for s in S]
    gi = [(g[0] - ox, g[1] - oy) for g in G]
    d = irplan.solve_mapf(
        occ_ir.astype(np.uint8), si, gi, 10.0, 0, "lacam_swap_lnssipp"
    )
    assert d["valid"] == "ok"
    plans = [
        np.array(
            [
                [d["plan"][t, a, 0] + ox, d["plan"][t, a, 1] + oy]
                for t in range(d["plan"].shape[0])
            ],
            float,
        )
        for a in range(len(S))
    ]
    res = run(env, "lacam", plans)
    env.end(0)
    traj = res["traj"]
    Tn = min(len(t) for t in traj)
    stride = max(1, Tn // 110)
    frames = []
    for k in [*list(range(0, Tn, stride)), Tn - 1]:
        fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=80)
        ax.imshow(
            occ.T,
            origin="lower",
            cmap="gray_r",
            vmin=0,
            vmax=1.4,
            extent=(-0.5, occ.shape[0] - 0.5, -0.5, occ.shape[1] - 0.5),
            interpolation="nearest",
        )
        for a, tr in enumerate(traj):
            at_goal = np.linalg.norm(tr[k] - np.array(G[a])) < 0.2
            ax.add_patch(
                plt.Circle(tr[k], RADIUS, color=GRAY if at_goal else BLUE, zorder=5)
            )
            ax.plot(*G[a], "x", color=GRAY, ms=3)
        ax.set_title(
            f"32 robots in ir-sim, LaCAM + LNS plan, t={k * 0.1:.1f} s; "
            f"contacts {res['robot_contacts'] + res['obstacle_contacts']}",
            loc="left",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
        plt.close(fig)
    q8 = [f.quantize(colors=32, method=Image.Quantize.MEDIANCUT) for f in frames]
    q8[0].save(
        out / "warehouse_32_irsim.gif",
        save_all=True,
        append_images=q8[1:],
        duration=70,
        loop=0,
        optimize=True,
    )
    print(
        f"warehouse: sum of costs {d['sum_of_costs']}, arrived {res['arrived']}/32, contacts "
        f"{res['robot_contacts']} + {res['obstacle_contacts']}",
        flush=True,
    )


# ------------------------------------------------------------------ plots from results/
def plots():
    plt = plt_setup()
    out = MEDIA / "plots"
    out.mkdir(parents=True, exist_ok=True)
    rows = [
        json.loads(line)
        for line in (HERE / "results" / "mapf_cpp.jsonl").read_text().splitlines()
    ]
    top = {}
    for r in rows:
        if r["exp"] == "top" and r["solved"]:
            top.setdefault(r["map"], {})[r["solver"]] = (
                r["sum_of_loss"] / r["sum_of_loss_lb"]
            )
    series = [
        (
            "ours_lacam_swap_lnssipp_sol",
            "ours: LaCAM + swap + LNS (SIPP), 1 core",
            BLUE,
            "o",
        ),
        ("lacamstar_ref_lns", "reference LaCAM* + refiner, ~2 cores", ORANGE, "s"),
        ("lacam3", "lacam3 full, 4.6-7.5 cores", AQUA, "D"),
    ]
    maps = sorted(
        [m for m in top if all(s in top[m] for s, *_ in series)],
        key=lambda m: top[m]["lacam3"],
    )
    # 1. quality per map: dot plot, log scale
    fig, ax = plt.subplots(figsize=(7.2, 8.4))
    y = np.arange(len(maps))
    for k, (s, lab, c, mk) in enumerate(series):
        ax.scatter(
            [top[m][s] for m in maps],
            y + (k - 1) * 0.18,
            s=26,
            color=c,
            marker=mk,
            label=lab,
            zorder=3,
            edgecolors="white",
            linewidths=0.8,
        )
    ax.set_yticks(y, maps, fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks(
        [1, 1.25, 1.5, 2, 3, 4, 6], ["1.0", "1.25", "1.5", "2", "3", "4", "6"]
    )
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("sum of loss / lower bound (1.0 = the bound; lower is better)")
    ax.set_title(
        "Solution quality on 32 MovingAI maps (up to 1,000 agents, 30 s wall time)",
        loc="left",
    )
    ax.legend(loc="upper right", fontsize=7.5)
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "quality_per_map.png", dpi=120)
    plt.close(fig)
    # 2. per-map gap to lacam3 (single series, sorted)
    gaps = sorted(
        ((top[m][series[0][0]] / top[m]["lacam3"] - 1) * 100, m) for m in maps
    )
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    yy = np.arange(len(gaps))
    ax.barh(yy, [g for g, _ in gaps], color=BLUE, height=0.62)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(min(g for g, _ in gaps) - 5, max(g for g, _ in gaps) + 5)
    ax.set_yticks(yy, [m for _, m in gaps], fontsize=7.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for i, (g, _) in enumerate(gaps):
        if abs(g) > 10 or g < 0:
            ax.text(
                g + (0.6 if g >= 0 else -0.6),
                i,
                f"{g:+.1f}%" if abs(g) < 1 else f"{g:+.0f}%",
                va="center",
                ha="left" if g >= 0 else "right",
                fontsize=7,
                color=INK2,
            )
    ax.set_xlabel("ours vs lacam3 full, sum of loss (%); negative = ours better")
    med = np.median([g for g, _ in gaps])
    ax.set_title(
        f"Per-map gap to lacam3 (median {med:+.1f}%), ours on one core", loc="left"
    )
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "gap_per_map.png", dpi=120)
    plt.close(fig)
    # 3. computation cost: CPU-seconds in a 30 s run (measured), small multiples by instance
    cpu = [
        json.loads(line)
        for line in (HERE / "results" / "cpu_time.jsonl").read_text().splitlines()
    ]
    inst = list(dict.fromkeys(r["map"] for r in cpu))
    keys = [
        ("ours_lacam_swap_lnssipp_sol", BLUE, "ours"),
        ("lacamstar_ref_lns", ORANGE, "reference"),
        ("lacam3", AQUA, "lacam3"),
    ]
    fig, axs = plt.subplots(1, len(inst), figsize=(7.6, 2.8), sharey=True)
    for ax, m in zip(axs, inst, strict=True):
        vals = [
            next(r for r in cpu if r["map"] == m and r["solver"] == k)["cpu_s"]
            for k, _, _ in keys
        ]
        ax.bar(range(3), vals, color=[c for _, c, _ in keys], width=0.62)
        for i, v in enumerate(vals):
            ax.text(i, v + 4, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(range(3), [lab for *_, lab in keys], fontsize=7.5)
        ax.set_title(m, fontsize=8.5, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axs[0].set_ylabel("CPU-seconds in a 30 s run")
    fig.suptitle(
        "Computation cost at equal wall time (measured with /usr/bin/time)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
    )
    fig.tight_layout()
    fig.savefig(out / "cpu_cost.png", dpi=120)
    plt.close(fig)
    # 4. warehouse vs CP-SAT
    wl = (HERE / "results" / "warehouse_vs_cpsat_sipp.md").read_text().splitlines()
    pts = []
    for line in wl:
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 7 and c[0].isdigit():
            cp = int(c[3].split()[0])
            pts.append((int(c[0]), int(c[1]), int(c[4]) / cp, int(c[6]) / cp))
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    xs = np.arange(len(pts))
    ax.scatter(
        xs,
        [p[2] for p in pts],
        color=ORANGE,
        marker="s",
        s=26,
        label="LaCAM + swap, first solution",
        zorder=3,
    )
    ax.scatter(
        xs,
        [p[3] for p in pts],
        color=BLUE,
        s=30,
        label="+ LNS (SIPP), 10 s, 1 core",
        zorder=3,
    )
    ax.axhline(1, color=INK2, lw=0.8)
    ax.text(
        0.5, 1.07, "CP-SAT, 60 s, 8 workers = 1.0", fontsize=7.5, color=INK2, ha="left"
    )
    ax.set_xticks(xs, [f"{p[0]}r s{p[1]}" for p in pts], fontsize=7)
    ax.set_ylabel("sum of costs / CP-SAT")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(
        "Narrow-aisle warehouse, 16-48 robots: our plans against CP-SAT", loc="left"
    )
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "warehouse_vs_cpsat.png", dpi=120)
    plt.close(fig)
    print("plots done")


# ------------------------------------------------------------------ gallery page
def gallery():
    """media/README.md: every image and animation with its numbers."""
    lines = [
        "# Gallery",
        "",
        "Generated by [`make_media.py`](https://github.com/waxz/path-planner-dev/blob/main/make_media.py). Colours: blue = ours, orange = reference LaCAM* + refiner,",
        "aqua = lacam3 (slots 1-3 of the dataviz reference palette, validated for colour-vision deficiency as a set).",
        "",
        "## Results",
        "",
        "![quality per map](plots/quality_per_map.png)",
        "",
        "![gap per map](plots/gap_per_map.png)",
        "",
        "![CPU cost](plots/cpu_cost.png)",
        "",
        "![warehouse vs CP-SAT](plots/warehouse_vs_cpsat.png)",
        "",
        "## One robot on the ir-sim maps",
        "",
        "Planned paths of every planner (left) and our robot executing its path in ir-sim (right).",
        "",
    ]
    for mp in ("warehouse", "perlin", "cave"):
        lines += [
            f"### {mp}",
            "",
            (
                f'<img src="single/{mp}_paths.png" width="58%"> '
                f'<img src="single/{mp}_ours.gif" width="38%">'
            ),
            "",
        ]
    lines += [
        "## Many robots in ir-sim",
        "",
        "Our warehouse with 1 m aisles: 32 robots executing a LaCAM + LNS plan in the simulator.",
        "",
        "![warehouse 32 robots](warehouse/warehouse_32_irsim.gif)",
        "",
        "## Multi-agent plans on every benchmark map",
        "",
        "Our planner (LaCAM + swap + LNS with SIPP, sum-of-loss objective, 10 s, one core), scenario 1 of each map with",
        "its maximum agent count (up to 1,000). Left: traffic, the number of agent-steps per cell over the whole plan.",
        "Right: the plan as an animation (blue: moving, gray: arrived).",
        "",
    ]
    summ = json.loads((MEDIA / "mapf" / "summary.json").read_text())
    for r in summ:
        mp = r["map"]
        lines += [
            f"### {mp}",
            "",
            f"{r['agents']} agents, makespan {r['makespan']}, sum of loss / lower bound {r['sol_lb']:.3f}",
            "",
            f'<img src="mapf/{mp}.png" width="48%"> <img src="mapf/{mp}.gif" width="48%">',
            "",
        ]
    (MEDIA / "README.md").write_text("\n".join(lines) + "\n")
    print("gallery written:", len(summ), "maps")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("single", "all"):
        single_media()
    if what in ("warehouse", "all"):
        warehouse_media()
    if what in ("plots", "all"):
        plots()
    if what in ("mapf", "all"):
        mapf_media(sys.argv[2:] or [*TOP_MAPS, "warehouse-case-study"])
    if what in ("gallery", "all"):
        gallery()
