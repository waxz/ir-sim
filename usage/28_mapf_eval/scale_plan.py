"""Planning-only scaling: prioritized planning vs CP-SAT on the warehouse grid (same grid as mapf_eval)."""

import json
import sys
import time

from mapf_core import (
    conflicts,
    plan_cpsat,
    plan_prioritized,
    random_instance,
    soc,
    warehouse,
)

occ = warehouse().T
for n in [int(v) for v in sys.argv[1].split(",")]:
    for seed in range(3):
        s, g = random_instance(occ, n, seed)
        s = [tuple(map(int, c)) for c in s]
        g = [tuple(map(int, c)) for c in g]
        t = time.perf_counter()
        pp = plan_prioritized(occ, s, g)
        tp = time.perf_counter() - t
        cp, info = plan_cpsat(occ, s, g, time_limit=60.0)
        print(
            json.dumps(
                dict(
                    n=n,
                    seed=seed,
                    pp_ok=pp is not None,
                    pp_time=round(tp, 3),
                    pp_soc=soc(pp, g) if pp else None,
                    cp_ok=cp is not None,
                    cp_conf=conflicts(cp) if cp else None,
                    **{
                        f"cp_{k}": (round(v, 2) if isinstance(v, float) else v)
                        for k, v in info.items()
                    },
                )
            ),
            flush=True,
        )
