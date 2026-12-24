"""Run every self-contained demo of the planning cookbook; each one checks its own claims (exit code 1 on failure)."""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMOS = [
    "ch02_models",
    "ch03_maps",
    "ch04_search",
    "ch06_sampling",
    "ch08_smoothing",
    "ch09_reactive",
    "ch11_mapf_basics",
    "ch12_pp",
    "ch13_cbs",
    "ch15_pibt_lacam",
    "ch16_assignment",
    "ch17_execution",
]

bad = []
for d in DEMOS:
    t = time.time()
    r = subprocess.run([sys.executable, str(HERE / f"{d}.py")], cwd=HERE)
    print(
        f"[{d}: {'ok' if r.returncode == 0 else 'FAILED'}, {time.time() - t:.0f} s]\n"
    )
    if r.returncode:
        bad.append(d)
print("all demos passed" if not bad else f"failed: {bad}")
sys.exit(1 if bad else 0)
