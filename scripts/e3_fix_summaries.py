# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""One-off repair for the E3 session of 2026-12-11.

`load --out PREFIX` writes PREFIX with its extension replaced by .json. The
first version of scripts/e3_runs.py passed names such as
`subq-trecrag_real_w8_burst_r0.5__s3`, so every run of a family wrote the same
summary, `…_r0.json`, and only the last one survived. The per-query records
(CSV, the measurement itself) were written to explicit, distinct paths and are
complete. This script rebuilds one summary per CSV from

  - the surviving summary of the same family (engine, index, workload, machine),
  - the run's name (rho, seed), the saturation QPS the driver passed, and
  - the driver logs (the load average printed after each run; "before" is the
    value printed after the previous run).

Rebuilt summaries carry "reconstructed": true. The driver now passes the full
file name, so a rerun needs none of this.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results/e3/runs"
RAW = ROOT / "results/raw/e3"

loads: dict[str, tuple[float, float]] = {}
for log in ("driver_null_sat.log", "driver_grid.log"):
    prev = None
    for line in (RAW / log).read_text().splitlines():
        m = re.match(r"\d\d:\d\d:\d\d (\S+)\s+\d+s\s+load ([\d.]+)", line)
        n = re.match(r"\[.*\] load average ([\d.]+)", line)
        if n:
            prev = float(n.group(1))
        elif m:
            after = float(m.group(2))
            loads[m.group(1)] = (prev if prev is not None else after, after)
            prev = after

sat = json.loads((ROOT / "results/e3/saturation.json").read_text())["median_qps"]
null_sat = json.loads((RUNS / "null_saturation.json").read_text())["saturation"]["qps"]
done = 0
for csv in sorted(RAW.glob("*.csv")):
    m = re.fullmatch(r"(.+)_r(0\.\d+)__s(\d+)([a-z]?)", csv.stem)
    if not m:
        continue
    family, rho, seed, _ = m.groups()
    template = RUNS / f"{family}_r0.json"
    if not template.exists():
        template = RAW / "collided" / f"{family}_r0.json"
    meta = json.loads(template.read_text())
    cfg = meta["config"]
    qps = null_sat if family.startswith("null") else sat["default_c3_drg" if family.startswith("drg") else "default_c3_subq"]
    qps = round(qps, 1)
    with open(csv) as f:
        next(f)
        tasks, n = set(), 0
        for line in f:
            tasks.add(line.split(",", 1)[0])
            n += 1
    cfg.update(rho=float(rho), seed=int(seed), query_rate_qps=float(rho) * qps, n_queries=n, n_tasks=len(tasks))
    before, after = loads[csv.stem]
    meta.update(
        name=csv.stem, csv=str(csv.relative_to(ROOT)), saturation={"measured": False, "qps": qps},
        loadavg_before=[before, None, None], loadavg_after=[after, None, None],
        config_hash=hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16],
        reconstructed=True,
        reconstruction_note="summary rebuilt by scripts/e3_fix_summaries.py from the CSV, the run name and the driver log; "
                            "loadavg_before is the 1-minute load average printed after the previous run",
    )
    for k in ("quick_us", "run"):
        meta.pop(k, None)
    (RUNS / f"{csv.stem}.json").write_text(json.dumps(meta, indent=1) + "\n")
    done += 1
(RAW / "collided").mkdir(exist_ok=True)
for p in RUNS.glob("*_r0.json"):
    p.rename(RAW / "collided" / p.name)
print(f"rebuilt {done} summaries")
