# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "faiss-cpu>=1.13"]
# ///
"""Offline FAISS comparison for E3 (PLAN §4.3): recall@50 vs QPS per core on
the MS MARCO 8.8M 256-d vectors, next to onebit, on the same machine.

    uv run scripts/faiss_compare.py build            # ~20 min, writes data/faiss/*.faiss
    uv run scripts/faiss_compare.py sweep --passes 3 # interleaved with `bench index`
    uv run scripts/faiss_compare.py report           # table from results/e3/faiss_sweep.json

What is built (all on the same 2,200 spherical k-means centroids, inner
product on unit vectors, equal tier-1 bytes):

    ivf_rabitq     IndexIVFRaBitQ          1 bit/dim: 32 B code + 8 B factors
    ivf_rabitq_fs  IndexIVFRaBitQFastScan  the same codes, SIMD lookup-table scan
    ivf_pq_fs      IndexIVFPQFastScan      PQ64x4: 32 B code, SIMD lookup-table scan
    sq6            IndexScalarQuantizer    6 bits/dim = 192 B: the refine store
                                           (onebit's tier 2 is 196 B)
    sq8            IndexScalarQuantizer    8 bits/dim = 256 B: a second refine store,
                                           more bytes than onebit; one labelled row
                                           (the sq8 file measured on 2026-12-11 was trained
                                           on a 200k-row sample, not this script's 563k)

Search is `IndexRefine(base, sq6)` with k_factor = k'/50, single thread. The
base is streamed from the f16 file in chunks; nothing holds the 9 GB f32 matrix.

FAISS is timed two ways, because they differ and both are fair questions:
  batch   one `search` call with all queries (FAISS's usual benchmark mode;
          the fast-scan IVF indexes share work across queries here);
  single  one `search` call per query (what a server worker does, and what
          onebit's numbers are).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from machine_guard import require_clean_machine  # noqa: E402  (AC power, no Low Power Mode, no sleep)

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data/msmarco/emb/base256.f16"
N, D, NLIST, K = 8_841_823, 256, 2200, 50
QUERIES = ROOT / "data/msmarco/emb/queries/dev.256.f16"
TRUTH = ROOT / "data/msmarco/gt/dev.d256.top100.ivecs"
OUT_DIR = ROOT / "data/faiss"
RESULT = ROOT / "results/e3/faiss_sweep.json"
ONEBIT_INDEX = ROOT / "data/index/msmarco_n2200_s1.2_b6"
KINDS = ("ivf_rabitq", "ivf_rabitq_fs", "ivf_pq_fs")
# (label, base index, refine store). The sq8 row gives FAISS 64 B/vector more
# than onebit's tier 2 (256 B against 196 B) and is labelled as such.
VARIANTS = (("ivf_rabitq", "ivf_rabitq", "sq6"), ("ivf_rabitq_fs", "ivf_rabitq_fs", "sq6"),
            ("ivf_pq_fs", "ivf_pq_fs", "sq6"), ("ivf_rabitq_fs+sq8", "ivf_rabitq_fs", "sq8"))


def base_rows() -> np.memmap:
    return np.memmap(BASE, dtype="<f2", mode="r", shape=(N, D))


def read_queries() -> np.ndarray:
    q = np.fromfile(QUERIES, dtype="<f2").reshape(-1, D).astype(np.float32)
    return np.ascontiguousarray(q)


def read_truth(k: int = K) -> np.ndarray:
    raw = np.fromfile(TRUTH, dtype="<i4")
    width = raw[0]
    return raw.reshape(-1, width + 1)[:, 1 : k + 1]


def recall_at_k(found: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Strict id recall@k (mean over queries) and Robustness-0.9 (share of
    queries with recall >= 0.9)."""
    per = np.array([len(np.intersect1d(f, t, assume_unique=False)) for f, t in zip(found, truth)]) / truth.shape[1]
    return float(per.mean()), float((per >= 0.9).mean())


def loadavg() -> float:
    return os.getloadavg()[0]


# ---------------------------------------------------------------------------


def build(args) -> None:
    import faiss

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(args.threads)
    rows = base_rows()
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(N, size=args.train, replace=False))
    t0 = time.perf_counter()
    train = np.ascontiguousarray(rows[pick].astype(np.float32))
    print(f"training sample: {len(train)} rows read in {time.perf_counter() - t0:.0f}s", flush=True)

    t0 = time.perf_counter()
    km = faiss.Kmeans(D, NLIST, niter=20, spherical=True, seed=1, verbose=False)
    km.train(train)
    t_km = time.perf_counter() - t0
    print(f"k-means: {NLIST} centroids, 20 iterations in {t_km:.0f}s", flush=True)

    def coarse():
        cq = faiss.IndexFlatIP(D)
        cq.add(km.centroids)
        return cq

    M = faiss.METRIC_INNER_PRODUCT
    idx = {
        "ivf_rabitq": faiss.IndexIVFRaBitQ(coarse(), D, NLIST, M),
        "ivf_rabitq_fs": faiss.IndexIVFRaBitQFastScan(coarse(), D, NLIST, M),
        "ivf_pq_fs": faiss.IndexIVFPQFastScan(coarse(), D, NLIST, 64, 4, M),
        "sq6": faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_6bit, M),
        "sq8": faiss.IndexScalarQuantizer(D, faiss.ScalarQuantizer.QT_8bit, M),
    }
    times = {"kmeans_s": t_km}
    for name, ix in idx.items():
        t0 = time.perf_counter()
        ix.train(train)
        times[f"train_{name}_s"] = time.perf_counter() - t0
        print(f"trained {name} in {times[f'train_{name}_s']:.0f}s", flush=True)
    del train

    add = dict.fromkeys(idx, 0.0)
    for lo in range(0, N, args.chunk):
        x = np.ascontiguousarray(rows[lo : lo + args.chunk].astype(np.float32))
        for name, ix in idx.items():
            t0 = time.perf_counter()
            ix.add(x)
            add[name] += time.perf_counter() - t0
        print(f"added {lo + len(x)} / {N}", flush=True)
    for name, ix in idx.items():
        times[f"add_{name}_s"] = add[name]
        path = OUT_DIR / f"{name}.faiss"
        faiss.write_index(ix, str(path))
        times[f"bytes_{name}"] = path.stat().st_size
        code = getattr(ix, "code_size", None)
        times[f"code_size_{name}"] = int(code) if code is not None else None
        print(f"wrote {path} ({path.stat().st_size / 2**30:.2f} GiB, code_size {code})", flush=True)
    sizes = np.array([idx["ivf_rabitq"].invlists.list_size(i) for i in range(NLIST)])
    times["list_size"] = {"median": float(np.median(sizes)), "max": int(sizes.max()), "min": int(sizes.min()),
                          "mean": float(sizes.mean())}
    times["faiss"] = faiss.__version__
    times["threads"] = args.threads
    times["train_rows"] = args.train
    (ROOT / "results/e3").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/e3/faiss_build.json").write_text(json.dumps(times, indent=1) + "\n")
    print(json.dumps(times, indent=1))


# ---------------------------------------------------------------------------


def params_for(faiss, kind: str, nprobe: int, kprime: int):
    if kind.startswith("ivf_rabitq"):
        p = faiss.IVFRaBitQSearchParameters()
    else:
        p = faiss.SearchParametersIVF()
    p.nprobe = nprobe
    if kprime == 0:
        return p, None
    rp = faiss.IndexRefineSearchParameters(k_factor=kprime / K, base_index_params=p)
    return p, rp


def run_onebit(nprobes: list[int], kprimes: list[int], tag: str) -> list[dict]:
    """One pass of `bench index` over the grid; returns its result lines."""
    runs = ROOT / "results/runs.jsonl"
    before = runs.stat().st_size if runs.exists() else 0
    cmd = [
        str(ROOT / "target/release/bench"), "index", "--index", str(ONEBIT_INDEX),
        "--queries", str(QUERIES), "--truth", str(TRUTH),
        "--nprobe", ",".join(map(str, nprobes)), "--kprime", ",".join(map(str, kprimes)), "--tag", tag,
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    out = []
    with open(runs) as f:
        f.seek(before)
        for line in f:
            r = json.loads(line)
            if r.get("tag") == tag:
                out.append(r)
    return out


def sweep(args) -> None:
    import faiss

    faiss.omp_set_num_threads(1)
    q = read_queries()
    truth = read_truth()
    nq = len(q)
    stores = {k: faiss.read_index(str(OUT_DIR / f"{k}.faiss")) for k in ("sq6", "sq8")}
    base = {k: faiss.read_index(str(OUT_DIR / f"{k}.faiss")) for k in KINDS}
    refine = {label: faiss.IndexRefine(base[b], stores[st]) for label, b, st in VARIANTS}
    base_of = {label: b for label, b, _ in VARIANTS}
    nprobes = [int(x) for x in args.nprobe.split(",")]
    kprimes = [int(x) for x in args.kprime.split(",")]
    single_n = min(args.single_queries, nq)
    rows: list[dict] = json.loads(RESULT.read_text())["rows"] if args.append and RESULT.exists() else []
    pass0 = max((r["pass"] for r in rows), default=-1) + 1 if args.append else 0

    def search_once(label, npb, kp, xs):
        p, rp = params_for(faiss, base_of[label], npb, kp)
        if rp is None:
            return base[base_of[label]].search(xs, K, params=p)[1]
        return refine[label].search(xs, K, params=rp)[1]

    def search(label, npb, kp, xs):
        # FAISS 1.16.1's IndexIVFRaBitQFastScan returns wrong neighbours for
        # the queries past nq * nprobe = 2^21 in one call (seen at nprobe 512
        # with 6,980 queries: recall@50 0.37 instead of 0.62 without refine).
        # Batches are therefore cut into chunks of --batch queries.
        if len(xs) <= args.batch:
            return search_once(label, npb, kp, xs)
        return np.vstack([search_once(label, npb, kp, xs[i : i + args.batch]) for i in range(0, len(xs), args.batch)])

    # Touch every index once so the first timed configuration is not a page-in.
    for label, _, _ in VARIANTS:
        search(label, 64, 1000, q[:500])

    only = set(args.only_kinds.split(",")) if args.only_kinds else None
    if args.replace:
        # New measurements of a grid point supersede the old rows of that point.
        todo = {(lab, n_, k_) for lab, _, _ in VARIANTS for n_ in nprobes for k_ in kprimes if not only or lab in only}
        todo |= {("onebit", n_, k_) for n_ in nprobes for k_ in kprimes} if not args.no_onebit else set()
        rows = [r for r in rows if (r["kind"], r["nprobe"], r["kprime"]) not in todo]
    for rep in range(pass0, pass0 + args.passes):
        for npb in nprobes:
            for kp in kprimes:
                for kind, _, store in VARIANTS:
                    if kind in args.first_pass_only.split(",") and (rep > 0 or npb > args.slow_max_nprobe or kp not in (0, 1000, 2000)):
                        continue
                    if store != "sq6" and kp < 1000:
                        continue
                    if only and kind not in only:
                        continue
                    la = loadavg()
                    t0 = time.perf_counter()
                    found = search(kind, npb, kp, q)
                    dt_batch = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    for i in range(single_n):
                        search(kind, npb, kp, q[i : i + 1])
                    dt_single = time.perf_counter() - t0
                    rec, rob = recall_at_k(found, truth)
                    row = {
                        "engine": "faiss", "kind": kind, "refine_store": store if kp else None, "nprobe": npb, "kprime": kp, "pass": rep,
                        "recall50": rec, "rob09": rob, "qps_batch": nq / dt_batch,
                        "qps_single": single_n / dt_single, "single_queries": single_n, "loadavg": la,
                        "batch": args.batch,
                    }
                    rows.append(row)
                    print(f"pass {rep} {kind:18s} nprobe {npb:4d} k' {kp:5d}  recall@50 {rec:.4f}  rob.9 {rob:.3f}  "
                          f"QPS batch {row['qps_batch']:7.0f}  single {row['qps_single']:7.0f}  load {la:.1f}", flush=True)
            # onebit at the same nprobe, right after FAISS at that nprobe.
            la = loadavg()
            for r in [] if args.no_onebit else run_onebit([npb], [k for k in kprimes if k > 0], f"e3-faiss-p{rep}"):
                row = {
                    "engine": "onebit", "kind": "onebit", "nprobe": npb, "kprime": int(r["kprime"]), "pass": rep,
                    "recall50": r["recall_at_50"], "rob09": r["robustness_0.9_at_50"], "qps_single": r["qps_per_core"],
                    "p50_ms": r.get("p50_ms"), "p99_ms": r.get("p99_ms"), "loadavg": la, "codes_scanned_mean": r["codes_scanned_mean"],
                }
                rows.append(row)
                print(f"pass {rep} {'onebit':14s} nprobe {npb:4d} k' {row['kprime']:5d}  recall@50 {row['recall50']:.4f}  "
                      f"QPS single {row['qps_single']:7.0f}  load {la:.1f}", flush=True)
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps({"faiss": faiss.__version__, "nq": nq, "k": K, "rows": rows}, indent=1) + "\n")
    print(f"wrote {RESULT}")


def report(_args) -> None:
    """Tables for the README. The machine's speed moved by about 2x between
    passes (README, E3), so each configuration is summarised by its best pass
    (the fast state, reached by every configuration at least once) next to
    its median, and engines are compared *within* a pass, where the rows
    being compared ran minutes apart."""
    import statistics as st

    data = json.loads(RESULT.read_text())
    agg: dict[tuple, list[dict]] = {}
    for r in data["rows"]:
        agg.setdefault((r["kind"], r["nprobe"], r["kprime"]), []).append(r)
    out = ["### All configurations", "",
           "| engine | nprobe | k′ | recall@50 | Robustness-0.9 | QPS/core, one query per call: best pass | median | all passes | QPS/core, batched calls: best |",
           "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for (kind, npb, kp), rs in sorted(agg.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        s_ = [r["qps_single"] for r in rs]
        b_ = [r["qps_batch"] for r in rs if "qps_batch" in r]
        out.append(f"| {kind} | {npb} | {kp or '–'} | {rs[0]['recall50']:.4f} | {rs[0]['rob09']:.3f} | {max(s_):.0f} | {st.median(s_):.0f} | "
                   f"{', '.join(f'{x:.0f}' for x in s_)} | {f'{max(b_):.0f}' if b_ else '–'} |")

    kinds = ["onebit", "ivf_pq_fs", "ivf_rabitq_fs", "ivf_rabitq_fs+sq8", "ivf_rabitq"]
    targets = (0.75, 0.80, 0.85, 0.90, 0.92, 0.93, 0.94, 0.95)
    best = {}
    for kind in kinds:
        for t in targets:
            cands = [(max(max(r["qps_single"], r.get("qps_batch", 0)) for r in rs), k) for k, rs in agg.items()
                     if k[0] == kind and rs[0]["recall50"] >= t]
            if cands:
                best[(kind, t)] = max(cands)[1]
    out += ["", "### Fastest configuration reaching each recall@50 (best pass; FAISS takes the better of its two call modes)", "",
            "| recall@50 ≥ | " + " | ".join(kinds) + " | onebit ÷ best FAISS at equal bytes, same pass |", "|---:|" + "---|" * len(kinds) + "---|"]
    for t in targets:
        cells = []
        for kind in kinds:
            k = best.get((kind, t))
            if not k:
                cells.append("not reached")
                continue
            rs = agg[k]
            q = max(max(r["qps_single"], r.get("qps_batch", 0)) for r in rs)
            cells.append(f"**{q:.0f}** (nprobe {k[1]}, k′ {k[2] or '–'}; recall {rs[0]['recall50']:.4f})")
        # Same-pass ratio: in every pass that measured onebit's pick, that
        # measurement over the fastest equal-bytes FAISS measurement of the
        # same pass that reaches the target (either call mode). Rows of one
        # pass ran within minutes of each other, in one machine state.
        ratios = []
        ko = best.get(("onebit", t))
        for ro in agg[ko] if ko else []:
            f_ = [max(r["qps_single"], r.get("qps_batch", 0)) for r in data["rows"]
                  if r["pass"] == ro["pass"] and r["recall50"] >= t and r["kind"] in ("ivf_pq_fs", "ivf_rabitq_fs", "ivf_rabitq")]
            if f_:
                ratios.append(ro["qps_single"] / max(f_))
        ratio = f"{st.median(ratios):.1f}× ({min(ratios):.1f}–{max(ratios):.1f}; {len(ratios)} passes)" if ratios else "–"
        out.append(f"| {t:.2f} | " + " | ".join(cells) + f" | {ratio} |")
    text = "\n".join(out) + "\n"
    (ROOT / "results/e3/faiss_report.md").write_text(text)
    print(text)


def main() -> int:
    if any(a in sys.argv for a in ("bench", "sweep", "time")):
        require_clean_machine()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--threads", type=int, default=8)
    b.add_argument("--train", type=int, default=256 * NLIST, help="training rows [256 per list]")
    b.add_argument("--chunk", type=int, default=250_000)
    s = sub.add_parser("sweep")
    s.add_argument("--passes", type=int, default=3)
    s.add_argument("--nprobe", default="16,32,64,128,256,512")
    s.add_argument("--kprime", default="0,500,1000,2000")
    s.add_argument("--single-queries", type=int, default=1000)
    s.add_argument("--first-pass-only", default="ivf_rabitq",
                   help="kinds timed in the first pass only (the slow non-fast-scan index) [ivf_rabitq]")
    s.add_argument("--batch", type=int, default=2000, help="queries per FAISS search call in batch mode [2000]")
    s.add_argument("--replace", action="store_true", help="with --append: drop existing rows of the grid points being run")
    s.add_argument("--only-kinds", default="", help="comma-separated FAISS variants to run (default: all)")
    s.add_argument("--no-onebit", action="store_true")
    s.add_argument("--append", action="store_true", help="add rows to the existing result file (extra grid points)")
    s.add_argument("--slow-max-nprobe", type=int, default=128, help="largest nprobe for the first-pass-only kinds [128]")
    sub.add_parser("report")
    args = ap.parse_args()
    {"build": build, "sweep": sweep, "report": report}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
