"""规模与内存基准：16 维 · 10000 片 · 每片 4 步。

直接以脚本运行会输出一行 JSON 测量结果，供 ``scripts/verify.py`` 以干净
子进程方式采集 RSS 增量（避免与其它检查共享分配器状态）：

    python app/scale_bench.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from app.engine import Engine  # noqa: E402

DIM = 16
M_BIG = 10_000
M_SMALL = 1_000
K = 4
MEM_LIMIT_BYTES = 64 * 1024 * 1024


def rss_bytes() -> int:
    """当前进程匿名常驻内存（Linux VmRSS，字节）。"""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except Exception:  # noqa: BLE001
        return 0


def _median_samples(fn, repeats: int = 31, warmup: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples_sorted = sorted(samples)
    return {
        "median_ms": samples_sorted[len(samples_sorted) // 2],
        "min_ms": samples_sorted[0],
        "max_ms": samples_sorted[-1],
    }


def _make_steps(dim: int, k: int, rng: random.Random) -> list:
    return [
        [
            1,
            [rng.random() for _ in range(dim)],
            [rng.uniform(-1.0, 1.0) for _ in range(dim)],
            [rng.uniform(-1.0, 1.0) for _ in range(dim)],
        ]
        for _ in range(k)
    ]


def build_engine(dim: int, m: int, k: int, seed: int) -> Engine:
    eng = Engine(dim=dim, initial=[0.1] * dim, seed=seed)
    rng = random.Random(seed + 101)
    for sid in range(m):
        eng.submit(sid, _make_steps(dim, k, rng))
    return eng


def naive_full_chain_ms(eng: Engine, repeats: int = 3) -> float:
    """对照：不使用摘要，显式扫全链做前向+反向（即“扫全链”的朴素做法）。"""
    d = eng.dim
    nodes = []
    stack = []
    node = eng.root
    while node is not None or stack:
        while node is not None:
            stack.append(node)
            node = node.left
        node = stack.pop()
        nodes.append(node)
        node = node.right

    def once():
        s = list(eng.s0)
        records = []
        for nd in nodes:
            sh = nd.shard
            for i in range(sh.k):
                if sh.flags[i] != 1:
                    continue
                off = i * d
                g = sh.g[off:off + d]
                x = sh.x[off:off + d]
                y = sh.y[off:off + d]
                sp = s[:]
                so = [g[t] * s[t] + x[t] for t in range(d)]
                records.append((g, x, y, sp, so))
                s = so
        n = len(records)
        total = 0.0
        for g, x, y, sp, so in records:
            total += 0.5 * sum((so[t] - y[t]) ** 2 for t in range(d))
        delta = [(records[-1][4][t] - records[-1][2][t]) / n for t in range(d)]
        for j in range(n - 1, -1, -1):
            g, x, y, sp, so = records[j]
            _gg = [delta[t] * sp[t] for t in range(d)]
            _gx = delta[:]
            if j > 0:
                pg, px, py, psp, pso = records[j - 1]
                delta = [(pso[t] - py[t]) / n + g[t] * delta[t]
                         for t in range(d)]
        return total / n

    for _ in range(1):
        once()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        once()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return sorted(ts)[len(ts) // 2]


def profile_ops(eng: Engine, label_sid: int, probe_base: int,
                fixed_steps: list, repeats: int) -> dict:
    ops: dict[str, dict] = {}
    ops["inspect_shard"] = _median_samples(
        lambda: eng.inspect(label_sid), repeats=repeats)
    ops["replace_shard"] = _median_samples(
        lambda: eng.replace(label_sid, fixed_steps), repeats=repeats)
    ops["update_initial_gd"] = _median_samples(
        lambda: eng.apply_gd(1e-6), repeats=repeats)
    ops["swap_two_shards"] = _median_samples(
        lambda: eng.swap(100, 200), repeats=max(11, repeats // 2))

    # 交片与删片成对计时（探针片号用完即删，树规模几乎不变）
    submit_ids = [probe_base + i for i in range(repeats)]
    submit_samples = []
    for sid in submit_ids:
        t0 = time.perf_counter()
        eng.submit(sid, fixed_steps)
        submit_samples.append((time.perf_counter() - t0) * 1000.0)
    submit_samples.sort()
    ops["submit_shard"] = {
        "median_ms": submit_samples[len(submit_samples) // 2],
        "min_ms": submit_samples[0], "max_ms": submit_samples[-1],
    }

    delete_samples = []
    for sid in submit_ids:
        t0 = time.perf_counter()
        eng.delete(sid)
        delete_samples.append((time.perf_counter() - t0) * 1000.0)
    delete_samples.sort()
    ops["delete_shard"] = {
        "median_ms": delete_samples[len(delete_samples) // 2],
        "min_ms": delete_samples[0], "max_ms": delete_samples[-1],
    }
    return ops


def run_benchmark() -> dict:
    rng = random.Random(909)
    fixed_steps = _make_steps(DIM, K, rng)

    rss_before = rss_bytes()
    t_build0 = time.perf_counter()
    eng_big = build_engine(DIM, M_BIG, K, seed=4242)
    build_seconds = time.perf_counter() - t_build0
    rss_after_build = rss_bytes()
    mem_delta = rss_after_build - rss_before

    ops_big = profile_ops(eng_big, label_sid=5000, probe_base=900_000,
                           fixed_steps=fixed_steps, repeats=31)
    naive_ms = naive_full_chain_ms(eng_big)

    eng_small = build_engine(DIM, M_SMALL, K, seed=4242)
    ops_small = profile_ops(eng_small, label_sid=500, probe_base=900_000,
                            fixed_steps=fixed_steps, repeats=31)

    ratio = {}
    for name in ops_big:
        ratio[name] = ops_big[name]["median_ms"] / max(
            ops_small[name]["median_ms"], 1e-9)

    return {
        "config": {"dim": DIM, "shards_big": M_BIG, "shards_small": M_SMALL,
                   "steps_per_shard": K},
        "build_seconds_big": build_seconds,
        "memory": {
            "rss_before_bytes": rss_before,
            "rss_after_build_bytes": rss_after_build,
            "mem_delta_bytes": mem_delta,
            "limit_bytes": MEM_LIMIT_BYTES,
            "within_64MiB": mem_delta <= MEM_LIMIT_BYTES,
        },
        "ops_big_ms": ops_big,
        "ops_small_ms": ops_small,
        "scaling_ratio_big_over_small": ratio,
        "naive_full_chain_scan_ms": naive_ms,
    }


def main() -> int:
    report = run_benchmark()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["memory"]["within_64MiB"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
