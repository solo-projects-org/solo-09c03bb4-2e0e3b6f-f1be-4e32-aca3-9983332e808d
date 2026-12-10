"""前缀续写区规模与内存基准：16 维 · 4000 支 · 每支 4 步。

与 ``app/scale_bench.py`` 同构，以干净子进程方式被 ``scripts/verify.py``
采集 RSS 增量，硬性断言：

* 4000 支构建相对锁组后的**内存增量 ≤ 64 MiB**；
* 写支 / 撤支 / 回写在 1000 → 4000 支下中位延迟倍率 ≤ 4（不随支数线性变慢），
  其中回写为 O(D) 根聚合更新，规模几乎不变。

    python app/cont_scale_bench.py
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

from app.continuation import ContinuationEngine  # noqa: E402

DIM = 16
B_BIG = 4000
B_SMALL = 1000
K = 4
MEM_LIMIT_BYTES = 64 * 1024 * 1024


def rss_bytes() -> int:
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


def _median(fn, repeats: int = 31, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return sorted(samples)[len(samples) // 2]


def _make_branch_steps(rng: random.Random) -> list:
    return [
        [
            1,
            [rng.random() for _ in range(DIM)],
            [rng.uniform(-1.0, 1.0) for _ in range(DIM)],
            [rng.uniform(-1.0, 1.0) for _ in range(DIM)],
        ]
        for _ in range(K)
    ]


def build_locked(seed: int) -> ContinuationEngine:
    """主区给一个含有效步的前缀并锁组（主区体量固定，不计入支内存增量）。"""
    eng = ContinuationEngine(dim=DIM, initial=[0.1] * DIM, seed=seed)
    rng = random.Random(seed + 7)
    eng.submit(0, _make_branch_steps(rng))
    eng.continuation.lock()
    return eng


def fill(eng: ContinuationEngine, n: int, rng: random.Random,
         id_base: int = 0) -> None:
    for i in range(n):
        eng.continuation.write_branch(id_base + i, rng.uniform(-5, 5),
                                      _make_branch_steps(rng))


def profile(eng: ContinuationEngine, rng: random.Random,
            probe_base: int, repeats: int) -> dict:
    fixed = _make_branch_steps(rng)

    # 写支：探针每次换新号并成对撤回，保持树规模稳定。
    write_samples = []
    for i in range(repeats):
        bid = probe_base + 100_000 + i
        t0 = time.perf_counter()
        eng.continuation.write_branch(bid, 1.0, fixed)
        write_samples.append((time.perf_counter() - t0) * 1000.0)
        eng.continuation.withdraw_branch(bid)
    write_ms = sorted(write_samples)[len(write_samples) // 2]

    # 撤支：先交一支再撤，循环复号。
    delete_samples = []
    bid = probe_base + 200_000
    eng.continuation.write_branch(bid, 1.0, fixed)
    for i in range(repeats):
        t0 = time.perf_counter()
        eng.continuation.withdraw_branch(bid)
        delete_samples.append((time.perf_counter() - t0) * 1000.0)
        eng.continuation.write_branch(bid, 1.0, fixed)
    eng.continuation.withdraw_branch(bid)
    delete_ms = sorted(delete_samples)[len(delete_samples) // 2]

    writeback_ms = _median(lambda: eng.continuation.writeback(1e-9),
                           repeats=repeats)
    return {"write_branch_ms": write_ms, "withdraw_branch_ms": delete_ms,
            "writeback_ms": writeback_ms}


def run_benchmark() -> dict:
    rng = random.Random(70707)

    eng_big = build_locked(seed=4242)
    rss_before = rss_bytes()
    t0 = time.perf_counter()
    fill(eng_big, B_BIG, rng)
    build_seconds = time.perf_counter() - t0
    rss_after = rss_bytes()
    mem_delta = rss_after - rss_before

    ops_big = profile(eng_big, rng, probe_base=900_000, repeats=31)

    eng_small = build_locked(seed=4242)
    fill(eng_small, B_SMALL, random.Random(90909))
    ops_small = profile(eng_small, random.Random(90909),
                        probe_base=900_000, repeats=31)

    ratio = {k: ops_big[k] / max(ops_small[k], 1e-9)
             for k in ("write_branch_ms", "withdraw_branch_ms",
                       "writeback_ms")}

    return {
        "config": {"dim": DIM, "branches_big": B_BIG,
                   "branches_small": B_SMALL, "steps_per_branch": K},
        "build_seconds_big": build_seconds,
        "memory": {
            "rss_before_bytes": rss_before,
            "rss_after_build_bytes": rss_after,
            "mem_delta_bytes": mem_delta,
            "limit_bytes": MEM_LIMIT_BYTES,
            "within_64MiB": mem_delta <= MEM_LIMIT_BYTES,
        },
        "ops_big_ms": ops_big,
        "ops_small_ms": ops_small,
        "scaling_ratio_big_over_small": ratio,
    }


def main() -> int:
    report = run_benchmark()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["memory"]["within_64MiB"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
