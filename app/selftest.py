"""核验台内置检查：用独立的显式前向/反向链作为参考，逐条验证任务约定。

被两处复用：
* ``scripts/verify.py`` 命令行全量核验（含规模/内存子进程与 HTTP 端到端）；
* HTTP ``POST /api/selfcheck``（只跑秒级核心检查，不影响会话状态）。
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable

from .engine import (
    CANONICAL,
    Engine,
    RejectError,
    load_canonical,
)
from .continuation import ContinuationEngine, load_continuation_demo

# ---------------------------------------------------------------------------
# 独立暴力参考实现：不使用任何摘要/Treap 逻辑，直接逐条展开全链
# ---------------------------------------------------------------------------


def _ref_vec(raw: Any, dim: int) -> list[float]:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        assert dim == 1
        return [float(raw)]
    return [float(v) for v in raw]


def _ref_row(row: Any, dim: int):
    if isinstance(row, dict):
        flag = row.get("flag", row.get("f"))
        g = _ref_vec(row.get("gate", row.get("g")), dim)
        x = _ref_vec(row.get("input", row.get("x")), dim)
        y = _ref_vec(row.get("target", row.get("y")), dim)
    else:
        flag, gv, xv, yv = row
        g = _ref_vec(gv, dim)
        x = _ref_vec(xv, dim)
        y = _ref_vec(yv, dim)
    return int(flag), g, x, y


def brute_force(dim: int, s0: list[float], shards: list[tuple[int, list]]):
    """显式按 (片号, 片序) 展开，返回均损、初态梯度与每有效步梯度。"""
    s = [float(v) for v in s0]
    records = []
    for sid, steps in sorted(shards, key=lambda item: item[0]):
        for row in steps:
            flag, g, x, y = _ref_row(row, dim)
            if flag == 0:
                continue  # 填充位完全不进入链
            s_prev = s[:]
            s_out = [g[d] * s[d] + x[d] for d in range(dim)]
            records.append({"sid": sid, "g": g, "x": x, "y": y,
                            "sp": s_prev, "so": s_out})
            s = s_out

    n = len(records)
    if n == 0:
        return {"avg_loss": None, "grad0": None, "steps": []}

    total = 0.0
    for r in records:
        total += 0.5 * sum((r["so"][d] - r["y"][d]) ** 2 for d in range(dim))
    avg = total / n

    delta = [(records[-1]["so"][d] - records[-1]["y"][d]) / n
             for d in range(dim)]
    step_grads = [None] * n
    for j in range(n - 1, -1, -1):
        r = records[j]
        gg = [delta[d] * r["sp"][d] for d in range(dim)]
        gx = [delta[d] for d in range(dim)]
        step_grads[j] = {"sid": r["sid"], "state": r["so"],
                         "gate_grad": gg, "input_grad": gx}
        if j > 0:
            prev = records[j - 1]
            delta = [
                (prev["so"][d] - prev["y"][d]) / n
                + r["g"][d] * delta[d]
                for d in range(dim)
            ]
    # 此时 delta 为 δ_1（第一个有效步输出对均损的梯度）
    grad0 = [records[0]["g"][d] * delta[d] for d in range(dim)]
    return {"avg_loss": avg, "grad0": grad0, "steps": step_grads}


# ---------------------------------------------------------------------------
# 比较工具
# ---------------------------------------------------------------------------


_MISSING = object()


def max_abs_diff(a: Any, b: Any) -> float:
    if isinstance(a, dict) and isinstance(b, dict):
        keys = set(a) | set(b)
        return max(
            (max_abs_diff(a.get(k, _MISSING), b.get(k, _MISSING)) for k in keys),
            default=0.0,
        )
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return math.inf
        return max((max_abs_diff(x, y) for x, y in zip(a, b)), default=0.0)
    if a is _MISSING or b is _MISSING:
        return math.inf
    if isinstance(a, bool) or isinstance(b, bool):
        return 0.0 if a == b else math.inf
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return abs(float(a) - float(b))


def numeric_signature(engine: Engine, sids: list[int] | None = None) -> dict:
    """抽取用于前后比对的完整数值签名（仪表盘 + 各片查片结果）。"""
    if sids is None:
        sids = [m["sid"] for m in engine.shard_meta_list()]
    return {
        "dashboard": engine.dashboard(),
        "inspect": {str(sid): engine.inspect(sid) for sid in sids},
    }


class Check:
    def __init__(self, name: str, ok: bool, detail: str = "",
                 metrics: dict | None = None):
        self.name = name
        self.ok = ok
        self.detail = detail
        self.metrics = metrics or {}

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok,
                "detail": self.detail, "metrics": self.metrics}


def _expect_reject(fn: Callable[[], Any], label: str,
                   expected_status: int | None = None) -> Check | None:
    try:
        fn()
    except RejectError as exc:
        if expected_status is not None and exc.status != expected_status:
            return Check(label, False,
                         f"拒收状态码 {exc.status} != {expected_status}: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - 任何异常都算失败
        return Check(label, False, f"抛出了非拒收异常 {type(exc).__name__}: {exc}")
    return Check(label, False, "非法操作竟被接受")


# ---------------------------------------------------------------------------
# 各项检查
# ---------------------------------------------------------------------------


def check_canonical() -> Check:
    eng = Engine()
    view = load_canonical(eng)
    problems = []
    if abs(view["avg_loss"] - 0.74) > 1e-12:
        problems.append(f"均损 {view['avg_loss']} != 0.74")
    if abs(view["initial"][0] - 2.0) > 1e-15:
        problems.append("初态不是 2")
    ins1 = eng.inspect(1)
    first = ins1["rows"][0]
    if abs(first["gate_grad"][0] - (-0.12)) > 1e-12:
        problems.append(f"1号首步门控梯度 {first['gate_grad']} != -0.12")
    pad = ins1["rows"][1]
    if pad["valid"] or any(v != 0.0 for v in pad["state"]) or \
            any(v != 0.0 for v in pad["gate_grad"]) or \
            any(v != 0.0 for v in pad["input_grad"]):
        problems.append("填充行未按要求出 0")
    dash = eng.apply_gd(1.0)
    if abs(dash["initial"][0] - 2.03) > 1e-12:
        problems.append(f"步长1后初态 {dash['initial']} != 2.03")
    if abs(dash["avg_loss"] - 0.739192) > 1e-6:
        problems.append(f"更新后均损 {dash['avg_loss']} 与 0.739192 差>1e-6")
    return Check(
        "边界样例：损0.74 / 门控梯度-0.12 / GD→2.03 / 损0.739192",
        not problems,
        "; ".join(problems) or
        f"均损={view['avg_loss']:.9f}, g1首步∂g={first['gate_grad'][0]:.9f}, "
        f"GD后s0={dash['initial'][0]:.9f}, 均损={dash['avg_loss']:.9f}",
        {"avg_loss": view["avg_loss"], "gate_grad_shard1_step0":
         first["gate_grad"][0], "s0_after_gd": dash["initial"][0],
         "loss_after_gd": dash["avg_loss"]},
    )


def _random_scenario(rng: random.Random):
    dim = rng.randint(1, 5)
    m = rng.randint(1, 8)
    sids = rng.sample(range(-4, 12), m)
    s0 = [rng.uniform(-2.0, 2.0) for _ in range(dim)]
    submission = []
    all_shards = []
    for sid in sids:
        k = rng.randint(1, 5)
        steps = []
        for _ in range(k):
            if rng.random() < 0.35:
                flag = 0
                g = [rng.uniform(-9.0, 9.0) for _ in range(dim)]  # 越界也合法
            else:
                flag = 1
                pick = rng.random()
                if pick < 0.1:
                    g = [0.0] * dim
                elif pick < 0.2:
                    g = [1.0] * dim
                else:
                    g = [rng.random() for _ in range(dim)]
            x = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            y = [rng.uniform(-3.0, 3.0) for _ in range(dim)]
            steps.append([flag, g, x, y])
        submission.append((sid, steps))
        all_shards.append((sid, steps))
    # 保证整链至少含一个有效步（否则该组只覆盖“空链留空”分支）
    first_row = all_shards[0][1][0]
    if first_row[0] == 0:
        first_row[0] = 1
        first_row[1] = [rng.random() for _ in range(dim)]
    rng.shuffle(submission)  # 到达顺序与片号顺序无关
    return dim, s0, submission, all_shards


def check_conformance_random(trials: int = 300) -> Check:
    rng = random.Random(20261210)
    worst = 0.0
    worst_order = 0.0
    for trial in range(trials):
        dim, s0, submission, all_shards = _random_scenario(rng)

        eng = Engine(dim=dim, initial=s0, seed=1000 + trial)
        for sid, steps in submission:
            eng.submit(sid, steps)

        ref = brute_force(dim, s0, all_shards)
        view = eng.dashboard()
        worst = max(worst, max_abs_diff(view["avg_loss"], ref["avg_loss"]))
        worst = max(worst, max_abs_diff(view["initial_grad"], ref["grad0"]))

        # 乱序提交 vs 按片号序提交，结果必须一致
        eng_sorted = Engine(dim=dim, initial=s0, seed=2000 + trial)
        for sid, steps in sorted(all_shards, key=lambda t: t[0]):
            eng_sorted.submit(sid, steps)
        worst_order = max(
            worst_order,
            max_abs_diff(eng.state_view(), eng_sorted.state_view()),
        )

        # 逐片逐行比对状态与门控/输入梯度
        ref_by_sid: dict[int, list] = {}
        for st in ref["steps"]:
            ref_by_sid.setdefault(st["sid"], []).append(st)
        for sid, _ in all_shards:
            ins = eng.inspect(sid)
            ref_rows = ref_by_sid.get(sid, [])
            valid_idx = 0
            for row in ins["rows"]:
                if not row["valid"]:
                    if any(v != 0.0 for v in row["state"]) or \
                            any(v != 0.0 for v in row["gate_grad"]) or \
                            any(v != 0.0 for v in row["input_grad"]):
                        worst = math.inf
                    continue
                rr = ref_rows[valid_idx]
                valid_idx += 1
                worst = max(worst, max_abs_diff(row["state"], rr["state"]))
                worst = max(worst, max_abs_diff(row["gate_grad"], rr["gate_grad"]))
                worst = max(worst, max_abs_diff(row["input_grad"], rr["input_grad"]))
            if valid_idx != len(ref_rows):
                worst = math.inf

        # GD 单步也与参考手工更新一致
        before_avg, grad_arr, n = eng.loss_and_initial_grad()
        if n > 0 and grad_arr is not None:
            lr = 0.37
            expected_s0 = [s0[d] - lr * grad_arr[d] for d in range(dim)]
            eng.apply_gd(lr)
            worst = max(worst, max_abs_diff(list(eng.s0), expected_s0))
            ref_after = brute_force(dim, expected_s0, all_shards)
            worst = max(worst, abs(eng.dashboard()["avg_loss"] - ref_after["avg_loss"]))

    ok = worst <= 1e-9 and worst_order <= 1e-12
    return Check(
        f"随机一致性 {trials} 组（含乱序/填充/边界门控0与1/负片号）",
        ok,
        f"对暴力全链最大偏差 {worst:.3e}（阈值1e-9）；乱序-有序最大偏差 "
        f"{worst_order:.3e}（阈值1e-12）",
        {"worst_diff": worst, "worst_order_diff": worst_order, "trials": trials},
    )


def valid_projection(engine: Engine, sids: list[int] | None = None) -> dict:
    """只抽取不受填充行数量/内容影响的部分：仪表盘 + 各片有效行数值。"""
    if sids is None:
        sids = [m["sid"] for m in engine.shard_meta_list()]
    dash = engine.dashboard()
    proj = {"dashboard": {k: dash[k] for k in
                          ("dim", "initial", "initial_grad",
                           "avg_loss", "valid_steps")},
            "shards": {}}
    for sid in sids:
        ins = engine.inspect(sid)
        proj["shards"][str(sid)] = {
            "incoming": ins["incoming"],
            "outgoing": ins["outgoing"],
            "valid_rows": [
                {
                    "gate": r["gate"], "input": r["input"], "target": r["target"],
                    "state": r["state"], "gate_grad": r["gate_grad"],
                    "input_grad": r["input_grad"],
                }
                for r in ins["rows"] if r["valid"]
            ],
        }
    return proj


def check_padding_and_zero_shards() -> Check:
    eng = Engine()
    load_canonical(eng)
    original_shard1 = [[1, 0.5, 1, 1], [0, 9, 9, -9]]
    proj0 = valid_projection(eng, [1, 2])
    worst = 0.0

    # 1) 改填充行（门控/输入/目标全换成越界有限垃圾值，并多加一条填充），
    #    有效链结果必须不变（阈值 1e-9）。
    eng.replace(1, [[1, 0.5, 1, 1], [0, 12345.0, -999.0, 7.5],
                    [0, -0.0, 1e6, -1e6]])
    proj1 = valid_projection(eng, [1, 2])
    worst = max(worst, max_abs_diff(proj0, proj1))
    # 新增填充行自身必须全部出 0
    ins1 = eng.inspect(1)
    for row in ins1["rows"]:
        if not row["valid"]:
            worst = max(worst, max_abs_diff(
                row["state"], [0.0] * eng.dim))

    # 2) 增一个“全 0 标志片”（整片填充，数值任意），链结果不变。
    eng.submit(99, [[0, 999.0, 1.0, 2.0], [0, -8.0, 3.0, -4.0]])
    proj2 = valid_projection(eng, [1, 2])
    worst = max(worst, max_abs_diff(proj0, proj2))
    eng.delete(99)

    # 3) 把 1 号片填充改回原始载荷（换片复原），全量签名应回到最初（≤1e-12）。
    eng.replace(1, original_shard1)
    ref_eng = Engine()
    load_canonical(ref_eng)
    base_sig = numeric_signature(ref_eng)
    cur_sig = numeric_signature(eng)
    restore_diff = max_abs_diff(base_sig, cur_sig)
    worst = max(worst, restore_diff)

    # 4) 增一个“全 0 门控有效片”再删，原链必须复原（≤1e-12）。
    eng.submit(7, [[1, 0.0, 0.25, 0.5], [1, 0.0, -1.0, 1.0]])
    eng.delete(7)
    zero_gate_restore = max_abs_diff(base_sig, numeric_signature(eng))
    worst = max(worst, zero_gate_restore)

    ok = worst <= 1e-9 and restore_diff <= 1e-12 and zero_gate_restore <= 1e-12
    return Check(
        "改填充/增删全0片偏差≤1e-9，删片复原≤1e-12",
        ok,
        f"填充扰动/全填充片最大偏差 {max(worst, 0):.3e}；换片复原 {restore_diff:.3e}；"
        f"全0门控片增删复原 {zero_gate_restore:.3e}",
        {"max_diff": worst, "restore_diff": restore_diff,
         "zero_gate_restore_diff": zero_gate_restore},
    )


def check_delete_restore_random() -> Check:
    rng = random.Random(777)
    dim = 3
    s0 = [0.5, -0.25, 1.0]
    shards = []
    for sid in [10, -3, 5, 0, 7, 2]:  # 故意乱序片号
        steps = []
        for k in range(rng.randint(2, 5)):
            flag = 1 if rng.random() > 0.3 else 0
            g = [rng.random() for _ in range(dim)] if flag else [9.0] * dim
            steps.append([flag, g,
                          [rng.uniform(-2, 2) for _ in range(dim)],
                          [rng.uniform(-2, 2) for _ in range(dim)]])
        shards.append((sid, steps))
    eng = Engine(dim=dim, initial=s0)
    for sid, steps in shards:
        eng.submit(sid, steps)
    sig_before = numeric_signature(eng)

    target = 5
    payload = dict(shards)[target]
    eng.delete(target)
    eng.submit(target, payload)  # 同号同内容重新交回
    sig_after = numeric_signature(eng)
    diff = max_abs_diff(sig_before, sig_after)
    return Check(
        "随机链删片后同内容复原（全量签名）",
        diff <= 1e-12,
        f"复原最大偏差 {diff:.3e}（阈值 1e-12）",
        {"restore_diff": diff},
    )


def check_rejections() -> Check:
    problems: list[str] = []
    eng = Engine()
    load_canonical(eng)
    snapshot = _snapshot_jsonable(eng)

    def unchanged():
        now = _snapshot_jsonable(eng)
        if now != snapshot:
            problems.append("拒收后引擎状态发生变化")
            return False
        return True

    bad_configs = [
        (lambda: eng.reset_session(0, [0.0]), "维数0"),
        (lambda: eng.reset_session(-3, [0.0]), "负维数"),
        (lambda: eng.reset_session(1.5, [0.0]), "浮点维数"),
        (lambda: eng.reset_session("2", [0.0, 0.0]), "字符串维数"),
        (lambda: eng.reset_session(2, [0.0]), "初态长度不足"),
        (lambda: eng.reset_session(1, [float("nan")]), "NaN初态"),
        (lambda: eng.reset_session(1, [float("inf")]), "Inf初态"),
    ]
    for fn, label in bad_configs:
        err = _expect_reject(fn, label)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    bad_shards = [
        (lambda: eng.submit(100, []), "空步骤片"),
        (lambda: eng.submit(100, [[1, 0.5, 1]]), "三元组行"),
        (lambda: eng.submit(100, [[2, 0.5, 1, 1]]), "标志2"),
        (lambda: eng.submit(100, [[1.0, 0.5, 1, 1]]), "浮点标志"),
        (lambda: eng.submit(100, [[1, -0.01, 1, 1]]), "门控<0"),
        (lambda: eng.submit(100, [[1, 1.0000000001, 1, 1]]), "门控>1"),
        (lambda: eng.submit(100, [[1, float("nan"), 1, 1]]), "门控NaN"),
        (lambda: eng.submit(100, [[1, [0.5, 0.5], [1, 1], [1, 1]]]), "dim1向量长度2"),
        (lambda: eng.submit(100, [[1, 0.5, float("inf"), 1]]), "输入Inf"),
        (lambda: eng.submit(100, [[0, 9, 9, float("nan")]]), "填充目标NaN仍须有限"),
    ]
    for fn, label in bad_shards:
        err = _expect_reject(fn, label)
        if err is not None:
            problems.append(err.detail)
        if eng.find_node(100) is not None or eng.shard_count != 2:
            problems.append(f"非法片 {label} 竟部分入树")
        unchanged()

    # 重复交片 / 未知换删查 / 未知交换
    for fn, label, status in [
        (lambda: eng.submit(1, [[1, 0.5, 1, 1]]), "重复交片", 409),
        (lambda: eng.replace(42, [[1, 0.5, 1, 1]]), "换未知片", 404),
        (lambda: eng.delete(42), "删未知片", 404),
        (lambda: eng.inspect(42), "查未知片", 404),
        (lambda: eng.swap(1, 42), "交换含未知片", 404),
    ]:
        err = _expect_reject(fn, label, status)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    # 非法步长
    for lr, label in [(0, "步长0"), (-1.0, "负步长"), ("1", "字符串步长"),
                      (float("nan"), "NaN步长"), (float("inf"), "Inf步长")]:
        err = _expect_reject(lambda lr=lr: eng.apply_gd(lr), label)
        if err is not None:
            problems.append(err.detail)
        unchanged()

    # 空链空步更新必须拒收且初态保持
    empty = Engine(dim=2, initial=[0.2, -0.3])
    snap_empty = _snapshot_jsonable(empty)
    err = _expect_reject(lambda: empty.apply_gd(1.0), "空链GD", 409)
    if err is not None:
        problems.append(err.detail)
    if _snapshot_jsonable(empty) != snap_empty:
        problems.append("空步更新改动了初态")
    if empty.dashboard()["avg_loss"] is not None:
        problems.append("无有效步时均损应为空")

    return Check("非法输入/未知片/空步更新全部拒收且保现态",
                not problems, "; ".join(problems) or "全部拒收路径状态不变")


def check_dashboard_blank() -> Check:
    eng = Engine(dim=3, initial=[1.0, 2.0, 3.0])
    d = eng.dashboard()
    ok = d["avg_loss"] is None and d["initial_grad"] is None and \
        d["valid_steps"] == 0 and d["shard_count"] == 0
    # 全填充片（dim=1，填充门控允许越界）查片应全 0
    eng1 = Engine(dim=1, initial=[0.0])
    eng1.submit(5, [[0, 1.0, 2.0, 3.0], [0, 4.0, 5.0, 6.0]])
    ins = eng1.inspect(5)
    ok = ok and ins["valid_steps"] == 0 and ins["outgoing"] is None
    ok = ok and all(v == 0.0 for r in ins["rows"] for v in r["state"])
    return Check("无有效步留空；全填充片查片出 0", ok,
                 "avg_loss/grad=null，填充行全 0" if ok else "空态显示/填充输出错误")


def _snapshot_jsonable(engine: Engine) -> str:
    import json
    return json.dumps(numeric_signature(engine), sort_keys=True,
                      allow_nan=False, default=str)


# ---------------------------------------------------------------------------
# 前缀续写区检查
# ---------------------------------------------------------------------------


def check_continuation_demo() -> Check:
    """题面续写样例：锁组、支权重/均损、组损、回写数值。"""
    eng = ContinuationEngine()
    view = load_continuation_demo(eng)
    problems: list[str] = []

    if max_abs_diff(view["locked_final"], [0.6]) > 1e-12:
        problems.append(f"锁定末态 {view['locked_final']} != 0.6")
    by_bid = {b["bid"]: b for b in view["branches"]}
    if set(by_bid) != {1000, 1001}:
        problems.append(f"撤回 1050 后支集合应为 {{1000,1001}}，实际 {set(by_bid)}")
    else:
        w1000, w1001 = by_bid[1000]["weight"], by_bid[1001]["weight"]
        if abs(w1000 - 0.2689414213699951) > 1e-12 or \
                abs(w1001 - 0.7310585786300049) > 1e-12:
            problems.append(f"softmax 权重错误: {w1000}, {w1001}")
        if abs(w1000 + w1001 - 1.0) > 1e-12:
            problems.append("有效支权重和不为 1")
        if abs(by_bid[1000]["avg_loss"] - 0.08) > 1e-12:
            problems.append(f"1000 均损 {by_bid[1000]['avg_loss']} != 0.08")
        if abs(by_bid[1001]["avg_loss"] - 0.445) > 1e-12:
            problems.append(f"1001 均损 {by_bid[1001]['avg_loss']} != 0.445")
    if view["group_loss"] is None or abs(view["group_loss"] - 0.346836) > 1e-6:
        problems.append(f"组损 {view['group_loss']} 与 0.346836 差>1e-6")

    wb = eng.continuation.writeback(1.0)
    if abs(eng.s0[0] - 1.926061) > 1e-5:
        problems.append(f"lr=1 回写后初态 {eng.s0[0]} 与 1.926061 差>1e-5")
    # 回写后锁定末态应由新初态沿同前缀递推：z = 0.4·s0 − 0.2
    # （前缀 P=0.5·0.8=0.4，q=1·0.8+(−1)=−0.2；s0=2 时 z=0.6）
    expect_z = 0.4 * eng.s0[0] - 0.2
    if max_abs_diff(wb["locked_final"], [expect_z]) > 1e-12:
        problems.append("回写后锁定末态未按新初态递推刷新")

    return Check(
        "续写样例：锁组末态0.6 / 权重softmax / 组损0.346836 / 回写1.926061(≤1e-5)",
        not problems,
        "; ".join(problems) or
        f"组损={view['group_loss']:.6f}, w1000={by_bid[1000]['weight']:.6f}, "
        f"w1001={by_bid[1001]['weight']:.6f}, 回写s0={eng.s0[0]:.6f}",
        {"group_loss": view["group_loss"], "s0_after_writeback": eng.s0[0]},
    )


def _brute_continuation(dim: int, s0: list[float],
                        main_shards: list[tuple[int, list]],
                        branches: list[tuple[int, float, list]]) -> dict:
    """独立暴力参考：显式展开共享前缀与各续写支的加权组损/梯度。"""
    s = [float(v) for v in s0]
    P = [1.0] * dim
    for sid, steps in sorted(main_shards, key=lambda it: it[0]):
        for row in steps:
            flag, g, x, y = _ref_row(row, dim)
            if flag == 0:
                continue
            s = [g[d] * s[d] + x[d] for d in range(dim)]
            P = [P[d] * g[d] for d in range(dim)]
    z = s
    valid = [(bid, sc, st) for bid, sc, st in branches
             if any(int(r[0] if not isinstance(r, dict) else r.get("flag")) == 1
                    for r in st)]
    if not valid:
        return {"z": z, "group_loss": None, "grad_s0": None, "weights": {}}
    shift = max(sc for _, sc, _ in valid)
    exps = {bid: math.exp(sc - shift) for bid, sc, _ in valid}
    E = sum(exps.values())
    weights = {bid: e / E for bid, e in exps.items()}
    group_loss = 0.0
    grad_z = [0.0] * dim
    for bid, sc, steps in valid:
        cur = z[:]
        rec = []
        for row in steps:
            flag, g, x, y = _ref_row(row, dim)
            if flag == 0:
                continue
            sp = cur[:]
            cur = [g[d] * cur[d] + x[d] for d in range(dim)]
            rec.append((g, x, y, sp, cur))
        n = len(rec)
        total = sum(0.5 * sum((r[4][d] - r[2][d]) ** 2 for d in range(dim))
                    for r in rec)
        group_loss += weights[bid] * total / n
        delta = [rec[-1][4][d] - rec[-1][2][d] for d in range(dim)]
        for j in range(len(rec) - 1, 0, -1):
            g = rec[j][0]
            _, _, py, _, pso = rec[j - 1]
            delta = [(pso[d] - py[d]) + g[d] * delta[d] for d in range(dim)]
        d_avg_dz = [rec[0][0][d] * delta[d] / n for d in range(dim)]
        for d in range(dim):
            grad_z[d] += weights[bid] * d_avg_dz[d]
    return {"z": z, "group_loss": group_loss,
            "grad_s0": [P[d] * grad_z[d] for d in range(dim)],
            "weights": weights}


def _cont_random_steps(rng: random.Random, dim: int, k: int,
                       force_valid: bool = False) -> list:
    rows = []
    for _ in range(k):
        if rng.random() < 0.3:
            rows.append([0, [rng.uniform(-9, 9) for _ in range(dim)],
                         [rng.uniform(-3, 3) for _ in range(dim)],
                         [rng.uniform(-3, 3) for _ in range(dim)]])
        else:
            g = [rng.random() for _ in range(dim)]
            x = [rng.uniform(-3, 3) for _ in range(dim)]
            y = [rng.uniform(-3, 3) for _ in range(dim)]
            rows.append([1, g, x, y])
    if force_valid and not any(r[0] == 1 for r in rows):
        rows[0] = [1, [rng.random() for _ in range(dim)],
                   [rng.uniform(-3, 3) for _ in range(dim)],
                   [rng.uniform(-3, 3) for _ in range(dim)]]
    return rows


def check_continuation_random(trials: int = 200) -> Check:
    """多维随机续写场景对暴力参考；含写撤、回写、乱序支号、填充、悬殊分值。"""
    rng = random.Random(909090)
    worst = 0.0
    for trial in range(trials):
        dim = rng.randint(1, 5)
        s0 = [rng.uniform(-2, 2) for _ in range(dim)]
        eng = ContinuationEngine(dim=dim, initial=s0, seed=30000 + trial)
        main_shards = []
        for sid in rng.sample(range(-6, 10), rng.randint(1, 5)):
            st = _cont_random_steps(rng, dim, rng.randint(1, 4), force_valid=True)
            eng.submit(sid, st)
            main_shards.append((sid, st))
        eng.continuation.lock()
        branches = []
        bids = rng.sample(range(-99, 9999), rng.randint(1, 6))
        for bid in rng.sample(bids, len(bids)):  # 乱序写入
            st = _cont_random_steps(rng, dim, rng.randint(1, 5))
            sc = rng.choice([rng.uniform(-20, 20),
                             rng.uniform(-500, 500)])  # 含悬殊分值
            eng.continuation.write_branch(bid, sc, st)
            branches.append((bid, sc, st))
        view = eng.continuation.view()
        ref = _brute_continuation(dim, s0, main_shards, branches)
        worst = max(worst, max_abs_diff(view["locked_final"], ref["z"]))
        worst = max(worst, max_abs_diff(view["group_loss"], ref["group_loss"]))
        worst = max(worst, max_abs_diff(view["initial_grad"], ref["grad_s0"]))
        for b in view["branches"]:
            if b["skipped"]:
                continue
            worst = max(worst, abs(b["weight"] - ref["weights"][b["bid"]]))
        if view["valid_branch_count"]:
            worst = max(worst, abs(
                sum(b["weight"] for b in view["branches"]) - 1.0))
            lr = rng.uniform(0.01, 1.2)
            before = [v for v in eng.s0]
            wb = eng.continuation.writeback(lr)
            expect_s0 = [before[d] - lr * view["initial_grad"][d]
                         for d in range(dim)]
            worst = max(worst, max_abs_diff(list(eng.s0), expect_s0))
            ref2 = _brute_continuation(dim, expect_s0, main_shards, branches)
            worst = max(worst, max_abs_diff(wb["group_loss"], ref2["group_loss"]))
            worst = max(worst, max_abs_diff(wb["locked_final"], ref2["z"]))
    ok = worst <= 1e-9
    return Check(
        f"续写随机一致性 {trials} 组（多维/乱序/填充/悬殊分值/回写对暴力）",
        ok, f"最大偏差 {worst:.3e}（阈值 1e-9）",
        {"worst_diff": worst, "trials": trials},
    )


def check_continuation_invariants() -> Check:
    """平移不变、撤支复原、全填充跳过、拒收保态、主区变更隔离。"""
    rng = random.Random(31337)
    problems: list[str] = []

    # 1) 分值全体同加 1000：权重/组损/梯度不变（≤1e-12）
    eng = ContinuationEngine(dim=3, initial=[0.3, -0.7, 1.2])
    eng.submit(1, _cont_random_steps(rng, 3, 3, force_valid=True))
    eng.continuation.lock()
    spec = [(7, 1.0, _cont_random_steps(rng, 3, 3)),
            (8, -2.5, _cont_random_steps(rng, 3, 2)),
            (9, 4.0, _cont_random_steps(rng, 3, 4))]
    for bid, sc, st in spec:
        eng.continuation.write_branch(bid, sc, st)
    v1 = eng.continuation.view()
    eng.continuation.unlock()
    eng.continuation.lock()
    for bid, sc, st in spec:
        eng.continuation.write_branch(bid, sc + 1000.0, st)
    v2 = eng.continuation.view()
    for key in ("group_loss", "group_grad_locked", "initial_grad", "locked_final"):
        d = max_abs_diff(v1[key], v2[key])
        if d > 1e-12:
            problems.append(f"分值+1000 后 {key} 偏差 {d}")
    for b1, b2 in zip(v1["branches"], v2["branches"]):
        if abs(b1["weight"] - b2["weight"]) > 1e-12:
            problems.append("分值+1000 后权重改变")

    # 2) 撤支后同内容重写：视图复原（≤1e-12）
    eng = ContinuationEngine(dim=2, initial=[0.1, 0.2])
    eng.submit(3, _cont_random_steps(rng, 2, 3, force_valid=True))
    eng.continuation.lock()
    spec2 = [(100, 0.5, _cont_random_steps(rng, 2, 2)),
             (200, 1.5, _cont_random_steps(rng, 2, 3)),
             (300, -1.0, _cont_random_steps(rng, 2, 1))]
    for bid, sc, st in spec2:
        eng.continuation.write_branch(bid, sc, st)
    before = eng.continuation.view()
    eng.continuation.withdraw_branch(200)
    eng.continuation.write_branch(200, 1.5, spec2[1][2])
    if max_abs_diff(before, eng.continuation.view()) > 1e-12:
        problems.append("撤支后同内容重写未能复原")

    # 3) 全填充支跳过：权重 0、均损 null，组量不变
    eng = ContinuationEngine(dim=2, initial=[0.1, 0.2])
    eng.submit(3, _cont_random_steps(rng, 2, 3, force_valid=True))
    eng.continuation.lock()
    eng.continuation.write_branch(1, 1.0, _cont_random_steps(rng, 2, 3))
    g0 = eng.continuation.view()
    eng.continuation.write_branch(
        999, 5.0, [[0, [9, 9], [9, 9], [9, 9]], [0, [-1, -1], [2, 2], [3, 3]]])
    g1 = eng.continuation.view()
    pad = next(b for b in g1["branches"] if b["bid"] == 999)
    if not pad["skipped"] or pad["weight"] != 0.0 or pad["avg_loss"] is not None:
        problems.append("全填充支未被跳过")
    for key in ("group_loss", "initial_grad", "locked_final"):
        if max_abs_diff(g0[key], g1[key]) > 1e-12:
            problems.append(f"全填充支污染了 {key}")

    # 4) 拒收保态：未锁/空前缀/重号/未知支/非法分值/非法载荷/空组回写/主区已变
    empty = ContinuationEngine(dim=1, initial=[1.0])
    for fn, label, status in [
        (lambda: empty.continuation.lock(), "空前缀锁组", 409),
        (lambda: empty.continuation.write_branch(1, 1.0, [[1, 0.5, 0, 0]]),
         "未锁写支", 409),
        (lambda: empty.continuation.withdraw_branch(1), "未锁撤支", 409),
        (lambda: empty.continuation.writeback(1.0), "未锁回写", 409),
    ]:
        err = _expect_reject(fn, label, status)
        if err is not None:
            problems.append(err.detail)

    eng = ContinuationEngine(dim=1, initial=[1.0])
    eng.submit(1, [[1, 0.5, 1.0, 1.0]])
    eng.continuation.lock()
    eng.continuation.write_branch(55, 1.0, [[1, 0.5, 0, 0]])
    # 快照在拒收用例开始前取（已包含合法的 55 支），用于比对保态。
    snap = json_snapshot(eng.continuation.view())
    s0_before = eng.s0[0]
    for fn, label, status in [
        (lambda: eng.continuation.write_branch(1.5, 1.0, [[1, 0.5, 0, 0]]),
         "非整支号", 400),
        (lambda: eng.continuation.write_branch(2, float("nan"),
                                               [[1, 0.5, 0, 0]]), "NaN分值", 400),
        (lambda: eng.continuation.write_branch(2, 1.0, []), "空片", 400),
        (lambda: eng.continuation.write_branch(2, 1.0,
                                               [[1, 1.5, 0, 0]]), "门控越界", 400),
        (lambda: eng.continuation.write_branch(2, "x",
                                               [[1, 0.5, 0, 0]]), "字符串分值", 400),
        (lambda: eng.continuation.write_branch(55, 2.0, [[1, 0.5, 0, 0]]),
         "重号写入", 409),
        (lambda: eng.continuation.withdraw_branch(404), "未知撤支", 404),
        (lambda: eng.continuation.writeback(0), "零步长", 400),
        (lambda: eng.continuation.writeback(-1.0), "负步长", 400),
    ]:
        err = _expect_reject(fn, label, status)
        if err is not None:
            problems.append(err.detail)
    if json_snapshot(eng.continuation.view()) != snap or eng.s0[0] != s0_before:
        problems.append("续写拒收后现态发生变化")

    # 全填充组回写拒收
    eng2 = ContinuationEngine(dim=1, initial=[1.0])
    eng2.submit(1, [[1, 0.5, 1.0, 1.0]])
    eng2.continuation.lock()
    eng2.continuation.write_branch(1, 1.0, [[0, 9, 9, 9]])
    err = _expect_reject(lambda: eng2.continuation.writeback(1.0),
                         "空组(全填充)回写", 409)
    if err is not None:
        problems.append(err.detail)

    # 5) 主区变更不串改已锁组，且回写拒收；仅改初态（主区 GD）不判主区已变
    locked_snap = eng.continuation.view()
    eng.submit(2, [[1, 0.7, 0.5, 0.5]])
    after = eng.continuation.view()
    if not after["main_changed"]:
        problems.append("主区分片变更后 main_changed 应为真")
    for key in ("locked_final", "group_loss", "initial_grad", "branches"):
        if max_abs_diff(locked_snap[key], after[key]) > 1e-12:
            problems.append(f"主区变更串改了已锁组的 {key}")
    err = _expect_reject(lambda: eng.continuation.writeback(1.0),
                         "主区已变回写", 409)
    if err is not None:
        problems.append(err.detail)

    eng3 = ContinuationEngine(dim=1, initial=[2.0])
    eng3.submit(1, [[1, 0.5, 1.0, 1.0]])
    eng3.continuation.lock()
    eng3.continuation.write_branch(7, 1.0, [[1, 1.0, 0.0, 1.0]])
    eng3.apply_gd(0.3)
    if eng3.continuation.view()["main_changed"]:
        problems.append("仅改初态不应判为主区变更")
    wb = eng3.continuation.writeback(1.0)
    if abs(wb["locked_final"][0] - (0.5 * eng3.s0[0] + 1.0)) > 1e-12:
        problems.append("回写后锁定末态刷新错误")

    return Check("续写不变量：平移≤1e-12 / 撤支复原 / 全填充跳过 / 拒收保态 / 主区隔离",
                 not problems, "; ".join(problems) or "全部不变量与拒收路径成立")


def json_snapshot(obj: dict) -> str:
    import json
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, default=str)


def run_core_checks() -> list[Check]:
    return [
        check_canonical(),
        check_conformance_random(),
        check_padding_and_zero_shards(),
        check_delete_restore_random(),
        check_rejections(),
        check_dashboard_blank(),
        check_continuation_demo(),
        check_continuation_random(),
        check_continuation_invariants(),
    ]