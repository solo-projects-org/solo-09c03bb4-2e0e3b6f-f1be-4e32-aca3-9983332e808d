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


def run_core_checks() -> list[Check]:
    return [
        check_canonical(),
        check_conformance_random(),
        check_padding_and_zero_shards(),
        check_delete_restore_random(),
        check_rejections(),
        check_dashboard_blank(),
    ]
