"""门控线性递归层 · 分片训练核验引擎（零第三方依赖）。

语义约定（与任务边界样例严格一致）
----------------------------------
* 会话有维数 ``D`` 与有限初态 ``s0``（长度 D）。
* 每个整数片号 ``sid`` 对应一个**非空片**；片内步骤按提交顺序排列。
* 每一步为 ``(flag, gate, input, target)``：
  - ``flag ∈ {0,1}``；``flag=1`` 为有效步，``flag=0`` 为填充位，整条跳过，
    查片时该行状态与梯度一律出 0；
  - ``gate/input/target`` 为 D 维有限向量（D=1 时允许直接写标量）；
  - 仅对有效步强制 ``gate[d] ∈ [0,1]``；填充步的门控可以是任意有限值
    （边界样例中填充行门控为 9 即依赖此点）。
* 有效步按 ``(片号升序, 片内顺序)`` 串联：

      s_t = diag(g_t) · s_{t-1} + x_t,   s_{-1} = s0
      l_t = 1/2 · Σ_d (s_t[d] - y_t[d])²

  展示损失为**有效步均损** ``L̄ = (1/N) Σ_t l_t``，N 为有效步总数；
  所有展示梯度均为 ``∂L̄/∂参数``（边界样例中 1 号片首步门控梯度 -0.12
  正是均损梯度：总损失梯度 -0.24 / N=2）。

复杂度设计
----------
每片的有效步序列可压缩为一个仿射+二次摘要 ``Summary``：

* 前向：``s_out = P ⊙ s_in + q``，其中 ``P`` 为各门控累积乘积；
* 损失关于入态是二次型：
  ``L_sh(z) = 1/2 Σ_d (H_d z_d² + 2 b_d z_d + C2_d)``，
  因而 ``∂L_sh/∂z = H⊙z + b``。

摘要构成有序 monoid，复合为 O(D)。以片号为键的随机 Treap 每个节点保存
``左子树摘要 + 本片摘要 + 右子树摘要``：

* 交/换/删：O(D log M)；
* 交换两片：两次换片，O(D log M)；
* 更初态（单步 GD）：根摘要已就绪，O(D)；
* 查片：前缀/后缀摘要各 O(D log M)，再只对**本片**有效步做局部前向+
  反向，O(D·k)（k 为该片步数，定长下为常数）。

因此定长场景下这些操作不随片数 M 线性扫描全链；内存使用紧凑
``array('d')`` 存放数值。
"""

from __future__ import annotations

import math
import random
import sys
from array import array
from typing import Any, Optional

sys.setrecursionlimit(100_000)

# ---------------------------------------------------------------------------
# 拒收异常：任何非法输入 / 未知片 / 空步更新都抛出本异常，调用方不得改状态。
# ---------------------------------------------------------------------------


class RejectError(Exception):
    """操作被拒收；``status`` 为建议 HTTP 状态码。"""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ---------------------------------------------------------------------------
# 输入归一化与校验
# ---------------------------------------------------------------------------


def _finite_float(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RejectError(f"{what} 必须是有限数值，收到 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise RejectError(f"{what} 必须为有限数，收到 {value!r}")
    return result


def as_vector(raw: Any, dim: int, what: str) -> array:
    """把标量（仅 dim=1）或数值序列归一化为长度 dim 的 ``array('d')``。"""
    if isinstance(raw, bool):
        raise RejectError(f"{what} 必须是长度 {dim} 的有限数值向量")
    if isinstance(raw, (int, float)):
        if dim != 1:
            raise RejectError(f"{what} 维度为 {dim}，不能用标量 {raw!r}")
        return array("d", [_finite_float(raw, what)])
    if isinstance(raw, (list, tuple)):
        if len(raw) != dim:
            raise RejectError(
                f"{what} 长度为 {len(raw)}，与设定维数 {dim} 不一致"
            )
        return array("d", (_finite_float(v, what) for v in raw))
    raise RejectError(f"{what} 必须是数值或长度 {dim} 的数值数组")


def _parse_row(row: Any, dim: int, row_index: int):
    """解析单行步骤，返回 ``(flag, gate, input, target)``（均为 array）。"""
    where = f"第 {row_index + 1} 步"
    if isinstance(row, dict):
        flag = row.get("flag", row.get("f"))
        gate = row.get("gate", row.get("g"))
        inp = row.get("input", row.get("x"))
        target = row.get("target", row.get("y"))
    elif isinstance(row, (list, tuple)):
        if len(row) != 4:
            raise RejectError(
                f"{where} 必须是 [标志, 门控, 输入, 目标] 四元组，"
                f"实际长度 {len(row)}"
            )
        flag, gate, inp, target = row
    else:
        raise RejectError(
            f"{where} 必须是四元组 [flag, gate, input, target] 或对象"
        )

    if isinstance(flag, bool):
        flag = int(flag)
    if not isinstance(flag, int) or flag not in (0, 1):
        raise RejectError(f"{where} 标志必须是 0 或 1，收到 {flag!r}")

    g = as_vector(gate, dim, f"{where} 门控")
    x = as_vector(inp, dim, f"{where} 输入")
    y = as_vector(target, dim, f"{where} 目标")

    if flag == 1:
        for d in range(dim):
            if g[d] < 0.0 or g[d] > 1.0:
                raise RejectError(
                    f"{where} 为有效步，门控各分量必须 ∈ [0,1]，"
                    f"第 {d + 1} 维={g[d]!r}"
                )
    return flag, g, x, y


def parse_steps(raw_steps: Any, dim: int):
    """校验并扁平化一个非空片。

    返回 ``(flags: bytes, g: array('d'), x, y, k)``，数值按
    ``[步0维0..维D-1, 步1...]`` 行主序存放。
    """
    if not isinstance(raw_steps, list) or len(raw_steps) == 0:
        raise RejectError("分片内容必须是非空步骤列表（空片拒收）")
    k = len(raw_steps)
    flags = bytearray(k)
    g = array("d")
    x = array("d")
    y = array("d")
    for i, row in enumerate(raw_steps):
        flag, gv, xv, yv = _parse_row(row, dim, i)
        flags[i] = flag
        g.extend(gv)
        x.extend(xv)
        y.extend(yv)
    return bytes(flags), g, x, y, k


# ---------------------------------------------------------------------------
# 序列摘要 monoid
# ---------------------------------------------------------------------------


class Summary:
    """有序步骤序列的压缩摘要（所有向量长度均为 D，逐维独立）。

    * ``n``   : 有效步数；
    * ``P``   : 序列首尾门控累积乘积，``s_out = P ⊙ s_in + q``；
    * ``q``   : 仿射偏移；
    * ``H,b,C2`` : 序列自身损失（对入态 z）的二次型系数：
                   ``L_seq(z) = 1/2 Σ_d (H_d z_d² + 2 b_d z_d + C2_d)``。
    """

    __slots__ = ("n", "P", "q", "H", "b", "C2")

    def __init__(self, n: int, P: array, q: array, H: array, b: array, C2: array):
        self.n = n
        self.P = P
        self.q = q
        self.H = H
        self.b = b
        self.C2 = C2


def identity_summary(dim: int) -> Summary:
    one = array("d", [1.0]) * dim
    zero = array("d", [0.0]) * dim
    return Summary(0, one, zero, zero, zero, zero)


def step_summary(g: array, x: array, y: array, dim: int) -> Summary:
    """单个**有效**步的摘要：s = g⊙z + x，残差 r = x - y。"""
    r = array("d", (x[d] - y[d] for d in range(dim)))
    return Summary(
        1,
        array("d", g),  # P = g
        array("d", x),  # q = x
        array("d", (g[d] * g[d] for d in range(dim))),
        array("d", (g[d] * r[d] for d in range(dim))),
        array("d", (r[d] * r[d] for d in range(dim))),
    )


def compose(a: Summary, b: Summary, dim: int) -> Summary:
    """复合 ``A`` 后接 ``B``（均按时间顺序），返回新摘要。"""
    P = array("d", (a.P[d] * b.P[d] for d in range(dim)))
    q = array("d", (b.q[d] + b.P[d] * a.q[d] for d in range(dim)))
    H = array(
        "d",
        (a.H[d] + a.P[d] * a.P[d] * b.H[d] for d in range(dim)),
    )
    bb = array(
        "d",
        (
            a.b[d] + a.P[d] * (b.H[d] * a.q[d] + b.b[d])
            for d in range(dim)
        ),
    )
    c2 = array(
        "d",
        (
            a.C2[d]
            + b.H[d] * a.q[d] * a.q[d]
            + 2.0 * a.q[d] * b.b[d]
            + b.C2[d]
            for d in range(dim)
        ),
    )
    return Summary(a.n + b.n, P, q, H, bb, c2)


# ---------------------------------------------------------------------------
# 分片与 Treap
# ---------------------------------------------------------------------------


class Shard:
    __slots__ = ("sid", "flags", "g", "x", "y", "k", "valid_n", "summary")

    def __init__(self, sid: int, flags: bytes, g: array, x: array, y: array,
                 k: int, valid_n: int, summary: Summary):
        self.sid = sid
        self.flags = flags
        self.g = g
        self.x = x
        self.y = y
        self.k = k
        self.valid_n = valid_n
        self.summary = summary


class Node:
    __slots__ = ("sid", "shard", "left", "right", "prio", "agg")

    def __init__(self, sid: int, shard: Shard, prio: int):
        self.sid = sid
        self.shard = shard
        self.left: Optional[Node] = None
        self.right: Optional[Node] = None
        self.prio = prio
        self.agg: Summary = shard.summary


def _pull(engine: "Engine", node: Node) -> None:
    """重算节点子树摘要 = 左 agg + 本片摘要 + 右 agg（严格片号序）。"""
    if node.left is None and node.right is None:
        node.agg = node.shard.summary
        return
    left_agg = node.left.agg if node.left is not None else engine.identity
    right_agg = node.right.agg if node.right is not None else engine.identity
    middle = compose(left_agg, node.shard.summary, engine.dim)
    node.agg = compose(middle, right_agg, engine.dim)


def _rotate_right(engine: "Engine", y: Node) -> Node:
    x = y.left
    y.left = x.right
    x.right = y
    _pull(engine, y)
    _pull(engine, x)
    return x


def _rotate_left(engine: "Engine", x: Node) -> Node:
    y = x.right
    x.right = y.left
    y.left = x
    _pull(engine, x)
    _pull(engine, y)
    return y


def _insert(engine: "Engine", node: Optional[Node], sid: int,
            shard: Shard) -> Node:
    """按键插入；键已存在则原地替换该片（用于换片/交换）。"""
    if node is None:
        return Node(sid, shard, engine.rng.getrandbits(64))
    if sid == node.sid:
        node.shard = shard
        _pull(engine, node)
        return node
    if sid < node.sid:
        node.left = _insert(engine, node.left, sid, shard)
        if node.left.prio > node.prio:
            node = _rotate_right(engine, node)
    else:
        node.right = _insert(engine, node.right, sid, shard)
        if node.right.prio > node.prio:
            node = _rotate_left(engine, node)
    _pull(engine, node)
    return node


def _merge(engine: "Engine", a: Optional[Node], b: Optional[Node]) -> Optional[Node]:
    if a is None:
        return b
    if b is None:
        return a
    if a.prio > b.prio:
        a.right = _merge(engine, a.right, b)
        _pull(engine, a)
        return a
    b.left = _merge(engine, a, b.left)
    _pull(engine, b)
    return b


def _erase(engine: "Engine", node: Optional[Node], sid: int):
    if node is None:
        return None, False
    if sid < node.sid:
        node.left, ok = _erase(engine, node.left, sid)
        _pull(engine, node)
        return node, ok
    if sid > node.sid:
        node.right, ok = _erase(engine, node.right, sid)
        _pull(engine, node)
        return node, ok
    return _merge(engine, node.left, node.right), True


# ---------------------------------------------------------------------------
# 核验引擎
# ---------------------------------------------------------------------------


class Engine:
    def __init__(self, dim: int = 1, initial: Any = None, seed: int = 20261210):
        self.rng = random.Random(seed)
        self.root: Optional[Node] = None
        self.shard_count = 0
        self._configure(dim, initial if initial is not None else [0.0] * dim,
                        clear_shards=True)

    def _configure(self, dim: Any, initial: Any, clear_shards: bool) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        if clear_shards:
            self.root = None
            self.shard_count = 0

    # -- 会话配置 -----------------------------------------------------------

    def reset_session(self, dim: int, initial: Any) -> dict:
        """设维数 + 有限初态并重置（维数变化会清空已交分片）。"""
        # 先全部校验，再落状态，保证拒收时现态保持。
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise RejectError("维数必须是正整数")
        if dim < 1 or dim > 4096:
            raise RejectError("维数必须在 1..4096 之间")
        s0 = as_vector(initial, dim, "初态")
        self.dim = dim
        self.s0 = s0
        self.identity = identity_summary(dim)
        self.root = None
        self.shard_count = 0
        return self.dashboard()

    def reset_initial(self, initial: Any) -> dict:
        """仅重置初态（维数与分片保持不变）。"""
        s0 = as_vector(initial, self.dim, "初态")
        self.s0 = s0
        return self.dashboard()

    # -- 分片变更 -----------------------------------------------------------

    def _make_shard(self, sid: int, raw_steps: Any) -> Shard:
        flags, g, x, y, k = parse_steps(raw_steps, self.dim)
        summary = self._summarize(flags, g, x, y, k)
        valid_n = sum(1 for f in flags if f == 1)
        return Shard(sid, flags, g, x, y, k, valid_n, summary)

    def _summarize(self, flags: bytes, g: array, x: array, y: array,
                   k: int) -> Summary:
        acc = self.identity
        d = self.dim
        for i in range(k):
            if flags[i] != 1:
                continue
            off = i * d
            gs = array("d", g[off:off + d])
            xs = array("d", x[off:off + d])
            ys = array("d", y[off:off + d])
            acc = compose(acc, step_summary(gs, xs, ys, d), d)
        return acc

    def find_node(self, sid: int) -> Optional[Node]:
        node = self.root
        while node is not None:
            if sid == node.sid:
                return node
            node = node.left if sid < node.sid else node.right
        return None

    def submit(self, sid: int, raw_steps: Any) -> dict:
        """交片：按整数片号新增非空片；片号已存在则拒收。"""
        self._check_sid(sid)
        if self.find_node(sid) is not None:
            raise RejectError(
                f"片号 {sid} 已存在；交片用于新增，覆盖请使用换片", 409
            )
        shard = self._make_shard(sid, raw_steps)  # 校验通过后才动树
        self.root = _insert(self, self.root, sid, shard)
        self.shard_count += 1
        return self.dashboard()

    def replace(self, sid: int, raw_steps: Any) -> dict:
        """换片：整体替换已存在片号的内容；未知片号拒收。"""
        self._check_sid(sid)
        if self.find_node(sid) is None:
            raise RejectError(f"未知片号 {sid}，换片拒收且现态保持", 404)
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        return self.dashboard()

    def upsert(self, sid: int, raw_steps: Any) -> dict:
        """交/换合一：存在即替换，不存在即新增。"""
        self._check_sid(sid)
        existed = self.find_node(sid) is not None
        shard = self._make_shard(sid, raw_steps)
        self.root = _insert(self, self.root, sid, shard)
        if not existed:
            self.shard_count += 1
        return self.dashboard()

    def delete(self, sid: int) -> dict:
        """删片：删除已存在片；删未知片拒收并保现态。"""
        self._check_sid(sid)
        if self.find_node(sid) is None:
            raise RejectError(f"未知片号 {sid}，删片拒收且现态保持", 404)
        self.root, ok = _erase(self, self.root, sid)
        if not ok:  # 理论不可达
            raise RejectError(f"片号 {sid} 删除失败", 404)
        self.shard_count -= 1
        return self.dashboard()

    def swap(self, a: int, b: int) -> dict:
        """交换两个已存在片号的内容（片号键不变，串联顺序随片号）。"""
        self._check_sid(a)
        self._check_sid(b)
        if a == b:
            return self.dashboard()
        na = self.find_node(a)
        nb = self.find_node(b)
        if na is None or nb is None:
            missing = a if na is None else b
            raise RejectError(
                f"交换需要两个均存在的片号，未知片号 {missing}", 404
            )
        shard_a = na.shard
        shard_b = nb.shard
        # 两次按键替换，路径摘要各自重算，复杂度 O(D log M)。
        self.root = _insert(self, self.root, a, shard_b)
        self.root = _insert(self, self.root, b, shard_a)
        return self.dashboard()

    @staticmethod
    def _check_sid(sid: Any) -> None:
        if isinstance(sid, bool) or not isinstance(sid, int):
            raise RejectError("片号必须是整数")
        if sid < -2 ** 53 or sid > 2 ** 53:
            raise RejectError("片号超出安全整数范围")

    # -- 汇总与梯度 ---------------------------------------------------------

    def root_summary(self) -> Summary:
        return self.root.agg if self.root is not None else self.identity

    def loss_and_initial_grad(self):
        """返回 ``(均损 or None, 初态均梯度 array or None, 有效步数 N)``。"""
        root = self.root_summary()
        n = root.n
        if n == 0:
            return None, None, 0
        d = self.dim
        s = self.s0
        total = 0.0
        grad = array("d", [0.0]) * d
        for i in range(d):
            z = s[i]
            quad = root.H[i] * z * z + 2.0 * root.b[i] * z + root.C2[i]
            total += 0.5 * quad
            grad[i] = (root.H[i] * z + root.b[i]) / n
        return total / n, grad, n

    def dashboard(self) -> dict:
        avg, grad, n = self.loss_and_initial_grad()
        return {
            "dim": self.dim,
            "initial": list(self.s0),
            "initial_grad": None if grad is None else list(grad),
            "avg_loss": avg,
            "valid_steps": n,
            "shard_count": self.shard_count,
        }

    def apply_gd(self, lr: Any) -> dict:
        """按正步长做**单步**梯度下降更新初态：s0 ← s0 - lr·∂L̄/∂s0。

        无有效步（空步更新）或步长非法时拒收，现态保持。
        """
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise RejectError("梯度下降步长必须是正数")
        step = float(lr)
        if not math.isfinite(step) or step <= 0.0:
            raise RejectError("梯度下降步长必须是有限正数")
        _, grad, n = self.loss_and_initial_grad()
        if n == 0 or grad is None:
            raise RejectError("当前无有效步，空步更新拒收，初态保持", 409)
        for i in range(self.dim):
            self.s0[i] = self.s0[i] - step * grad[i]
        return self.dashboard()

    # -- 列表与查片 ---------------------------------------------------------

    def shard_meta_list(self) -> list:
        out = []
        stack = []
        node = self.root
        while node is not None or stack:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append({
                "sid": node.sid,
                "steps": node.shard.k,
                "valid_steps": node.shard.valid_n,
            })
            node = node.right
        return out

    def state_view(self) -> dict:
        data = self.dashboard()
        data["shards"] = self.shard_meta_list()
        return data

    def prefix_summary(self, key: int) -> Summary:
        """所有片号 < key 的有效步按序复合摘要。"""
        return self._prefix(self.root, key)

    def _prefix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid < key:
            left_agg = node.left.agg if node.left is not None else self.identity
            middle = compose(left_agg, node.shard.summary, self.dim)
            return compose(middle, self._prefix(node.right, key), self.dim)
        return self._prefix(node.left, key)

    def suffix_summary(self, key: int) -> Summary:
        """所有片号 > key 的有效步按序复合摘要（边界为该片末有效步输出）。"""
        return self._suffix(self.root, key)

    def _suffix(self, node: Optional[Node], key: int) -> Summary:
        if node is None:
            return self.identity
        if node.sid > key:
            left_tail = self._suffix(node.left, key)
            middle = compose(left_tail, node.shard.summary, self.dim)
            right_agg = node.right.agg if node.right is not None else self.identity
            return compose(middle, right_agg, self.dim)
        return self._suffix(node.right, key)

    def inspect(self, sid: int) -> dict:
        """查片：逐行返回状态与门控/输入梯度（均为均损梯度）。

        填充行（flag=0）状态与梯度全部为 0。
        """
        self._check_sid(sid)
        node = self.find_node(sid)
        if node is None:
            raise RejectError(f"未知片号 {sid}，无法查片", 404)
        shard = node.shard
        d = self.dim
        total_n = self.root_summary().n

        pre = self.prefix_summary(sid)
        z = array("d", (pre.P[i] * self.s0[i] + pre.q[i] for i in range(d)))

        rows: list[dict] = []
        valid_records: list[dict] = []
        cur = array("d", z)  # 本片第一个有效步之前的状态

        for i in range(shard.k):
            off = i * d
            gv = array("d", shard.g[off:off + d])
            xv = array("d", shard.x[off:off + d])
            yv = array("d", shard.y[off:off + d])
            base = {
                "index": i,
                "flag": shard.flags[i],
                "gate": list(gv),
                "input": list(xv),
                "target": list(yv),
            }
            if shard.flags[i] == 0:
                # 填充位跳过：状态与梯度出 0。
                base.update({
                    "valid": False,
                    "state": [0.0] * d,
                    "gate_grad": [0.0] * d,
                    "input_grad": [0.0] * d,
                })
                rows.append(base)
                continue

            s_out = array("d", (gv[t] * cur[t] + xv[t] for t in range(d)))
            rec = {
                **base,
                "valid": True,
                "state": list(s_out),
                "gate_grad": None,
                "input_grad": None,
                "_s": s_out,
                "_g": gv,
                "_y": yv,
            }
            rows.append(rec)
            valid_records.append(rec)
            cur = s_out

        result = {
            "sid": sid,
            "dim": d,
            "total_steps": shard.k,
            "valid_steps": len(valid_records),
            "global_valid_steps": total_n,
            "incoming": list(z),
            "outgoing": None,
            "rows": rows,
        }

        if not valid_records:
            return result

        last = valid_records[-1]
        w = last["_s"]
        y_last = last["_y"]
        suf = self.suffix_summary(sid)
        # δ_k = [(s_k - y_k) + ∂L_down/∂w] / N，其中
        # ∂L_down/∂w = H_suf⊙w + b_suf（下游损失和对本片输出 w 的梯度）。
        delta = array(
            "d",
            (
                (w[t] - y_last[t] + suf.H[t] * w[t] + suf.b[t]) / total_n
                for t in range(d)
            ),
        )

        for j in range(len(valid_records) - 1, -1, -1):
            rec = valid_records[j]
            s_prev = z if j == 0 else valid_records[j - 1]["_s"]
            rec["gate_grad"] = [delta[t] * s_prev[t] for t in range(d)]
            rec["input_grad"] = [delta[t] for t in range(d)]
            if j > 0:
                prev = valid_records[j - 1]
                sp = prev["_s"]
                yp = prev["_y"]
                gj = rec["_g"]
                # δ_{j-1} = (s_{j-1}-y_{j-1})/N + g_j ⊙ δ_j
                delta = array(
                    "d",
                    (
                        (sp[t] - yp[t]) / total_n + gj[t] * delta[t]
                        for t in range(d)
                    ),
                )

        result["outgoing"] = list(w)
        for rec in valid_records:
            for key in ("_s", "_g", "_y"):
                del rec[key]
        return result


# ---------------------------------------------------------------------------
# 任务边界样例（题面给出的数值场景）
# ---------------------------------------------------------------------------

CANONICAL = {
    "dim": 1,
    "initial": [2.0],
    # 刻意先交 2 号、再交 1 号（乱序到达）；1 号片含一个填充行。
    "operations": [
        ("submit", 2, [[1, 0.8, -1, 2]]),
        ("submit", 1, [[1, 0.5, 1, 1], [0, 9, 9, -9]]),
    ],
}


def load_canonical(engine: Engine) -> dict:
    """在给定引擎上复现题面边界样例，返回 GET /api/state 式完整视图。"""
    engine.reset_session(CANONICAL["dim"], CANONICAL["initial"])
    for op, sid, steps in CANONICAL["operations"]:
        getattr(engine, op)(sid, steps)
    return engine.state_view()
