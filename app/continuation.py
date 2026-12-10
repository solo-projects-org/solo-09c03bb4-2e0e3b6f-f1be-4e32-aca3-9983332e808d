"""前缀续写区（共享前缀续写 / 分支续写）核验引擎。

背景
----
主区（``app.engine`` 中的分片 Treap）在做**填充与悬殊分值**续写时，直接把
续写步串进主链会污染梯度与均损；改动主区前缀还会连带改写已经回写的结果。
本模块在**完全兼容原接口**的前提下，新增一个独立的“前缀续写区”：

* 主区存在有效步时，可把当前有效链末态**锁定为共享前缀**，建立续写组；
  锁定是对当时主区的快照，之后主区的任何交/换/删/交换都**不会改动已锁组**。
* 按整数支号向组内**写入 / 撤回**分支：每支是“有限分值 + 与主区原格式一致
  的非空步骤（可含 flag=0 填充）”。全填充支（无有效步）允许写入但不参与
  加权（显示权重 0、均损为空），即“全填充支跳过”。
* 有效支按分值做**自然指数归一（softmax）**赋权
  ``w_i = exp(s_i) / Σ_j exp(s_j)``，组损为各支均损的加权和；分值全体
  同加常数不改变权重（softmax 平移不变）。
* 显示：锁定末态、各支权重与均损、组损、以及对初态 s₀ 的梯度；无有效支时
  这些量留空（``null``）。
* 仅当**主区自锁组以来未变**时，才允许按正步长沿该梯度回写初态，并以新初态
  递推刷新锁定末态；未锁、空前缀、主区已变、空组回写、重号、未知支及任何
  非法输入一律拒收并保持现态。

复杂度
------
分支同样存放在以支号为键的随机 Treap 中，节点保存带“分值移位”的聚合：

* ``shift`` 为该子树的最大分值，指数项统一存 ``exp(s - shift)``，避免大
  分值溢出；组合 O(D)，与主区摘要 monoid 同构。
* 写 / 撤支：O(D log B)；回写：根聚合 O(D)，与支数 B 无关；
  列表展示为 O(B)（仅展示需要）。
"""

from __future__ import annotations

import math
import random
from array import array
from typing import Any, Optional

from .engine import RejectError, Shard, Summary


# ---------------------------------------------------------------------------
# 分支与分值聚合
# ---------------------------------------------------------------------------


class Branch:
    """一支续写：分值 + 与主区同格式的非空步骤（解析后紧凑存放）。"""

    __slots__ = ("bid", "score", "shard", "valid_n")

    def __init__(self, bid: int, score: float, shard: Shard):
        self.bid = bid
        self.score = score
        self.shard = shard
        self.valid_n = shard.valid_n


class BranchAgg:
    """分支 Treap 子树聚合（逐维独立，所有向量长度 D）。

    支 ``i`` 的均损对锁定末态 ``z`` 是二次型：

        L̄_i(z) = 1/(2n_i) Σ_d (H_i z² + 2 b_i z + C2_i)
        ∂L̄_i/∂z[d] = (H_i[d] z[d] + b_i[d]) / n_i

    对有效支集合取 ``shift = max s_i``、加权因子 ``wf_i = exp(s_i-shift)``，
    保存可加系数（全填充支不进聚合）：

    * ``Q2[d] = Σ wf_i · H_i[d]/(2 n_i)``
    * ``Q1[d] = Σ wf_i · b_i[d]/n_i``
    * ``Q0[d] = Σ wf_i · C2_i[d]/(2 n_i)``
    * ``e    = Σ wf_i``（恒为正且不溢出）
    * ``n1`` 为有效支有效步总数、``cnt`` 为有效支数。

    还原 softmax 权重 ``w_i = wf_i / e``；组损
    ``G(z) = (1/e) Σ_d (Q2 z² + Q1 z + Q0)``，
    组梯度 ``∂G/∂z = (1/e)(2 Q2⊙z + Q1)``。
    """

    __slots__ = ("shift", "e", "Q2", "Q1", "Q0", "n1", "cnt")

    def __init__(self, shift: float, e: float, Q2: array, Q1: array,
                 Q0: array, n1: int, cnt: int):
        self.shift = shift
        self.e = e
        self.Q2 = Q2
        self.Q1 = Q1
        self.Q0 = Q0
        self.n1 = n1
        self.cnt = cnt


def _self_agg(branch: Branch, dim: int) -> Optional[BranchAgg]:
    """单支自身聚合；全填充支返回 ``None``（不参与加权）。"""
    shard = branch.shard
    if shard.valid_n == 0:
        return None
    n = shard.summary.n
    q2 = array("d", (shard.summary.H[d] / (2.0 * n) for d in range(dim)))
    q1 = array("d", (shard.summary.b[d] / n for d in range(dim)))
    q0 = array("d", (shard.summary.C2[d] / (2.0 * n) for d in range(dim)))
    return BranchAgg(branch.score, 1.0, q2, q1, q0, n, 1)


def _combine_agg(a: Optional[BranchAgg], b: Optional[BranchAgg],
                 dim: int) -> Optional[BranchAgg]:
    """两个子树聚合的可加组合；空（全填充/空子树）返回另一侧。"""
    if a is None:
        return b
    if b is None:
        return a
    shift = a.shift if a.shift >= b.shift else b.shift
    ka = math.exp(a.shift - shift)
    kb = math.exp(b.shift - shift)

    def mix(va: array, vb: array) -> array:
        return array("d", (ka * va[d] + kb * vb[d] for d in range(dim)))

    return BranchAgg(
        shift,
        ka * a.e + kb * b.e,
        mix(a.Q2, b.Q2),
        mix(a.Q1, b.Q1),
        mix(a.Q0, b.Q0),
        a.n1 + b.n1,
        a.cnt + b.cnt,
    )


# ---------------------------------------------------------------------------
# 分支 Treap
# ---------------------------------------------------------------------------


class BNode:
    __slots__ = ("bid", "branch", "left", "right", "prio", "agg")

    def __init__(self, branch: Branch, prio: int, dim: int):
        self.bid = branch.bid
        self.branch = branch
        self.left: Optional[BNode] = None
        self.right: Optional[BNode] = None
        self.prio = prio
        self.agg: Optional[BranchAgg] = _self_agg(branch, dim)


def _bpull(store: "ContinuationStore", node: BNode) -> None:
    dim = store.dim
    agg = _self_agg(node.branch, dim)
    if node.left is not None:
        agg = _combine_agg(node.left.agg, agg, dim)
    if node.right is not None:
        agg = _combine_agg(agg, node.right.agg, dim)
    node.agg = agg


def _binsert(store: "ContinuationStore", node: Optional[BNode],
             branch: Branch) -> BNode:
    if node is None:
        return BNode(branch, store.rng.getrandbits(64), store.dim)
    if branch.bid == node.bid:
        # 调用方已保证重号拒收；走到这里属于内部错误。
        raise RejectError(f"支号 {branch.bid} 已存在（重号拒收）", 409)
    if branch.bid < node.bid:
        node.left = _binsert(store, node.left, branch)
        if node.left.prio > node.prio:
            y = node
            x = node.left
            y.left = x.right
            x.right = y
            _bpull(store, y)
            _bpull(store, x)
            return x
    else:
        node.right = _binsert(store, node.right, branch)
        if node.right.prio > node.prio:
            x = node
            y = node.right
            x.right = y.left
            y.left = x
            _bpull(store, x)
            _bpull(store, y)
            return y
    _bpull(store, node)
    return node


def _bmerge(store: "ContinuationStore", a: Optional[BNode],
            b: Optional[BNode]) -> Optional[BNode]:
    if a is None:
        return b
    if b is None:
        return a
    if a.prio > b.prio:
        a.right = _bmerge(store, a.right, b)
        _bpull(store, a)
        return a
    b.left = _bmerge(store, a, b.left)
    _bpull(store, b)
    return b


def _berase(store: "ContinuationStore", node: Optional[BNode],
            bid: int):
    if node is None:
        return None, False
    if bid < node.bid:
        node.left, ok = _berase(store, node.left, bid)
        _bpull(store, node)
        return node, ok
    if bid > node.bid:
        node.right, ok = _berase(store, node.right, bid)
        _bpull(store, node)
        return node, ok
    return _bmerge(store, node.left, node.right), True


# ---------------------------------------------------------------------------
# 续写组存储
# ---------------------------------------------------------------------------


class ContinuationStore:
    """前缀续写区：至多一个已锁续写组，组内为支号 Treap。"""

    def __init__(self, engine: "ContinuationEngine"):
        self.engine = engine
        self.dim = engine.dim
        self.rng = random.Random(engine.rng.getrandbits(64))
        self.root: Optional[BNode] = None
        self.branch_count = 0
        # 锁组快照
        self.locked = False
        self.lock_revision: Optional[int] = None
        self.prefix_summary: Optional[Summary] = None
        self.locked_z: Optional[array] = None

    # -- 工具 ---------------------------------------------------------------

    @staticmethod
    def _check_bid(bid: Any) -> None:
        if isinstance(bid, bool) or not isinstance(bid, int):
            raise RejectError("支号必须是整数")
        if bid < -2 ** 53 or bid > 2 ** 53:
            raise RejectError("支号超出安全整数范围")

    @staticmethod
    def _check_score(score: Any) -> float:
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise RejectError("分支分值必须是有限数值")
        value = float(score)
        if not math.isfinite(value):
            raise RejectError("分支分值必须有限（拒绝 NaN/Inf）")
        return value

    def find(self, bid: int) -> Optional[BNode]:
        node = self.root
        while node is not None:
            if bid == node.bid:
                return node
            node = node.left if bid < node.bid else node.right
        return None

    def _require_locked(self) -> None:
        if not self.locked or self.locked_z is None:
            raise RejectError("前缀续写区尚未锁组，操作拒收且现态保持", 409)

    def _inorder(self) -> list[BNode]:
        out: list[BNode] = []
        stack: list[BNode] = []
        node = self.root
        while node is not None or stack:
            while node is not None:
                stack.append(node)
                node = node.left
            node = stack.pop()
            out.append(node)
            node = node.right
        return out

    # -- 锁组 / 解锁 ---------------------------------------------------------

    def lock(self) -> dict:
        """以当前主区有效链建立续写组，快照前缀摘要与锁定末态。"""
        if self.locked:
            raise RejectError("续写组已锁定；请先解锁再重新锁组", 409)
        eng = self.engine
        prefix = eng.root_summary()
        if prefix.n == 0:
            raise RejectError("主区无有效步，空前缀不能锁组", 409)
        self.dim = eng.dim
        self.prefix_summary = prefix
        self.lock_revision = eng.revision
        self.locked_z = array(
            "d",
            (prefix.P[d] * eng.s0[d] + prefix.q[d] for d in range(self.dim)),
        )
        self.locked = True
        return self.view()

    def unlock(self) -> dict:
        """解锁并清空续写组（主区不受影响）。"""
        self.root = None
        self.branch_count = 0
        self.locked = False
        self.lock_revision = None
        self.prefix_summary = None
        self.locked_z = None
        return {"locked": False, "branch_count": 0, "branches": []}

    def reset(self) -> None:
        """会话重置（维数可能变化）时整体清空续写区。"""
        self.dim = self.engine.dim
        self.unlock()

    # -- 写 / 撤支 -----------------------------------------------------------

    def write_branch(self, bid: Any, score: Any, raw_steps: Any) -> dict:
        self._require_locked()
        self._check_bid(bid)
        value = self._check_score(score)
        if self.find(bid) is not None:
            raise RejectError(f"支号 {bid} 已存在，重号写入拒收且现态保持", 409)
        # 复用主区同一套校验/解析（原格式非空步骤、填充规则、门控范围）。
        shard = self.engine._make_shard(bid, raw_steps)
        branch = Branch(bid, value, shard)
        self.root = _binsert(self, self.root, branch)
        self.branch_count += 1
        return self.compact_view()

    def withdraw_branch(self, bid: Any) -> dict:
        self._require_locked()
        self._check_bid(bid)
        if self.find(bid) is None:
            raise RejectError(f"未知支号 {bid}，撤支拒收且现态保持", 404)
        self.root, ok = _berase(self, self.root, bid)
        if not ok:  # 理论不可达
            raise RejectError(f"支号 {bid} 撤回失败", 404)
        self.branch_count -= 1
        return self.compact_view()

    # -- 组视图（锁定末态、支权重与均损、组损、初态梯度）---------------------

    def _group_metrics(self) -> dict:
        """只依赖根聚合与锁定 z 的 O(D) 组量（不遍历支树，热路径用）。"""
        if not self.locked or self.locked_z is None:
            return {"locked": False, "group_loss": None,
                    "group_grad_locked": None, "initial_grad": None,
                    "softmax_denominator": None}
        d = self.dim
        z = self.locked_z
        root_agg = self.root.agg if self.root is not None else None
        out = {
            "locked": True,
            "dim": d,
            "branch_count": self.branch_count,
            "valid_branch_count": root_agg.cnt if root_agg is not None else 0,
            "skipped_branch_count": self.branch_count -
            (root_agg.cnt if root_agg is not None else 0),
            "lock_revision": self.lock_revision,
            "main_revision": self.engine.revision,
            "main_changed": self.lock_revision != self.engine.revision,
            "prefix_valid_steps": self.prefix_summary.n,
            "locked_final": list(z),
            "softmax_denominator": None,
            "group_loss": None,
            "group_grad_locked": None,
            "initial_grad": None,
        }
        if root_agg is not None and root_agg.cnt > 0:
            shift = root_agg.shift
            E = root_agg.e
            try:
                out["softmax_denominator"] = E * math.exp(shift)
            except OverflowError:
                out["softmax_denominator"] = None
            group_loss = 0.0
            grad_z = array("d", [0.0]) * d
            for t in range(d):
                q2 = root_agg.Q2[t] / E
                q1 = root_agg.Q1[t] / E
                q0 = root_agg.Q0[t] / E
                group_loss += q2 * z[t] * z[t] + q1 * z[t] + q0
                grad_z[t] = 2.0 * q2 * z[t] + q1
            out["group_loss"] = group_loss
            out["group_grad_locked"] = list(grad_z)
            prefix = self.prefix_summary
            assert prefix is not None
            out["initial_grad"] = [prefix.P[t] * grad_z[t] for t in range(d)]
        return out

    def compact_view(self) -> dict:
        """写/撤/回写热路径返回：O(D) 组量，不含 O(B) 支明细列表。"""
        return self._group_metrics()

    def _branch_endpoint(self, branch: Branch) -> list[float]:
        """该支最后一个有效步的输出状态（对锁定末态 z 递推；全填充为 z）。"""
        z = self.locked_z
        d = self.dim
        cur = array("d", z)
        shard = branch.shard
        for i in range(shard.k):
            if shard.flags[i] != 1:
                continue
            off = i * d
            cur = array(
                "d",
                (shard.g[off + t] * cur[t] + shard.x[off + t]
                 for t in range(d)),
            )
        return list(cur)

    def view(self) -> dict:
        """完整视图：O(D) 组量 + O(B) 支明细（仅列表/查组展示使用）。"""
        if not self.locked or self.locked_z is None:
            return {"locked": False, "branch_count": 0,
                    "valid_branch_count": 0, "skipped_branch_count": 0,
                    "branches": []}
        d = self.dim
        z = self.locked_z
        nodes = self._inorder()
        root_agg = self.root.agg if self.root is not None else None
        out = self._group_metrics()

        branches = []
        for node in nodes:
            branch = node.branch
            n = branch.valid_n
            if n == 0:
                weight = 0.0
                avg_loss = None
            else:
                assert root_agg is not None
                weight = math.exp(branch.score - root_agg.shift) / root_agg.e
                sm = branch.shard.summary
                total = 0.0
                for t in range(d):
                    total += 0.5 * (sm.H[t] * z[t] * z[t]
                                    + 2.0 * sm.b[t] * z[t] + sm.C2[t])
                avg_loss = total / n
            branches.append({
                "bid": branch.bid,
                "score": branch.score,
                "steps": branch.shard.k,
                "valid_steps": n,
                "skipped": n == 0,
                "weight": weight,
                "avg_loss": avg_loss,
                "endpoint": self._branch_endpoint(branch),
            })
        out["branches"] = branches
        return out

    # -- 回写 ---------------------------------------------------------------

    def refresh_locked_final(self) -> None:
        """主区未变时，按当前（可能已被回写更新的）s0 递推刷新锁定末态。"""
        prefix = self.prefix_summary
        assert prefix is not None and self.locked_z is not None
        s0 = self.engine.s0
        self.locked_z = array(
            "d",
            (prefix.P[t] * s0[t] + prefix.q[t] for t in range(self.dim)),
        )

    def writeback(self, lr: Any) -> dict:
        """主区未变且存在有效支时，按正步长沿组梯度回写初态并刷新锁定态。"""
        self._require_locked()
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise RejectError("回写步长必须是正数")
        step = float(lr)
        if not math.isfinite(step) or step <= 0.0:
            raise RejectError("回写步长必须是有限正数")
        if self.lock_revision != self.engine.revision:
            raise RejectError("主区自锁组以来已变化，回写拒收且现态保持", 409)
        agg = self.root.agg if self.root is not None else None
        if agg is None or agg.cnt == 0:
            raise RejectError("组内无有效支（空组/全填充），回写拒收且现态保持",
                              409)
        # 直接由根聚合 O(D) 计算 ∂G/∂s0，不遍历支树（回写不随支数变慢）。
        d = self.dim
        z = self.locked_z
        E = agg.e
        grad = array("d", [0.0]) * d
        prefix = self.prefix_summary
        assert prefix is not None and z is not None
        for t in range(d):
            grad_z_t = (2.0 * agg.Q2[t] * z[t] + agg.Q1[t]) / E
            grad[t] = prefix.P[t] * grad_z_t
        s0 = self.engine.s0
        for t in range(d):
            s0[t] = s0[t] - step * grad[t]
        # 自锁定末态递推刷新（分支树不变：聚合系数只依赖支内步骤与分值）。
        self.refresh_locked_final()
        return self.compact_view()


# ---------------------------------------------------------------------------
# 带修订号的会话引擎：主区分片变更自增修订号，供“主区是否已变”判定
# ---------------------------------------------------------------------------


class ContinuationEngine:
    """组合主区 :class:`~app.engine.Engine` 与前缀续写区的会话引擎。

    对外暴露主区 Engine 的全部原有方法与属性（接口完全兼容），并额外提供
    ``continuation`` 续写区与修订号 ``revision``。任何主区分片结构变更
    （交/换/删/upsert/交换）都会令 ``revision`` 自增；仅改初态
    （reset_initial / 主区 GD / 续写回写）不动修订号。
    """

    def __init__(self, dim: int = 1, initial: Any = None,
                 seed: int = 20261210):
        from .engine import Engine
        self._engine = Engine(
            dim=dim,
            initial=initial if initial is not None else [0.0] * dim,
            seed=seed,
        )
        self.revision = 0
        self.continuation = ContinuationStore(self)

    # 主区常用属性代理 -------------------------------------------------------

    @property
    def dim(self) -> int:
        return self._engine.dim

    @property
    def s0(self) -> array:
        return self._engine.s0

    @property
    def rng(self) -> random.Random:
        return self._engine.rng

    @property
    def root(self):
        return self._engine.root

    @property
    def shard_count(self) -> int:
        return self._engine.shard_count

    def __getattr__(self, name: str):
        # 仅在常规属性查找失败时代理到主区引擎（方法与其余属性）。
        return getattr(self._engine, name)

    # 会话配置：重置清空续写区；仅改初态不清组、不动修订号 -------------------

    def reset_session(self, dim: int, initial: Any) -> dict:
        view = self._engine.reset_session(dim, initial)
        self.revision = 0
        self.continuation.reset()
        return view

    def reset_initial(self, initial: Any) -> dict:
        return self._engine.reset_initial(initial)

    # 主区分片结构变更：先校验后落状态，落状态同时自增修订号 -----------------

    def submit(self, sid: int, raw_steps: Any) -> dict:
        view = self._engine.submit(sid, raw_steps)
        self.revision += 1
        return view

    def replace(self, sid: int, raw_steps: Any) -> dict:
        view = self._engine.replace(sid, raw_steps)
        self.revision += 1
        return view

    def upsert(self, sid: int, raw_steps: Any) -> dict:
        view = self._engine.upsert(sid, raw_steps)
        self.revision += 1
        return view

    def delete(self, sid: int) -> dict:
        view = self._engine.delete(sid)
        self.revision += 1
        return view

    def swap(self, a: int, b: int) -> dict:
        view = self._engine.swap(a, b)
        self.revision += 1
        return view

    def apply_gd(self, lr: Any) -> dict:
        # 主区自身 GD 只改初态、不改分片结构，不动修订号。
        return self._engine.apply_gd(lr)


# ---------------------------------------------------------------------------
# 前缀续写题面样例（与主区题面样例同会话，复用其主链作为共享前缀）
# ---------------------------------------------------------------------------

CONTINUATION_DEMO = {
    # 支号 -> (分值, 步骤)；1050 写入后撤回，最终组内仅 1000、1001。
    "writes": [
        (1000, 1.0, [[1, 1.0, 0.0, 1.0], [0, 9.0, 0.0, 0.0]]),
        (1001, 2.0, [[1, 0.5, 1.0, 0.0], [1, 1.0, 0.0, 1.0]]),
        (1050, 3.0, [[1, 1.0, 0.0, 9.0]]),
    ],
    "withdraw": [1050],
}


def load_continuation_demo(engine: ContinuationEngine) -> dict:
    """在已载入主区题面样例的引擎上锁组并执行续写样例，返回续写组视图。"""
    from .engine import load_canonical
    load_canonical(engine)  # 重置主区（revision 归零、续写区清空）
    engine.continuation.lock()
    for bid, score, steps in CONTINUATION_DEMO["writes"]:
        engine.continuation.write_branch(bid, score, steps)
    for bid in CONTINUATION_DEMO["withdraw"]:
        engine.continuation.withdraw_branch(bid)
    return engine.continuation.view()
