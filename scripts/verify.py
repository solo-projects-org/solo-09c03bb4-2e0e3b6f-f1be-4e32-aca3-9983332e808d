#!/usr/bin/env python3
"""核验台总核验入口。

三部分，全部通过才以 0 退出：
  1. 引擎核心检查（题面数值样例、300 组随机对暴力链一致性、乱序、
     填充/全 0 片、删片复原、拒收保态、空态留空）；
  2. 规模/内存基准子进程（16 维 · 万片 · 4 步；内存增量 ≤64MiB；
     交/换/删/交换/更初态/查片在 1k→10k 片下不呈线性变慢）；
  3. HTTP 端到端契约：默认在进程内临时起服务；也可用
     ``--base-url http://localhost:8000`` 核验已通过 Docker Compose
     启动的核验台。

用法：
    python scripts/verify.py
    python scripts/verify.py --base-url http://localhost:8000
    docker compose run --rm verify
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.selftest import run_core_checks  # noqa: E402

PASS = "PASS"
FAIL = "FAIL"
results: list[dict] = []


def record(name: str, ok: bool, detail: str = "", **metrics) -> bool:
    results.append({"name": name, "ok": bool(ok), "detail": detail,
                    "metrics": metrics})
    print(f"  [{PASS if ok else FAIL}] {name}")
    if detail:
        print(f"         {detail}")
    return bool(ok)


# ---------------------------------------------------------------------------
# HTTP 契约测试
# ---------------------------------------------------------------------------


def http_call(base: str, method: str, path: str, body=None, timeout: int = 60):
    url = base.rstrip("/") + path
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}


def run_http_continuation_contract(base: str, record) -> bool:
    """前缀续写区 HTTP 端到端契约（含题面数值、全填充跳过、拒收保态、主区隔离）。"""
    ok_all = True
    print("\n--- 3b. 前缀续写区 HTTP 契约 ---")

    status, demo = http_call(base, "POST", "/api/demo/continuation", {})
    c = demo.get("continuation", {})
    gl = c.get("group_loss")
    z = (c.get("locked_final") or [None])[0]
    branches = {b["bid"]: b for b in c.get("branches", [])}
    ok = (status == 200 and demo.get("ok") and gl is not None
          and abs(gl - 0.346836) <= 1e-6 and abs(z - 0.6) <= 1e-12
          and set(branches) == {1000, 1001}
          and abs(branches[1000]["weight"] - 0.26894142137) <= 1e-9
          and abs(branches[1001]["weight"] - 0.73105857863) <= 1e-9
          and c.get("main_changed") is False)
    ok_all &= record("HTTP 续写样例：锁组末态0.6 / softmax权重 / 组损0.346836",
                     ok, f"status={status} group_loss={gl} z={z} "
                     f"weights=({branches.get(1000, {}).get('weight')},"
                     f"{branches.get(1001, {}).get('weight')})")

    # GET /api/continuation 与 GET /api/state 附带组态
    status, getc = http_call(base, "GET", "/api/continuation")
    ok_all &= record("HTTP GET /api/continuation 完整支明细",
                     status == 200 and len(getc["continuation"]["branches"]) == 2,
                     f"status={status}")
    status, st = http_call(base, "GET", "/api/state")
    ok_all &= record("HTTP GET /api/state 附带续写紧凑组态",
                     status == 200 and st.get("continuation", {}).get("locked") is True
                     and "branches" not in st.get("continuation", {}),
                     f"status={status}")

    # 回写 lr=1：s0=1.926061（≤1e-5），锁定末态按新初态刷新
    status, wb = http_call(base, "POST", "/api/continuation/writeback",
                           {"lr": 1.0})
    wbc = wb.get("continuation", {})
    s0 = (wb.get("dashboard", {}).get("initial") or [None])[0]
    z2 = (wbc.get("locked_final") or [None])[0]
    expect_z = 0.4 * s0 - 0.2 if s0 is not None else None
    ok = (status == 200 and s0 is not None and abs(s0 - 1.926061) <= 1e-5
          and z2 is not None and abs(z2 - expect_z) <= 1e-9)
    ok_all &= record("HTTP 续写回写 lr=1：s0=1.926061，锁定末态递推刷新",
                     ok, f"status={status} s0={s0} z={z2} expect_z={expect_z}")

    # 全填充支写入：跳过（权重0、均损 null），组量不变
    status, pad = http_call(
        base, "POST", "/api/continuation/branches/write",
        {"bid": 9001, "score": 9, "steps": [[0, 9, 9, 9]]})
    pc = pad.get("continuation", {})
    ok = (status == 200 and pc.get("valid_branch_count") == 2
          and pc.get("skipped_branch_count") == 1
          and abs(pc.get("group_loss") - wbc["group_loss"]) <= 1e-12)
    ok_all &= record("HTTP 全填充支写入被跳过且组量不变", ok,
                     f"valid={pc.get('valid_branch_count')} "
                     f"skipped={pc.get('skipped_branch_count')}")
    status, _ = http_call(base, "DELETE", "/api/continuation/branches/9001")
    ok_all &= record("HTTP 撤支 9001 成功", status == 200, f"status={status}")

    # 拒收保态：重号、未知撤支、非法分值、非正步长
    s0_before = (http_call(base, "GET", "/api/state")[1].get("initial") or [None])[0]
    status, dup = http_call(
        base, "POST", "/api/continuation/branches/1000/write",
        {"score": 1, "steps": [[1, 1, 0, 1]]})
    ok_all &= record("HTTP 重号支写入拒收(409)",
                     status == 409 and dup.get("ok") is False, f"status={status}")
    status, unk = http_call(base, "DELETE", "/api/continuation/branches/424242")
    ok_all &= record("HTTP 未知支撤回拒收(404)",
                     status == 404 and unk.get("ok") is False, f"status={status}")
    status, badsc = http_call(
        base, "POST", "/api/continuation/branches/7001/write",
        {"score": "x", "steps": [[1, 0.5, 0, 0]]})
    ok_all &= record("HTTP 非法分值拒收(400)",
                     status == 400 and badsc.get("ok") is False, f"status={status}")
    status, badlr = http_call(base, "POST", "/api/continuation/writeback",
                              {"lr": 0})
    ok_all &= record("HTTP 非正回写步长拒收(400)",
                     status == 400 and badlr.get("ok") is False, f"status={status}")
    _, st_after = http_call(base, "GET", "/api/state")
    ok_all &= record("HTTP 续写拒收后初态保持",
                     (st_after.get("initial") or [None])[0] == s0_before,
                     f"s0={s0_before}->{(st_after.get('initial') or [None])[0]}")

    # 主区变更后回写拒收（409），已锁组快照不被串改
    locked_before = http_call(base, "GET", "/api/continuation")[1]["continuation"]
    http_call(base, "POST", "/api/shards/77/submit",
              {"steps": [[1, 0.5, 1.0, 1.0]]})
    status, changed = http_call(base, "GET", "/api/continuation")
    after = changed["continuation"]
    same_snapshot = (
        abs(locked_before["group_loss"] - after["group_loss"]) <= 1e-12
        and locked_before["locked_final"] == after["locked_final"]
        and [b["bid"] for b in locked_before["branches"]]
        == [b["bid"] for b in after["branches"]]
    )
    ok_all &= record("HTTP 主区变更不串改已锁组快照",
                     status == 200 and after["main_changed"] is True and same_snapshot,
                     f"main_changed={after.get('main_changed')}")
    status, wbrej = http_call(base, "POST", "/api/continuation/writeback",
                              {"lr": 1.0})
    ok_all &= record("HTTP 主区已变时回写拒收(409)保态",
                     status == 409 and wbrej.get("ok") is False, f"status={status}")

    # 解锁后空组回写/写支拒收；重新锁组前主区已有有效步，可再锁
    http_call(base, "POST", "/api/continuation/unlock", {})
    status, nolock = http_call(base, "POST", "/api/continuation/writeback",
                               {"lr": 1.0})
    ok_all &= record("HTTP 未锁组回写拒收(409)",
                     status == 409 and nolock.get("ok") is False, f"status={status}")
    status, relock = http_call(base, "POST", "/api/continuation/lock", {})
    ok_all &= record("HTTP 主区有有效步时可重新锁组",
                     status == 200 and relock["continuation"]["locked"] is True,
                     f"status={status}")
    return ok_all


def run_http_contract(base: str, external: bool) -> bool:
    print("\n=== 3. HTTP 端到端契约 ===")
    ok_all = True

    status, health = http_call(base, "GET", "/api/health")
    ok_all &= record("GET /api/health", status == 200 and health.get("ok") is True,
                     f"status={status}")

    with urllib.request.urlopen(base.rstrip("/") + "/", timeout=10) as resp:
        index_text = resp.read().decode("utf-8")
    ok_all &= record("GET / 返回核验台页面",
                     "门控线性递归" in index_text and "app.js" in index_text,
                     f"bytes={len(index_text)}")

    status, demo = http_call(base, "POST", "/api/demo/canonical", {})
    state = demo.get("state", {})
    loss = state.get("avg_loss")
    g1 = ((demo.get("inspect_shard_1") or {}).get("rows") or [{}])[0].get("gate_grad", [None])[0]
    ok_all &= record(
        "HTTP 边界样例：均损0.74 / 1号首步门控梯度-0.12",
        status == 200 and demo.get("ok") and loss is not None and abs(loss - 0.74) <= 1e-12
        and g1 is not None and abs(g1 - (-0.12)) <= 1e-12,
        f"status={status} avg_loss={loss} gate_grad={g1}",
        avg_loss=loss, gate_grad=g1,
    )

    status, gd = http_call(base, "POST", "/api/gd", {"lr": 1.0})
    dash = gd.get("dashboard", {})
    s0 = (dash.get("initial") or [None])[0]
    new_loss = dash.get("avg_loss")
    ok_all &= record(
        "HTTP 步长1 GD：初态2.03，均损0.739192(≤1e-6)",
        status == 200 and s0 is not None and abs(s0 - 2.03) <= 1e-12
        and new_loss is not None and abs(new_loss - 0.739192) <= 1e-6,
        f"status={status} s0={s0} loss={new_loss}",
        s0=s0, loss_after_gd=new_loss,
    )

    # 空链：留空 + 空步更新拒收保态
    status, cfg = http_call(base, "POST", "/api/config",
                            {"dim": 1, "initial": [0.0]})
    empty_state = cfg.get("state", {})
    ok_all &= record("HTTP config 重置为空会话",
                     status == 200 and empty_state.get("shard_count") == 0
                     and empty_state.get("avg_loss") is None,
                     f"status={status} state={empty_state}")
    status, gd_empty = http_call(base, "POST", "/api/gd", {"lr": 1})
    status_get, st = http_call(base, "GET", "/api/state")
    ok_all &= record("HTTP 空步更新拒收(409)且初态保持0",
                     status == 409 and gd_empty.get("ok") is False
                     and (st.get("initial") or [None])[0] == 0.0,
                     f"gd_status={status} error={gd_empty.get('error')}")

    # 非法配置拒收且现态不变
    status, bad = http_call(base, "POST", "/api/config",
                            {"dim": 2, "initial": [1.0]})
    _, st = http_call(base, "GET", "/api/state")
    ok_all &= record("HTTP 维数/初态不匹配拒收保现态",
                     status == 400 and bad.get("ok") is False
                     and st.get("dim") == 1 and (st.get("initial") or [None])[0] == 0.0,
                     f"status={status} error={bad.get('error')}")

    # 重新载入样例，测各类拒收与正常增删/交换/查片
    http_call(base, "POST", "/api/demo/canonical", {})
    status, dup = http_call(base, "POST", "/api/shards/1/submit",
                            {"steps": [[1, 0.5, 1, 1]]})
    ok_all &= record("HTTP 重复交片拒收(409)", status == 409 and dup.get("ok") is False,
                     f"status={status}")

    status, badgate = http_call(base, "POST", "/api/shards/100/submit",
                                {"steps": [[1, 1.5, 1, 1]]})
    _, lst = http_call(base, "GET", "/api/shards")
    ids = [s["sid"] for s in lst.get("shards", [])]
    ok_all &= record("HTTP 有效门控越界拒收(400)且不入树",
                     status == 400 and 100 not in ids,
                     f"status={status} ids={ids} error={badgate.get('error')}")

    status, del_unknown = http_call(base, "DELETE", "/api/shards/42")
    ok_all &= record("HTTP 删未知片拒收(404)",
                     status == 404 and del_unknown.get("ok") is False,
                     f"status={status} error={del_unknown.get('error')}")

    status, ins1 = http_call(base, "GET", "/api/shards/1")
    rows = (ins1.get("inspection") or {}).get("rows", [])
    pad = rows[1] if len(rows) > 1 else {}
    ok_all &= record("HTTP 查1号片：两行、填充行出0",
                     status == 200 and len(rows) == 2
                     and pad.get("valid") is False
                     and all(v == 0.0 for v in pad.get("state", []))
                     and abs(rows[0]["gate_grad"][0] + 0.12) <= 1e-12,
                     f"rows={len(rows)} pad_state={pad.get('state')}")

    st_add3, add3 = http_call(base, "POST", "/api/shards/3/submit",
                              {"steps": [[1, 0.5, 2.0, 0.0]]})
    st_del3, del3 = http_call(base, "DELETE", "/api/shards/3")
    st_redel3, del3_again = http_call(base, "DELETE", "/api/shards/3")
    ok_all &= record(
        "HTTP 交片3→删片3→再删拒收",
        st_add3 == 200 and add3.get("ok") and st_del3 == 200
        and del3.get("ok") and st_redel3 == 404,
        f"add={st_add3} ok={add3.get('ok')}；del={st_del3} ok={del3.get('ok')}；"
        f"redel_status={st_redel3} error={del3_again.get('error')}",
    )

    # 交换两片内容并验证串联内容随片号交换
    status, sw = http_call(base, "POST", "/api/shards/swap", {"a": 1, "b": 2})
    _, ins1b = http_call(base, "GET", "/api/shards/1")
    _, ins2b = http_call(base, "GET", "/api/shards/2")
    r1 = ins1b["inspection"]["rows"][0]
    r2 = ins2b["inspection"]["rows"][0]
    swap_ok = (sw.get("ok") and abs(r1["gate"][0] - 0.8) < 1e-15
               and abs(r1["input"][0] - (-1.0)) < 1e-15
               and abs(r2["gate"][0] - 0.5) < 1e-15)
    ok_all &= record("HTTP 交换1/2号片内容（顺序按片号重串）", swap_ok,
                     f"after swap shard1 g={r1['gate']} x={r1['input']} "
                     f"shard2 g={r2['gate']}")
    http_call(base, "POST", "/api/shards/swap", {"a": 1, "b": 2})  # 换回

    # 内置自检端点
    status, sc = http_call(base, "POST", "/api/selfcheck", {})
    checks = sc.get("checks", [])
    sc_ok = status == 200 and sc.get("ok") is True and all(c["ok"] for c in checks)
    failed = [c["name"] for c in checks if not c["ok"]]
    ok_all &= record("HTTP /api/selfcheck 全部核心检查通过", sc_ok,
                     f"checks={len(checks)} failed={failed}")

    ok_all &= run_http_continuation_contract(base, record)

    if external:
        print("  （外部 base-url 模式：测试已在运行中的 Compose 服务上执行，"
              "会话最终停留在题面样例状态）")
    return ok_all


def start_inprocess_server():
    from app.server import create_server
    httpd = create_server("127.0.0.1", 0, preload_canonical=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    return httpd, f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# 规模/内存
# ---------------------------------------------------------------------------


def run_scale_checks() -> bool:
    print("\n=== 2. 规模与内存基准（16维 / 万片 / 4步，子进程测 RSS）===")
    bench_path = ROOT / "app" / "scale_bench.py"
    proc = subprocess.run(
        [sys.executable, str(bench_path)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=600,
    )
    if proc.returncode not in (0, 2):
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        return record("scale_bench 子进程运行", False,
                      f"exit={proc.returncode}: {proc.stderr[-500:]}")
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        return record("scale_bench JSON 解析", False, str(exc))

    mem = report["memory"]
    mem_mib = mem["mem_delta_bytes"] / 1024 / 1024
    ok_mem = mem["within_64MiB"]
    record(f"内存增量 ≤64MiB（实测 {mem_mib:.2f} MiB）", ok_mem,
           f"rss {mem['rss_before_bytes']/1048576:.1f}→"
           f"{mem['rss_after_build_bytes']/1048576:.1f} MiB",
           mem_delta_mib=round(mem_mib, 2))

    thresholds = {
        "inspect_shard": 25.0,
        "replace_shard": 25.0,
        "submit_shard": 25.0,
        "delete_shard": 25.0,
        "swap_two_shards": 25.0,
        "update_initial_gd": 5.0,
    }
    ratio_limit = 4.0
    scale_ok = True
    lines = []
    for name, limit_ms in thresholds.items():
        big = report["ops_big_ms"][name]["median_ms"]
        small = report["ops_small_ms"][name]["median_ms"]
        ratio = report["scaling_ratio_big_over_small"][name]
        good = big <= limit_ms and ratio <= ratio_limit
        scale_ok &= good
        lines.append(f"{name}: 1k={small:.3f}ms 10k={big:.3f}ms "
                     f"ratio={ratio:.2f}")
    naive = report["naive_full_chain_scan_ms"]
    lines.append(f"朴素全链前向+反向对照: {naive:.1f}ms")
    record("定长操作 1k→10k 片不线性变慢（中位延迟阈值内且倍率≤4）",
           scale_ok, "；".join(lines),
           naive_full_chain_ms=round(naive, 2))
    return ok_mem and scale_ok


def run_cont_scale_checks() -> bool:
    print("\n=== 2b. 前缀续写区规模/内存（16维 / 4千支 / 4步，子进程测 RSS）===")
    bench_path = ROOT / "app" / "cont_scale_bench.py"
    proc = subprocess.run(
        [sys.executable, str(bench_path)],
        cwd=str(ROOT), capture_output=True, text=True, timeout=600,
    )
    if proc.returncode not in (0, 2):
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        return record("cont_scale_bench 子进程运行", False,
                      f"exit={proc.returncode}: {proc.stderr[-500:]}")
    try:
        report = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(proc.stdout[-2000:])
        print(proc.stderr[-4000:])
        return record("cont_scale_bench JSON 解析", False, str(exc))

    mem = report["memory"]
    mem_mib = mem["mem_delta_bytes"] / 1024 / 1024
    ok_mem = mem["within_64MiB"]
    record(f"续写支内存增量 ≤64MiB（实测 {mem_mib:.2f} MiB）", ok_mem,
           f"rss {mem['rss_before_bytes']/1048576:.1f}→"
           f"{mem['rss_after_build_bytes']/1048576:.1f} MiB",
           mem_delta_mib=round(mem_mib, 2))

    thresholds = {
        "write_branch_ms": 25.0,
        "withdraw_branch_ms": 25.0,
        "writeback_ms": 5.0,
    }
    ratio_limit = 4.0
    scale_ok = True
    lines = []
    for name, limit_ms in thresholds.items():
        big = report["ops_big_ms"][name]
        small = report["ops_small_ms"][name]
        ratio = report["scaling_ratio_big_over_small"][name]
        good = big <= limit_ms and ratio <= ratio_limit
        scale_ok &= good
        lines.append(f"{name}: 1k={small:.3f}ms 4k={big:.3f}ms ratio={ratio:.2f}")
    record("续写定长写/撤/回写 1k→4k 支不线性变慢（倍率≤4）",
           scale_ok, "；".join(lines))
    return ok_mem and scale_ok


# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="核验台总核验")
    parser.add_argument("--base-url", default=None,
                        help="已运行的核验台地址；缺省则进程内临时起服务")
    parser.add_argument("--report",
                        default=str(ROOT / "reports" / "verification-report.json"))
    args = parser.parse_args(argv)

    print("=" * 78)
    print("门控线性递归分片训练 · 核验台 —— 全量核验")
    print("=" * 78)

    print("\n=== 1. 引擎核心检查（题面数值 + 随机暴力一致性 + 边界/拒收）===")
    core_ok = True
    for check in run_core_checks():
        core_ok &= record(check.name, check.ok, check.detail, **check.metrics)

    scale_ok = run_scale_checks()
    cont_scale_ok = run_cont_scale_checks()

    httpd = None
    external = bool(args.base_url)
    if external:
        base = args.base_url.rstrip("/")
        print(f"\n=== 3. HTTP 端到端契约（外部服务 {base}）===")
        http_ok = run_http_contract(base, external=True)
    else:
        httpd, base = start_inprocess_server()
        try:
            http_ok = run_http_contract(base, external=False)
        finally:
            httpd.shutdown()
            httpd.server_close()

    all_ok = core_ok and scale_ok and cont_scale_ok and http_ok
    report = {
        "all_passed": all_ok,
        "core_passed": core_ok,
        "scale_passed": scale_ok,
        "continuation_scale_passed": cont_scale_ok,
        "http_passed": http_ok,
        "base_url": base if external else "in-process",
        "results": results,
    }
    try:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写入 {report_path}")
    except OSError as exc:
        print(f"\n（报告写入失败: {exc}）")

    print("\n" + "=" * 78)
    print("全部核验通过 ✅" if all_ok else "存在未通过项 ❌，见上方 FAIL")
    print("=" * 78)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
