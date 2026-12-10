"""核验台 HTTP 服务（Python 标准库，零第三方依赖）。

启动：``python -m app.server``（默认 0.0.0.0:8000，可用 --host/--port
或环境变量 ``HOST``/``PORT`` 覆盖）。同时托管 ``app/web`` 下的单页核验台。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .continuation import ContinuationEngine, load_continuation_demo
from .engine import RejectError, load_canonical
from .selftest import run_core_checks

WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
MAX_BODY_BYTES = 64 * 1024 * 1024


class BenchState:
    """进程内唯一会话；RLock 保证并发请求下引擎操作原子。"""

    def __init__(self, preload_canonical: bool = True):
        self.lock = threading.RLock()
        # ContinuationEngine 完整兼容原 Engine 接口，并额外提供前缀续写区。
        self.engine = ContinuationEngine(dim=1, initial=[2.0])
        if preload_canonical:
            load_canonical(self.engine)


class BenchHandler(BaseHTTPRequestHandler):
    server_version = "GLRVerifyBench/1.0"

    # -- 基础工具 -----------------------------------------------------------

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        sys.stderr.write(
            f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}\n"
        )

    @property
    def state(self) -> BenchState:
        return self.server.bench_state  # type: ignore[attr-defined]

    def _add_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods",
                         "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._add_cors()
        self.end_headers()
        self.wfile.write(body)

    def send_static(self, rel_name: str, content_type: str) -> None:
        path = (WEB_DIR / rel_name).resolve()
        if WEB_DIR.resolve() not in path.parents or not path.is_file():
            self.send_json({"ok": False, "error": "静态资源不存在"}, 404)
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self._add_cors()
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > MAX_BODY_BYTES:
            raise RejectError("请求体超过 64MiB 上限", 413)
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RejectError(f"请求体不是合法 JSON: {exc}") from exc
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise RejectError("请求体必须是 JSON 对象")
        return data

    @staticmethod
    def sid(part: str) -> int:
        try:
            return int(part)
        except (TypeError, ValueError) as exc:
            raise RejectError(f"片号必须是整数，收到 {part!r}") from exc

    @staticmethod
    def steps_from(body: dict):
        if "steps" in body:
            return body["steps"]
        if "shards" in body:  # 宽容别名
            return body["shards"]
        raise RejectError("缺少 steps 字段：片内容为非空步骤列表")

    def handle_one(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        parts = [p for p in path.split("/") if p != ""]
        # 静态资源
        if method == "GET" and path in STATIC_ROUTES:
            name, ctype = STATIC_ROUTES[path]
            self.send_static(name, ctype)
            return
        if parts and parts[0] != "api":
            self.send_json({"ok": False, "error": "未找到路由"}, 404)
            return
        try:
            with self.state.lock:
                self.dispatch(method, parts)
        except RejectError as exc:
            self.send_json({"ok": False, "error": str(exc),
                            "status": exc.status}, exc.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - 服务不能因单请求崩溃
            traceback.print_exc()
            self.send_json({"ok": False,
                            "error": f"服务器内部错误: {type(exc).__name__}: {exc}"},
                           500)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._add_cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        self.handle_one("GET")

    def do_POST(self) -> None:  # noqa: N802
        self.handle_one("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self.handle_one("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self.handle_one("DELETE")

    # -- API 路由 -----------------------------------------------------------

    def dispatch(self, method: str, parts: list[str]) -> None:
        eng = self.state.engine

        # GET /api/health
        if method == "GET" and parts == ["api", "health"]:
            dash = eng.dashboard()
            self.send_json({"ok": True, "service": "glr-shard-verify-bench",
                            "engine": dash})
            return

        # GET /api/state
        if method == "GET" and parts == ["api", "state"]:
            view = eng.state_view()
            # 原字段全部保留；额外附上续写区紧凑组态（支明细走专用 GET）。
            view["continuation"] = eng.continuation.compact_view()
            self.send_json({"ok": True, **view})
            return

        # GET /api/shards
        if method == "GET" and parts == ["api", "shards"]:
            self.send_json({"ok": True, "shards": eng.shard_meta_list()})
            return

        # GET /api/shards/<sid>  —— 选片查状态与梯度
        if method == "GET" and len(parts) == 3 and parts[1] == "shards":
            sid = self.sid(parts[2])
            self.send_json({"ok": True, "inspection": eng.inspect(sid)})
            return

        # POST /api/config  —— 设维数与有限初态并重置（清空分片）
        if method == "POST" and parts == ["api", "config"]:
            body = self.read_json()
            dim = body.get("dim", body.get("dimension"))
            initial = body.get("initial", body.get("initial_state", body.get("s0")))
            if dim is None or initial is None:
                raise RejectError("config 需要 {dim, initial} 两个字段")
            dash = eng.reset_session(dim, initial)
            self.send_json({"ok": True, "state": eng.state_view(),
                            "dashboard": dash})
            return

        # POST/PUT /api/initial  —— 仅重置初态
        if method in ("POST", "PUT") and parts == ["api", "initial"]:
            body = self.read_json()
            initial = body.get("initial", body.get("initial_state", body.get("s0")))
            if initial is None:
                raise RejectError("initial 需要 initial 字段")
            dash = eng.reset_initial(initial)
            # 热路径只返回 O(D) 仪表盘；分片列表由 GET /api/state 按需拉取，
            # 避免“更初态”响应随片数 O(M) 序列化。
            self.send_json({"ok": True, "dashboard": dash})
            return

        # POST /api/gd  —— 正步长单步梯度下降更初态
        if method == "POST" and parts == ["api", "gd"]:
            body = self.read_json()
            lr = body.get("lr", body.get("step_size", body.get("learning_rate", 1.0)))
            dash = eng.apply_gd(lr)
            self.send_json({"ok": True, "dashboard": dash})
            return

        # POST /api/demo/canonical  —— 一键复现题面边界样例
        if method == "POST" and parts == ["api", "demo", "canonical"]:
            view = load_canonical(eng)
            self.send_json({
                "ok": True,
                "message": "已按题面顺序乱序交入 2 号片与 1 号片（含填充行）",
                "state": view,
                "inspect_shard_1": eng.inspect(1),
                "inspect_shard_2": eng.inspect(2),
            })
            return

        # POST /api/selfcheck  —— 运行内置核心核验（独立引擎，不影响会话）
        if method == "POST" and parts == ["api", "selfcheck"]:
            checks = [c.as_dict() for c in run_core_checks()]
            self.send_json({"ok": all(c["ok"] for c in checks), "checks": checks})
            return

        # POST /api/shards/swap  —— 交换两个已存在片号的内容
        if method == "POST" and parts == ["api", "shards", "swap"]:
            body = self.read_json()
            a = body.get("a", body.get("sid_a", body.get("id_a")))
            b = body.get("b", body.get("sid_b", body.get("id_b")))
            if a is None or b is None:
                raise RejectError("swap 需要 {a, b} 两个整数片号")
            dash = eng.swap(self.sid(str(a)), self.sid(str(b)))
            self.send_json({"ok": True, "dashboard": dash})
            return

        # POST /api/shards/<sid>/submit | replace
        if method == "POST" and len(parts) == 4 and parts[1] == "shards" \
                and parts[3] in ("submit", "replace", "upsert"):
            sid = self.sid(parts[2])
            body = self.read_json()
            steps = self.steps_from(body)
            action = parts[3]
            if action == "submit":
                dash = eng.submit(sid, steps)
            elif action == "replace":
                dash = eng.replace(sid, steps)
            else:
                dash = eng.upsert(sid, steps)
            self.send_json({"ok": True, "action": action, "sid": sid,
                            "dashboard": dash})
            return

        # PUT /api/shards/<sid>  —— upsert
        if method == "PUT" and len(parts) == 3 and parts[1] == "shards":
            sid = self.sid(parts[2])
            body = self.read_json()
            steps = self.steps_from(body)
            dash = eng.upsert(sid, steps)
            self.send_json({"ok": True, "action": "upsert", "sid": sid,
                            "dashboard": dash})
            return

        # POST /api/shards/<sid>  —— 带 op 的宽容写法
        if method == "POST" and len(parts) == 3 and parts[1] == "shards":
            sid = self.sid(parts[2])
            body = self.read_json()
            steps = self.steps_from(body)
            op = str(body.get("op", "upsert")).lower()
            if op == "submit":
                dash = eng.submit(sid, steps)
            elif op == "replace":
                dash = eng.replace(sid, steps)
            elif op in ("upsert", "put"):
                dash = eng.upsert(sid, steps)
            elif op == "delete":
                dash = eng.delete(sid)
                self.send_json({"ok": True, "action": "delete", "sid": sid,
                                "dashboard": dash})
                return
            else:
                raise RejectError(f"未知 op: {op}")
            self.send_json({"ok": True, "action": op, "sid": sid,
                            "dashboard": dash})
            return

        # DELETE /api/shards/<sid>  —— 删片
        if method == "DELETE" and len(parts) == 3 and parts[1] == "shards":
            sid = self.sid(parts[2])
            dash = eng.delete(sid)
            self.send_json({"ok": True, "action": "delete", "sid": sid,
                            "dashboard": dash})
            return

        # ------------------------------------------------------------------
        # 前缀续写区（兼容原接口的新增能力；主区原有路由全部保持不变）
        # ------------------------------------------------------------------

        cont = eng.continuation

        # GET /api/continuation  —— 续写组完整视图（含各支权重/均损明细）
        if method == "GET" and parts == ["api", "continuation"]:
            self.send_json({"ok": True, "continuation": cont.view()})
            return

        # POST /api/continuation/lock | unlock
        if method == "POST" and len(parts) == 3 and parts[1] == "continuation" \
                and parts[2] in ("lock", "unlock"):
            if parts[2] == "lock":
                view = cont.lock()
                self.send_json({"ok": True, "action": "lock",
                                "continuation": view})
            else:
                view = cont.unlock()
                self.send_json({"ok": True, "action": "unlock",
                                "continuation": view})
            return

        # POST /api/continuation/writeback  —— 正步长沿组梯度回写初态
        if method == "POST" and parts == ["api", "continuation", "writeback"]:
            body = self.read_json()
            lr = body.get("lr", body.get("step_size",
                                         body.get("learning_rate", 1.0)))
            view = cont.writeback(lr)
            self.send_json({"ok": True, "action": "writeback",
                            "continuation": view, "dashboard": eng.dashboard()})
            return

        # POST /api/continuation/branches/write  —— 按支号写入（分值在 body）
        if method == "POST" and parts == ["api", "continuation",
                                          "branches", "write"]:
            body = self.read_json()
            bid = body.get("bid", body.get("branch_id", body.get("id")))
            if bid is None:
                raise RejectError("write 需要整数支号 bid")
            score = body.get("score", body.get("value"))
            if score is None:
                raise RejectError("write 需要有限分值 score")
            view = cont.write_branch(bid, score, self.steps_from(body))
            self.send_json({"ok": True, "action": "write", "bid": bid,
                            "continuation": view})
            return

        # POST /api/continuation/branches/<bid>/write|withdraw
        if method == "POST" and len(parts) == 5 and parts[1] == "continuation" \
                and parts[2] == "branches" and parts[4] in ("write", "withdraw"):
            bid = self.sid(parts[3])
            if parts[4] == "write":
                body = self.read_json()
                score = body.get("score", body.get("value"))
                if score is None:
                    raise RejectError("write 需要有限分值 score")
                view = cont.write_branch(bid, score, self.steps_from(body))
            else:
                view = cont.withdraw_branch(bid)
            self.send_json({"ok": True, "action": parts[4], "bid": bid,
                            "continuation": view})
            return

        # DELETE /api/continuation/branches/<bid>  —— 撤支
        if method == "DELETE" and len(parts) == 4 and parts[1] == "continuation" \
                and parts[2] == "branches":
            bid = self.sid(parts[3])
            view = cont.withdraw_branch(bid)
            self.send_json({"ok": True, "action": "withdraw", "bid": bid,
                            "continuation": view})
            return

        # POST /api/demo/continuation  —— 一键复现前缀续写题面样例
        if method == "POST" and parts == ["api", "demo", "continuation"]:
            view = load_continuation_demo(eng)
            self.send_json({
                "ok": True,
                "message": "已锁组并写入支 1000(分值1)/1001(分值2)/1050(分值3)，"
                           "随后撤回 1050；组损 0.346836，lr=1 回写得 1.926061",
                "continuation": view,
                "state": eng.state_view(),
            })
            return

        self.send_json({"ok": False, "error": f"路由不存在: {method} {self.path}"},
                       404)


def create_server(host: str = "0.0.0.0", port: int = 8000,
                  preload_canonical: bool = True) -> ThreadingHTTPServer:
    httpd = ThreadingHTTPServer((host, port), BenchHandler)
    httpd.daemon_threads = True
    httpd.bench_state = BenchState(preload_canonical=preload_canonical)  # type: ignore[attr-defined]
    return httpd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="门控线性递归分片核验台")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--no-preload", action="store_true",
                        help="启动时不预载题面边界样例（空会话）")
    args = parser.parse_args(argv)
    httpd = create_server(args.host, args.port,
                          preload_canonical=not args.no_preload)
    print(f"GLR 分片核验台已启动: http://{args.host}:{args.port} "
          f"（预载边界样例={not args.no_preload}）", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n收到中断，关闭服务", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
