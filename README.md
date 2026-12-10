# 门控线性递归层 · 分片训练核验台

面向“门控线性递归（gated linear recurrence）分片训练”的**带边界样例核验台**：
按整数片号交 / 换 / 删非空片，正确处理乱序到达与 0/1 填充，单步梯度下降更新初态，
并对损失、初态梯度、选片状态与门控/输入梯度做可复现的数值核验；同时以增量摘要
（Treap + 仿射/二次 monoid）保证定长下交、换、删、交换、更初态、查片不随片数
线性扫描全链。**零第三方依赖**，仅需 Python 3.11 标准库；提供 Docker Compose 一键启动。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

页面右上角点击 **“① 一键载入题面边界样例”**，即按题面顺序（先 2 号片、再 1 号片，
乱序）载入并自动展示 1 号片核验结果。也可以在页面左侧设置维数/初态、用步骤编辑器
交片、选片查看逐行状态与梯度。

运行完整核验套件（6 项核心对拍 + 2 项规模/内存断言 + 14 项 HTTP 契约，共 22 项）：

```bash
docker compose run --rm verify
# 报告同时写入宿主机 ./reports/verification-report.json
```

对已经 `docker compose up` 起好的服务做 HTTP 端到端核验：

```bash
docker compose run --rm verify \
  python scripts/verify.py --base-url http://bench:8000 \
    --report /app/reports/http-report.json
```

无 Docker 时本地等价运行（Python 3.11+）：

```bash
python3 scripts/verify.py                 # 全量核验（自动在进程内起临时 HTTP 服务）
python3 -m app.server --port 8000         # 只启动核验台服务
python3 app/scale_bench.py                # 只跑规模/内存基准，输出 JSON
```

## 语义与题面边界样例（已逐位核验）

- 会话维数 `D` 与有限初态 `s0`（长度 D）；每个整数片号 `sid` 对应一个非空片，
  片内步骤按提交顺序排列。
- 每步 `(flag, gate, input, target)`：`flag∈{0,1}`；`flag=1` 为有效步，
  有效门控每个分量必须 **∈ [0,1]**；`flag=0` 为填充位，**整条跳过**，
  查片时该行状态与梯度一律出 `0`；填充步的门控/输入/目标只需有限
  （样例填充行门控为 `9` 即依赖此规则）。
- 所有数值必须有限（拒绝 NaN/Inf）；向量长度必须等于 D；非法输入、
  删/换未知片、空片、无有效步时的 GD 更新一律**拒收且保持现态**。
- 有效步按 **(片号升序, 片内顺序)** 串联，各维独立：

  ```
  s_t = gate_t ⊙ s_{t-1} + input_t,   s_{-1} = s0
  l_t = 1/2 · Σ_d (s_t[d] - target_t[d])²
  L̄   = (1/N) · Σ_t l_t                # 显示“有效步均损”
  ```

  页面与 API 中的初态梯度、门控梯度、输入梯度均为对 **均损 L̄** 的梯度
  （这是题面 `-0.12` 与 GD `2.03` 的关键）。

题面样例（D=1, s0=2；先交 2 号 `(1,0.8,-1,2)`，再交 1 号
`[(1,0.5,1,1),(0,9,9,-9)]`，第二行是填充）手算：

| 量 | 计算 | 结果 |
|---|---|---|
| 有效链 | 步1(1号)：s₁=0.5·2+1=**2**，l₁=0.5·(2−1)²=0.5；步2(2号)：s₂=0.8·2−1=**0.6**，l₂=0.5·(0.6−2)²=0.98 | 均损 (0.5+0.98)/2 = **0.74** ✅ |
| 1号首步 ∂L̄/∂g₁ | ∂L/∂g₁ = (s₁−y₁)·s₀ + (s₂−y₂)·g₂·s₀ = 1·2 + (−1.4)·1.6 = −0.24；除以 N=2 | **−0.12** ✅ |
| ∂L̄/∂s₀ | ∂L/∂s₀ = (s₁−y₁)·g₁ + (s₂−y₂)·g₂g₁ = 0.5 − 0.56 = −0.06；除以 2 = −0.03 | GD lr=1：s₀′=2−1·(−0.03)=**2.03** ✅ |
| 更新后均损 | s₁′=2.015（l=0.5151125），s₂′=0.612（l=0.963272）；均值 | **0.73919225** → 题面 `0.739192`，差 2.5e-7 ≤ 1e-6 ✅ |

## HTTP API

所有请求/响应均为 JSON（静态页面除外）；错误响应为
`{"ok":false,"error":"...","status":4xx}`，且任何被拒收的变更都不会改动引擎状态。

| 方法与路径 | 说明 |
|---|---|
| `GET /api/health` | 健康检查与当前仪表盘摘要 |
| `GET /api/state` | 完整视图：`dim/initial/initial_grad/avg_loss/valid_steps/shard_count/shards[]`；无有效步时 `avg_loss`、`initial_grad` 为 `null`（前端显示“空/—”） |
| `POST /api/config` | `{dim, initial:[...]}`：设维数+有限初态并重置（清空分片）；先全量校验后落状态 |
| `POST /api/initial`（或 `PUT`） | `{initial:[...]}`：仅重置初态，保留分片 |
| `POST /api/gd` | `{lr: 1.0}`：正步长单步 GD 更新初态；空链/非法 lr 返回 409/400 且保态 |
| `GET /api/shards` | 按片号升序的分片元数据 `[{sid,steps,valid_steps}]` |
| `GET /api/shards/<sid>` | 选片核验：逐原始行返回 `flag/gate/input/target/state/gate_grad/input_grad/valid`，填充行数值全 0；另含 `incoming/outgoing/global_valid_steps` |
| `POST /api/shards/<sid>/submit` | `{steps:[...]}`：交片（新增）；片号已存在 → 409 |
| `POST /api/shards/<sid>/replace` | `{steps:[...]}`：换片（整体替换）；未知片号 → 404 |
| `PUT /api/shards/<sid>` | `{steps:[...]}`：交/换合一（upsert） |
| `DELETE /api/shards/<sid>` | 删片；删未知片 → 404 拒收保现态 |
| `POST /api/shards/swap` | `{a,b}`：交换两个**已存在**片号的内容（键不变、串联序随片号） |
| `POST /api/demo/canonical` | 一键复现题面样例，返回完整 state 与两片 inspection |
| `POST /api/selfcheck` | 在独立引擎上运行 6 项核心核验，返回逐项 PASS/FAIL（不影响当前会话） |

步骤行支持两种写法（D=1 时向量可写标量）：

```json
[1, 0.8, -1, 2]
[1, [0.5, 0.5], [1, 0], [1, -1]]
{"flag": 1, "gate": [0.5, 1.0], "input": [1, 0], "target": [2, -1]}
```

curl 示例（复现题面）：

```bash
B=http://localhost:8000
curl -X POST $B/api/demo/canonical                      # 载入样例，看 avg_loss=0.74
curl $B/api/shards/1                                    # 1号首步 gate_grad=-0.12
curl -X POST $B/api/gd -H 'Content-Type: application/json' -d '{"lr":1}'
# → initial=[2.03...]，avg_loss=0.73919225...
```

## 实现与复杂度

每片的有效步序列被压缩为一个摘要 `Summary=(n, P, q, H, b, C2)`（全部为
D 维 `array('d')` 紧凑双精度）：

- 前向仿射：`s_out = P⊙s_in + q`，`P=∏ g`，`q=Σ x_j·∏_{u>j} g_u`；
- 损失二次型：`L_seq(z)=½ Σ_d (H_d z_d² + 2 b_d z_d + C2_d)`，
  故 `∂L_seq/∂z = H⊙z + b`，均损梯度再除以 N。

两段序列 A、B 的复合是 O(D) 的结合 monoid（见 `app/engine.py:compose`）。
以整数片号为键的随机 Treap 每个节点保存“左子树摘要 + 本片摘要 + 右子树摘要”：

| 操作 | 复杂度（M=片数，k=片内步数） |
|---|---|
| 交 / 换 / 删 | O(D·log M) |
| 交换两片 | 两次换片，O(D·log M) |
| 更初态（单步 GD） | O(D)（根摘要增量维护，不扫链） |
| 查片 | 前缀+后缀摘要 O(D·log M) + 本片局部前向/反向 O(D·k) |
| 列全部片 | O(M)（仅列表展示需要） |

查片反向时，用后缀摘要把“下游损失对本片输出 w 的梯度”算成
`H_suf⊙w + b_suf`，再在本片内做局部反向，因此**不需要重扫其它万片**；
填充行在进入摘要前即被剔除，其任意取值不可能污染状态或梯度。

## 核验结果（本机实测，`reports/verification-report.json`）

- 题面数值：均损 `0.74`、1 号首步门控梯度 `-0.1200000000000001`、
  lr=1 后初态 `2.0300000000000002`、更新后均损 `0.7391922499999999`。
- 300 组随机场景（D≤5、乱序片号含负数/空档、35% 填充、门控 0/1/随机、
  越界填充值）对独立暴力全链前向+反向：最大偏差 **1.07e-14**（阈值 1e-9）；
  乱序提交 vs 有序提交最大偏差 **7.1e-15**（阈值 1e-12）。
- 改填充（换成 1e6 等垃圾值并加填充行）、增删全 0 标志片：偏差 **0**；
  换片/删片同内容复原：偏差 **0**（阈值 1e-12）。
- 全部非法配置/载荷、重复交片、未知换删查/交换、非法 lr、空链 GD：
  均按预期拒收且前后签名完全一致。
- 规模（D=16，M=10000，每片 4 步，子进程 RSS）：内存增量
  **40.80 MiB ≤ 64 MiB**（RSS 11.4→52.2 MiB）。
- 延迟中位数（1k 片 → 10k 片，倍率）：查片 0.78→0.90 ms（×1.15）、
  换片 0.88→1.01 ms（×1.14）、交片 0.54→0.71 ms（×1.31）、
  删片 0.47→0.49 ms（×1.05）、交换 1.26→1.78 ms（×1.41）、
  GD 0.013→0.012 ms（×0.95）。对照：朴素全链前向+反向扫描约 **577 ms**。
- HTTP 端到端 14 项契约全部 PASS（含题面数值、四类拒收保态、增删/交换/查片、
  静态页面、`/api/selfcheck` 返回 6/6）；命令行总计 22 项检查全部通过，
  报告见 `reports/verification-report.json`。

> 数值随机器/负载有毫秒级波动，核验脚本对倍率（≤4）与绝对延迟（≤25ms）
> 留有充分余量；内存与数值阈值为硬性断言。

## 目录结构

```
/workspace
├── Dockerfile                # python:3.11-slim，零 pip 依赖
├── docker-compose.yml        # bench 服务 + verify（profile）核验服务
├── .dockerignore
├── README.md
├── requirements.txt          # 仅注释：无第三方依赖
├── app/
│   ├── engine.py             # 校验、Summary monoid、Treap、Engine、题面样例
│   ├── selftest.py           # 暴力参考 + 6 项核心检查
│   ├── scale_bench.py        # 16维/万片/4步 内存与缩放基准（JSON 输出）
│   ├── server.py             # stdlib HTTP 服务 + 静态托管 + 路由
│   └── web/                  # 原生 HTML/CSS/JS 核验台界面
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── scripts/
│   └── verify.py             # 总核验：核心 + 规模子进程 + HTTP 契约
└── reports/                  # 核验 JSON 报告（Compose 卷映射）
```

## 验收条款对照

| 任务要求 | 落实位置 |
|---|---|
| 设维数与有限初态重置 | `POST /api/config`、页面“重置会话”；`engine.reset_session` |
| 整数片号交/换/删非空片，0/1 标志与有限门控/输入/目标，有效门控∈[0,1] | `engine.parse_steps/_parse_row`，API 三类动作 |
| 正步长单步 GD 更初态 | `Engine.apply_gd`、`POST /api/gd` |
| 有效步按片号及片序串联；状态=门控乘前步（首步乘初态）加输入；步损=半平方和 | `engine` 递推与 `selftest.brute_force` 独立对拍 |
| 显示有效步均损、初态及梯度 | `GET /api/state`、页面 KPI/向量卡 |
| 选片查状态与门控、输入梯度；填充跳过出 0；无有效步留空 | `Engine.inspect`、`GET /api/shards/<sid>`、右列表格 |
| 非法/删未知片/空步更新拒收保现态 | `RejectError` + 先校验后变更 + 核验脚本逐路径快照比对 |
| 切合/乱序/增删全 0 片/改填充 ≤1e-9；删片复原 ≤1e-12 | `selftest` 第 2–4 项 |
| 定长交换删、更初态、查片不随片数线性变慢 | Treap 摘要 + `scale_bench` 1k/10k 倍率断言 |
| 16 维万片 4 步内存增 ≤64 MiB | `scale_bench` 子进程 VmRSS 断言（实测 40.8 MiB） |
| 题面数值 0.74 / -0.12 / 2.03 / 0.739192(≤1e-6) | `check_canonical` + HTTP 契约 + 一键样例 |
| Docker Compose 启动 | `docker-compose.yml`（`bench`）与 `verify` profile |
