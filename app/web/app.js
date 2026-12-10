/* 门控线性递归分片核验台 · 前端逻辑（原生 JS，无构建依赖） */
"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  data: null,          // /api/state 完整视图
  selectedSid: null,
  busy: false,
  cont: null,          // /api/continuation 完整续写组视图
};

// ---------------------------------------------------------------------------
// 工具
// ---------------------------------------------------------------------------

function fmt(x, digits = 6) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const v = Number(x);
  if (!Number.isFinite(v)) return "—";
  // 去掉 toFixed 产生的多余尾零，同时保留 -0.12 / 2.03 / 0.739192 这类形态
  return parseFloat(v.toFixed(digits)).toString();
}

function fmtVec(arr, digits = 6) {
  if (!arr) return "—";
  return arr.map((v) => fmt(v, digits)).join(", ");
}

function norm2(arr) {
  if (!arr) return null;
  return Math.sqrt(arr.reduce((s, v) => s + v * v, 0));
}

function logLine(message, kind = "info") {
  const box = $("logBox");
  const empty = box.querySelector(".log-empty");
  if (empty) empty.remove();
  const line = document.createElement("div");
  line.className = `log-line ${kind}`;
  const t = new Date().toLocaleTimeString("zh-CN", { hour12: false });
  line.innerHTML = `<span class="t">${t}</span>`;
  line.appendChild(document.createTextNode(message));
  box.prepend(line);
  while (box.children.length > 80) box.lastChild.remove();
}

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  let resp;
  try {
    resp = await fetch(path, opts);
  } catch (networkErr) {
    throw new Error(`无法连接核验台服务：${networkErr.message}`);
  }
  let data = null;
  const raw = await resp.text();
  if (raw) {
    try { data = JSON.parse(raw); } catch { data = { raw }; }
  }
  if (!resp.ok || (data && data.ok === false)) {
    const err = new Error((data && data.error) || `HTTP ${resp.status}`);
    err.status = resp.status;
    err.data = data;
    throw err;
  }
  return data;
}

async function withBusy(fn) {
  if (state.busy) return;
  state.busy = true;
  document.querySelectorAll(".btn").forEach((b) => { b.disabled = true; });
  try {
    await fn();
  } catch (err) {
    logLine(`拒收/错误：${err.message}（现态保持）`, "err");
    alert(`操作被拒收：\n${err.message}`);
  } finally {
    state.busy = false;
    document.querySelectorAll(".btn").forEach((b) => { b.disabled = false; });
  }
}

// ---------------------------------------------------------------------------
// 渲染
// ---------------------------------------------------------------------------

function renderDashboard(data) {
  // 合并而非替换：GD/初态等热路径响应只含 O(D) 仪表盘字段，
  // 需保留此前 GET /api/state 拿到的 shards 列表。
  state.data = { ...(state.data || {}), ...data };
  data = state.data;
  const lossEl = $("kpiLoss");
  if (data.avg_loss === null || data.avg_loss === undefined) {
    lossEl.textContent = "空";
    lossEl.classList.add("is-empty");
  } else {
    lossEl.textContent = fmt(data.avg_loss, 6);
    lossEl.classList.remove("is-empty");
  }
  $("kpiN").textContent = String(data.valid_steps ?? 0);
  $("kpiM").textContent = String(data.shard_count ?? 0);
  const gn = norm2(data.initial_grad);
  $("kpiGradNorm").textContent = gn === null ? "—" : fmt(gn, 6);

  renderChips($("initialVec"), data.initial, "");
  renderChips($("grad0Vec"), data.initial_grad, "grad");

  if (document.activeElement !== $("dimInput")) $("dimInput").value = data.dim;
  if (document.activeElement !== $("initialInput")) {
    $("initialInput").value = (data.initial || []).map((v) => fmt(v, 9)).join(", ");
  }
}

function renderChips(container, vec, cls) {
  container.innerHTML = "";
  if (!vec || vec.length === 0) {
    const c = document.createElement("span");
    c.className = "chip empty";
    c.textContent = "（无）";
    container.appendChild(c);
    return;
  }
  vec.forEach((v, i) => {
    const c = document.createElement("span");
    c.className = `chip ${cls}`;
    c.title = `第 ${i + 1} 维`;
    c.textContent = `d${i + 1}=${fmt(v, 9)}`;
    container.appendChild(c);
  });
}

function renderShardList() {
  const tbody = $("shardTbody");
  tbody.innerHTML = "";
  const shards = (state.data && state.data.shards) || [];
  if (shards.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="4" class="muted small" style="text-align:center;padding:18px">
      暂无分片 —— 可用上方编辑器交片，或一键载入题面边界样例</td>`;
    tbody.appendChild(tr);
    return;
  }
  shards.forEach((s) => {
    const tr = document.createElement("tr");
    if (state.selectedSid === s.sid) tr.classList.add("selected");
    tr.dataset.sid = s.sid;
    tr.innerHTML = `
      <td class="num"><b>${s.sid}</b></td>
      <td class="num">${s.steps}</td>
      <td class="num">${s.valid_steps}${s.valid_steps < s.steps ? ` <span class="tag-pad">含填充</span>` : ""}</td>
      <td><button class="link-btn" data-action="inspect">查片</button>
          <button class="link-btn" data-action="delete" style="margin-left:10px;color:var(--danger)">删</button></td>`;
    tr.querySelector('[data-action="inspect"]').addEventListener("click", (e) => {
      e.stopPropagation();
      selectShard(s.sid);
    });
    tr.querySelector('[data-action="delete"]').addEventListener("click", (e) => {
      e.stopPropagation();
      deleteShard(s.sid);
    });
    tr.addEventListener("click", () => selectShard(s.sid));
    tbody.appendChild(tr);
  });
}

function vecCells(arr, digits = 5) {
  return `<td class="num">${(arr || []).map((v) => fmt(v, digits)).join("<br>")}</td>`;
}

function renderInspection(ins) {
  $("inspectEmpty").hidden = true;
  $("inspectBody").hidden = false;
  $("inspectTitle").textContent =
    `#${ins.sid}（原始 ${ins.total_steps} 行 / 有效 ${ins.valid_steps} 步，全局 N=${ins.global_valid_steps}）`;
  $("incomingVec").textContent = `z = [${fmtVec(ins.incoming, 9)}]`;
  $("outgoingVec").textContent = ins.outgoing === null
    ? "该片无有效步（全填充）"
    : `w = [${fmtVec(ins.outgoing, 9)}]`;

  const tbody = $("inspectTbody");
  tbody.innerHTML = "";
  ins.rows.forEach((r) => {
    const tr = document.createElement("tr");
    if (!r.valid) tr.className = "row-pad";
    const gg = r.gate_grad || [];
    const gx = r.input_grad || [];
    const gateGradHtml = r.valid
      ? gg.map((v) => `<span class="${v < 0 ? "grad-neg" : ""}">${fmt(v, 8)}</span>`).join("<br>")
      : "0";
    const inputGradHtml = r.valid
      ? gx.map((v) => `<span class="${v < 0 ? "grad-neg" : ""}">${fmt(v, 8)}</span>`).join("<br>")
      : "0";
    tr.innerHTML = `
      <td class="num">${r.index + 1}</td>
      <td>${r.flag === 1
          ? '<span class="tag-valid">有效 1</span>'
          : '<span class="tag-pad">填充 0 · 跳过</span>'}</td>
      ${vecCells(r.gate)}
      ${vecCells(r.input)}
      ${vecCells(r.target)}
      ${vecCells(r.state)}
      <td class="num grad-cell">${gateGradHtml}</td>
      <td class="num grad-cell">${inputGradHtml}</td>`;
    tbody.appendChild(tr);
  });
}

function clearInspection() {
  state.selectedSid = null;
  $("inspectEmpty").hidden = false;
  $("inspectBody").hidden = true;
  $("inspectTitle").textContent = "未选择分片";
  renderShardList();
}

async function selectShard(sid) {
  state.selectedSid = sid;
  renderShardList();
  try {
    const data = await api("GET", `/api/shards/${encodeURIComponent(sid)}`);
    renderInspection(data.inspection);
  } catch (err) {
    logLine(`查片 ${sid} 失败：${err.message}`, "err");
  }
}

async function refreshState({ keepSelection = true } = {}) {
  const data = await api("GET", "/api/state");
  renderDashboard(data);
  renderShardList();
  if (keepSelection && state.selectedSid !== null) {
    try {
      const ins = await api("GET", `/api/shards/${encodeURIComponent(state.selectedSid)}`);
      renderInspection(ins.inspection);
    } catch {
      clearInspection();
    }
  }
  return data;
}

// ---------------------------------------------------------------------------
// 步骤编辑器
// ---------------------------------------------------------------------------

function parseVecText(text, dim, label) {
  const parts = String(text).trim().split(/[,\s，;；]+/).filter((s) => s.length > 0);
  if (parts.length !== dim) {
    throw new Error(`${label} 需要 ${dim} 个数值（当前 ${parts.length} 个）`);
  }
  const vals = parts.map((p) => {
    const v = Number(p);
    if (!Number.isFinite(v)) throw new Error(`${label} 含非有限数值：${p}`);
    return v;
  });
  return vals;
}

function addStepRow(preset) {
  const dim = state.data ? state.data.dim : Number($("dimInput").value) || 1;
  const row = document.createElement("div");
  row.className = "step-row";
  const p = preset || { flag: 1, g: Array(dim).fill(0.5), x: Array(dim).fill(0), y: Array(dim).fill(0) };
  const join = (a) => a.join(", ");
  row.innerHTML = `
    <select class="flag-sel" title="0=填充，1=有效">
      <option value="1" ${p.flag === 1 ? "selected" : ""}>1 有效</option>
      <option value="0" ${p.flag === 0 ? "selected" : ""}>0 填充</option>
    </select>
    <input class="in-g" value="${join(p.g)}" placeholder="门控 g（${dim} 维，有效∈[0,1]）" />
    <input class="in-x" value="${join(p.x)}" placeholder="输入 x（${dim} 维）" />
    <input class="in-y" value="${join(p.y)}" placeholder="目标 y（${dim} 维）" />
    <button class="row-del" title="删除此行">×</button>`;
  row.querySelector(".flag-sel").addEventListener("change", (e) => {
    row.classList.toggle("is-padding", e.target.value === "0");
  });
  row.classList.toggle("is-padding", p.flag === 0);
  row.querySelector(".row-del").addEventListener("click", () => row.remove());
  $("stepRows").appendChild(row);
}

function collectSteps() {
  const dim = state.data ? state.data.dim : Number($("dimInput").value) || 1;
  const rows = [...$("stepRows").querySelectorAll(".step-row")];
  if (rows.length === 0) throw new Error("至少编辑一个步骤（空片拒收）");
  return rows.map((row, i) => {
    const flag = Number(row.querySelector(".flag-sel").value);
    const g = parseVecText(row.querySelector(".in-g").value, dim, `第 ${i + 1} 步门控`);
    const x = parseVecText(row.querySelector(".in-x").value, dim, `第 ${i + 1} 步输入`);
    const y = parseVecText(row.querySelector(".in-y").value, dim, `第 ${i + 1} 步目标`);
    if (flag === 1 && g.some((v) => v < 0 || v > 1)) {
      throw new Error(`第 ${i + 1} 个有效步门控超出 [0,1]：[${g.join(", ")}]`);
    }
    // 一维时按题面简写为标量，多维时为数组；后端两种都接受
    const pack = (v) => (dim === 1 ? v[0] : v);
    return [flag, pack(g), pack(x), pack(y)];
  });
}

function seedCanonicalEditor() {
  $("stepRows").innerHTML = "";
  addStepRow({ flag: 1, g: [0.5], x: [1], y: [1] });
  addStepRow({ flag: 0, g: [9], x: [9], y: [-9] });
  $("sidInput").value = 1;
}

// ---------------------------------------------------------------------------
// 动作
// ---------------------------------------------------------------------------

async function loadCanonical() {
  const data = await api("POST", "/api/demo/canonical", {});
  renderDashboard(data.state);
  renderShardList();
  state.selectedSid = 1;
  renderInspection(data.inspect_shard_1);
  seedCanonicalEditor();
  logLine("已载入题面边界样例：先交 2 号片，再乱序交 1 号片（含填充行）", "ok");
  logLine(`均损=${fmt(data.state.avg_loss, 9)}；1号首步门控梯度=${fmt(
    data.inspect_shard_1.rows[0].gate_grad[0], 9)}`, "ok");
}

async function submitShard() {
  const sid = Number($("sidInput").value);
  if (!Number.isInteger(sid)) throw new Error("片号必须是整数");
  const steps = collectSteps();
  const data = await api("POST", `/api/shards/${sid}/submit`, { steps });
  logLine(`交片 ${sid} 成功（${steps.length} 行），当前 M=${data.dashboard.shard_count}`, "ok");
  await refreshState();
  selectShard(sid);
}

async function replaceShard() {
  const sid = Number($("sidInput").value);
  if (!Number.isInteger(sid)) throw new Error("片号必须是整数");
  const steps = collectSteps();
  const data = await api("POST", `/api/shards/${sid}/replace`, { steps });
  logLine(`换片 ${sid} 成功（${steps.length} 行）`, "ok");
  await refreshState();
  selectShard(sid);
}

async function deleteShard(sid) {
  if (!Number.isInteger(sid)) throw new Error("片号必须是整数");
  if (!window.confirm(`确认删除片号 ${sid}？（删未知片会被拒收）`)) return;
  await api("DELETE", `/api/shards/${sid}`);
  logLine(`删片 ${sid} 成功`, "ok");
  if (state.selectedSid === sid) clearInspection();
  await refreshState({ keepSelection: false });
}

async function resetConfig() {
  const dim = Number($("dimInput").value);
  if (!Number.isInteger(dim) || dim < 1) throw new Error("维数必须是正整数");
  const initial = parseVecText($("initialInput").value, dim, "初态");
  const data = await api("POST", "/api/config", { dim, initial });
  renderDashboard(data.state);
  clearInspection();
  $("stepRows").innerHTML = "";
  addStepRow();
  logLine(`会话已重置：D=${dim}，s₀=[${fmtVec(initial, 6)}]，分片已清空`, "ok");
}

async function resetInitialOnly() {
  const dim = state.data ? state.data.dim : Number($("dimInput").value);
  const initial = parseVecText($("initialInput").value, dim, "初态");
  const data = await api("POST", "/api/initial", { initial });
  renderDashboard(data.dashboard);
  logLine(`初态已重置为 [${fmtVec(initial, 6)}]（分片保留）`, "ok");
}

async function gdStep() {
  const lr = Number($("lrInput").value);
  if (!Number.isFinite(lr) || lr <= 0) throw new Error("步长必须是有限正数");
  const data = await api("POST", "/api/gd", { lr });
  renderDashboard(data.dashboard);
  logLine(`单步 GD(lr=${lr}) 完成：s₀=[${fmtVec(data.dashboard.initial, 9)}]，` +
    `均损=${data.dashboard.avg_loss === null ? "空" : fmt(data.dashboard.avg_loss, 9)}`, "ok");
  if (state.selectedSid !== null) {
    const ins = await api("GET", `/api/shards/${state.selectedSid}`);
    renderInspection(ins.inspection);
  }
}

async function runSelfcheck() {
  const btn = $("btnSelfcheck");
  btn.textContent = "核验中…（约数秒）";
  btn.disabled = true;
  try {
    const data = await api("POST", "/api/selfcheck", {});
    const tbody = $("selfcheckTbody");
    tbody.innerHTML = "";
    data.checks.forEach((c) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><span class="pill ${c.ok ? "pass" : "fail"}">${c.ok ? "PASS" : "FAIL"}</span></td>
        <td><b></b></td><td class="detail"></td>`;
      tr.querySelector("b").textContent = c.name;
      tr.querySelector(".detail").textContent = c.detail;
      tbody.appendChild(tr);
    });
    const passed = data.checks.filter((c) => c.ok).length;
    $("selfcheckSummary").textContent =
      `${data.ok ? "✅ 全部核心检查通过" : "❌ 存在失败项"}：${passed}/${data.checks.length}`;
    $("selfcheckSummary").style.color = data.ok ? "var(--ok)" : "var(--danger)";
    $("selfcheckModal").hidden = false;
  } catch (err) {
    alert(`内置核验请求失败：${err.message}`);
  } finally {
    btn.textContent = "运行内置核验";
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// 前缀续写区
// ---------------------------------------------------------------------------

const contEditor = { rows: [] };

function addContStepRow(preset) {
  const dim = state.data ? state.data.dim : Number($("dimInput").value) || 1;
  const row = document.createElement("div");
  row.className = "step-row";
  const p = preset || { flag: 1, g: Array(dim).fill(0.5), x: Array(dim).fill(0), y: Array(dim).fill(0) };
  const join = (a) => a.join(", ");
  row.innerHTML = `
    <select class="flag-sel" title="0=填充（跳过），1=有效">
      <option value="1" ${p.flag === 1 ? "selected" : ""}>1 有效</option>
      <option value="0" ${p.flag === 0 ? "selected" : ""}>0 填充</option>
    </select>
    <input class="in-g" value="${join(p.g)}" placeholder="门控 g（${dim} 维，有效∈[0,1]）" />
    <input class="in-x" value="${join(p.x)}" placeholder="输入 x（${dim} 维）" />
    <input class="in-y" value="${join(p.y)}" placeholder="目标 y（${dim} 维）" />
    <button class="row-del" title="删除此行">×</button>`;
  row.querySelector(".flag-sel").addEventListener("change", (e) => {
    row.classList.toggle("is-padding", e.target.value === "0");
  });
  row.classList.toggle("is-padding", p.flag === 0);
  row.querySelector(".row-del").addEventListener("click", () => row.remove());
  $("contStepRows").appendChild(row);
}

function collectContSteps() {
  const dim = state.data ? state.data.dim : Number($("dimInput").value) || 1;
  const rows = [...$("contStepRows").querySelectorAll(".step-row")];
  if (rows.length === 0) throw new Error("分支至少包含一个步骤（空片拒收）");
  return rows.map((row, i) => {
    const flag = Number(row.querySelector(".flag-sel").value);
    const g = parseVecText(row.querySelector(".in-g").value, dim, `第 ${i + 1} 步门控`);
    const x = parseVecText(row.querySelector(".in-x").value, dim, `第 ${i + 1} 步输入`);
    const y = parseVecText(row.querySelector(".in-y").value, dim, `第 ${i + 1} 步目标`);
    if (flag === 1 && g.some((v) => v < 0 || v > 1)) {
      throw new Error(`第 ${i + 1} 个有效步门控超出 [0,1]：[${g.join(", ")}]`);
    }
    const pack = (v) => (dim === 1 ? v[0] : v);
    return [flag, pack(g), pack(x), pack(y)];
  });
}

function renderContMetrics(c) {
  const statusEl = $("contStatus");
  const flagEl = $("contMainFlag");
  if (!c || !c.locked) {
    statusEl.className = "badge badge-muted";
    statusEl.textContent = "未锁组";
    flagEl.hidden = true;
    $("contLockedFinal").textContent = "—";
    $("contGroupLoss").textContent = "—";
    $("contGrad0").textContent = "—";
    $("contCounts").textContent = "—";
    return;
  }
  statusEl.className = "badge badge-locked";
  statusEl.textContent = `已锁组 · 前缀有效步 ${c.prefix_valid_steps}`;
  $("contLockedFinal").textContent = `[${fmtVec(c.locked_final, 9)}]`;
  $("contGroupLoss").textContent = c.group_loss === null ? "空（无有效支）" : fmt(c.group_loss, 9);
  $("contGrad0").textContent = c.initial_grad === null ? "—" : `[${fmtVec(c.initial_grad, 9)}]`;
  $("contCounts").textContent = `${c.valid_branch_count} / ${c.skipped_branch_count}`;
  if (c.main_changed) {
    flagEl.hidden = false;
    flagEl.innerHTML = '<span class="badge badge-changed">主区已变 · 回写将拒收</span>';
  } else {
    flagEl.hidden = true;
  }
}

function renderBranchTable(c) {
  const tbody = $("branchTbody");
  tbody.innerHTML = "";
  if (!c || !c.locked || c.branches.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="7" class="muted small" style="text-align:center;padding:16px">
      暂无续写分支 —— 锁组后按支号写入</td>`;
    tbody.appendChild(tr);
    return;
  }
  c.branches.forEach((b) => {
    const tr = document.createElement("tr");
    if (b.skipped) tr.classList.add("row-skip");
    const pct = Math.max(0, Math.min(100, b.weight * 100));
    const weightCell = b.skipped
      ? '<span class="tag-pad">跳过</span>'
      : `<span class="weight-bar" style="width:${Math.max(2, pct * 0.9)}px"></span>${fmt(b.weight, 6)}`;
    tr.innerHTML = `
      <td class="num"><b>${b.bid}</b></td>
      <td class="num">${fmt(b.score, 6)}</td>
      <td class="num">${b.valid_steps}${b.skipped ? ' <span class="tag-pad">全填充</span>' : ""}</td>
      <td class="num">${weightCell}</td>
      <td class="num">${b.avg_loss === null ? "—" : fmt(b.avg_loss, 8)}</td>
      <td class="num">${(b.endpoint || []).map((v) => fmt(v, 5)).join(", ")}</td>
      <td><button class="link-btn cont-withdraw" data-bid="${b.bid}" style="color:var(--danger)">撤回</button></td>`;
    tr.querySelector(".cont-withdraw").addEventListener("click", () =>
      withBusy(() => withdrawBranch(b.bid)));
    tbody.appendChild(tr);
  });
}

async function refreshContinuation() {
  try {
    const data = await api("GET", "/api/continuation");
    state.cont = data.continuation;
    renderContMetrics(state.cont);
    renderBranchTable(state.cont);
  } catch (err) {
    logLine(`拉取续写区失败：${err.message}`, "err");
  }
}

async function loadContDemo() {
  const data = await api("POST", "/api/demo/continuation", {});
  state.cont = data.continuation;
  renderDashboard(data.state);
  renderShardList();
  renderContMetrics(state.cont);
  renderBranchTable(state.cont);
  // 预置 1000 支的编辑器内容（含填充行）
  $("contStepRows").innerHTML = "";
  addContStepRow({ flag: 1, g: [1.0], x: [0.0], y: [1.0] });
  addContStepRow({ flag: 0, g: [9.0], x: [0.0], y: [0.0] });
  $("bidInput").value = 1000;
  $("scoreInput").value = 1;
  logLine(`续写样例已载入：组损=${fmt(state.cont.group_loss, 6)}，lr=1 回写得 1.926061`, "ok");
}

async function lockContinuation() {
  const data = await api("POST", "/api/continuation/lock", {});
  state.cont = data.continuation;
  renderContMetrics(state.cont);
  renderBranchTable(state.cont);
  logLine("已锁定主区有效链末态为共享前缀并建组", "ok");
}

async function unlockContinuation() {
  if (!window.confirm("解锁并清空全部续写分支？（主区不受影响）")) return;
  const data = await api("POST", "/api/continuation/unlock", {});
  state.cont = data.continuation;
  renderContMetrics(state.cont);
  renderBranchTable(state.cont);
  logLine("续写组已解锁并清空", "info");
}

async function writeBranch() {
  const bid = Number($("bidInput").value);
  if (!Number.isInteger(bid)) throw new Error("支号必须是整数");
  const score = Number($("scoreInput").value);
  if (!Number.isFinite(score)) throw new Error("分支分值必须有限");
  const steps = collectContSteps();
  const data = await api("POST",
    `/api/continuation/branches/${bid}/write`, { score, steps });
  state.cont = data.continuation;
  renderContMetrics(state.cont);
  await refreshContinuation();
  logLine(`支 ${bid} 写入成功（分值 ${score}，${steps.length} 行）`, "ok");
}

async function withdrawBranch(bid) {
  if (!window.confirm(`确认撤回支号 ${bid}？（未知支会被拒收）`)) return;
  const data = await api("DELETE", `/api/continuation/branches/${bid}`);
  state.cont = data.continuation;
  renderContMetrics(state.cont);
  await refreshContinuation();
  logLine(`支 ${bid} 已撤回`, "ok");
}

async function contWriteback() {
  const lr = Number($("contLrInput").value);
  if (!Number.isFinite(lr) || lr <= 0) throw new Error("回写步长必须是有限正数");
  const data = await api("POST", "/api/continuation/writeback", { lr });
  state.cont = data.continuation;
  renderContMetrics(state.cont);
  renderBranchTable(state.cont);
  renderDashboard(data.dashboard);
  logLine(`续写回写 lr=${lr}：s₀=[${fmtVec(data.dashboard.initial, 9)}]，` +
    `组损=${state.cont.group_loss === null ? "空" : fmt(state.cont.group_loss, 9)}`, "ok");
}

// ---------------------------------------------------------------------------
// 健康检查与初始化
// ---------------------------------------------------------------------------

async function checkHealth() {
  try {
    const h = await api("GET", "/api/health");
    const b = $("healthBadge");
    b.className = "badge badge-ok";
    b.textContent = `服务在线 · D=${h.engine.dim} · M=${h.engine.shard_count}`;
  } catch {
    const b = $("healthBadge");
    b.className = "badge badge-err";
    b.textContent = "服务离线";
  }
}

function bindEvents() {
  $("btnDemo").addEventListener("click", () => withBusy(loadCanonical));
  $("btnSelfcheck").addEventListener("click", runSelfcheck);
  $("btnCloseModal").addEventListener("click", () => { $("selfcheckModal").hidden = true; });
  $("selfcheckModal").addEventListener("click", (e) => {
    if (e.target === $("selfcheckModal")) $("selfcheckModal").hidden = true;
  });
  $("btnConfig").addEventListener("click", () => withBusy(resetConfig));
  $("btnInitialOnly").addEventListener("click", () => withBusy(resetInitialOnly));
  $("btnGd").addEventListener("click", () => withBusy(gdStep));
  $("btnSubmit").addEventListener("click", () => withBusy(submitShard));
  $("btnReplace").addEventListener("click", () => withBusy(replaceShard));
  $("btnDelete").addEventListener("click", () => withBusy(() => deleteShard(Number($("sidInput").value))));
  $("btnAddRow").addEventListener("click", () => addStepRow());
  $("btnContDemo").addEventListener("click", () => withBusy(loadContDemo));
  $("btnContLock").addEventListener("click", () => withBusy(lockContinuation));
  $("btnContUnlock").addEventListener("click", () => withBusy(unlockContinuation));
  $("btnBranchWrite").addEventListener("click", () => withBusy(writeBranch));
  $("btnContAddRow").addEventListener("click", () => addContStepRow());
  $("btnContWriteback").addEventListener("click", () => withBusy(contWriteback));
  $("dimInput").addEventListener("change", () => {
    const dim = Number($("dimInput").value);
    if (Number.isInteger(dim) && dim >= 1) {
      $("initialInput").placeholder = `例如 ${Array.from({ length: Math.min(dim, 4) }, () => "0").join(", ")}`;
    }
  });
}

async function init() {
  bindEvents();
  addStepRow({ flag: 1, g: [0.5], x: [1], y: [1] });
  addStepRow({ flag: 0, g: [9], x: [9], y: [-9] });
  addContStepRow({ flag: 1, g: [1.0], x: [0.0], y: [1.0] });
  addContStepRow({ flag: 0, g: [9.0], x: [0.0], y: [0.0] });
  try {
    const data = await api("GET", "/api/state");
    renderDashboard(data);
    renderShardList();
    if (data.shards && data.shards.some((s) => s.sid === 1)) {
      // 服务启动时已预载题面样例，自动展示 1 号片核验
      selectShard(1);
      seedCanonicalEditor();
      logLine("服务已预载题面边界样例；可直接查看右侧 1 号片梯度，或重新一键载入", "info");
    } else {
      logLine("核验台就绪（空会话）。可一键载入题面边界样例。", "info");
    }
    await refreshContinuation();
  } catch (err) {
    logLine(`初始化失败：${err.message}`, "err");
  }
  checkHealth();
  setInterval(checkHealth, 15000);
}

document.addEventListener("DOMContentLoaded", init);
