/* ==========================================================================
   智能旅行规划助手 - 前端交互逻辑
   零外部依赖：内置轻量 Markdown 渲染器 + 原生 fetch 读取 SSE 流式进度
   ========================================================================== */

(() => {
  "use strict";

  // ------------------------------------------------------------------
  // 状态
  // ------------------------------------------------------------------
  const state = {
    sessionId: "web_session",
    promptVersion: "v3",
    streaming: false,
    config: null,
  };

  // 工具中文别名（用于更友好的轨迹展示）
  const TOOL_LABELS = {
    get_date_info: "日历推算",
    get_weather: "实时天气",
    search_places_and_distance: "景点与距离",
    calculate_budget: "预算核算",
    search_travel_tips: "攻略检索",
  };

  // 精选城市攻略推荐（均覆盖本地景点库，点击触发智能体实时规划）
  const CITY_GUIDES = [
    { emoji: "🏖️", city: "青岛", days: "5天4夜", desc: "碧海蓝天 · 红瓦绿树", q: "帮我规划青岛5天4夜旅游行程，预算3000元，喜欢海边、海鲜和啤酒文化。" },
    { emoji: "🏯", city: "北京", days: "7天6夜", desc: "故宫长城 · 皇城根下", q: "帮我规划北京7天6夜旅游行程，预算5000元，想去故宫、长城和胡同。" },
    { emoji: "🐼", city: "成都", days: "3天2夜", desc: "大熊猫与慢生活", q: "帮我规划成都3天2夜旅游行程，预算2000元，喜欢大熊猫和地道美食。" },
    { emoji: "🏛️", city: "西安", days: "4天3夜", desc: "十三朝古都 · 兵马俑", q: "帮我规划西安4天3夜旅游行程，预算2500元，想去兵马俑和陕西历史博物馆。" },
    { emoji: "🌊", city: "三亚", days: "5天4夜", desc: "阳光沙滩 · 海岛度假", q: "帮我规划三亚5天4夜旅游行程，预算6000元，喜欢海岛和度假。" },
    { emoji: "🌺", city: "厦门", days: "4天3夜", desc: "鼓浪屿 · 文艺海风", q: "帮我规划厦门4天3夜旅游行程，预算2500元，喜欢鼓浪屿和海边。" },
    { emoji: "🌃", city: "重庆", days: "3天2夜", desc: "8D魔幻 · 火锅夜景", q: "帮我规划重庆3天2夜旅游行程，预算1800元，喜欢火锅和夜景。" },
    { emoji: "🍵", city: "杭州", days: "3天2夜", desc: "西湖烟雨 · 人文慢游", q: "帮我规划杭州3天2夜旅游行程，预算2000元，喜欢西湖和人文景观。" },
  ];

  const $ = (sel) => document.querySelector(sel);
  const messagesEl = $("#messages");
  const inputEl = $("#input");
  const sendBtn = $("#send-btn");
  const promptSelect = $("#prompt-select");
  const clearBtn = $("#clear-btn");
  const themeToggle = $("#theme-toggle");

  // ------------------------------------------------------------------
  // Markdown 渲染（覆盖 LLM 输出的标题/列表/表格/引用/代码/加粗等）
  // ------------------------------------------------------------------
  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function inlineMd(text) {
    let s = escapeHtml(text);
    const codeSpans = [];
    s = s.replace(/`([^`]+)`/g, (m, c) => {
      codeSpans.push(`<code>${c}</code>`);
      return "\u0000C" + (codeSpans.length - 1) + "\u0000";
    });
    // 链接 [text](url)
    s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (m, t, u) => {
      const safe = /^(https?:\/\/|mailto:|#|\/)/i.test(u) ? u : "#";
      return `<a href="${safe}" target="_blank" rel="noopener noreferrer">${t}</a>`;
    });
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    s = s.replace(/\u0000C(\d+)\u0000/g, (m, i) => codeSpans[+i]);
    return s;
  }

  function renderTable(lines) {
    const parseRow = (l) =>
      l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
    const header = parseRow(lines[0]);
    const rows = lines.slice(2).map(parseRow);
    let html = '<div class="table-wrap"><table><thead><tr>';
    header.forEach((c) => (html += `<th>${inlineMd(c)}</th>`));
    html += "</tr></thead><tbody>";
    rows.forEach((r) => {
      html += "<tr>";
      r.forEach((c) => (html += `<td>${inlineMd(c)}</td>`));
      html += "</tr>";
    });
    html += "</tbody></table></div>";
    return html;
  }

  function renderMarkdown(md) {
    const lines = String(md).replace(/\r\n?/g, "\n").split("\n");
    let html = "";
    let i = 0;
    let inList = null; // "ul" | "ol"
    let inQuote = false;

    const closeList = () => { if (inList) { html += `</${inList}>`; inList = null; } };
    const closeQuote = () => { if (inQuote) { html += "</blockquote>"; inQuote = false; } };

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      // 代码块
      if (/^```/.test(trimmed)) {
        closeList(); closeQuote();
        i++;
        const buf = [];
        while (i < lines.length && !/^```/.test(lines[i].trim())) { buf.push(lines[i]); i++; }
        i++; // 跳过结尾 ```
        html += `<pre><code>${escapeHtml(buf.join("\n"))}</code></pre>`;
        continue;
      }

      // 空行：结束列表 / 引用
      if (!trimmed) { closeList(); closeQuote(); i++; continue; }

      // 表格（当前行是表头且下一行是分隔线）
      if (/^\|.*\|$/.test(trimmed) && i + 1 < lines.length && /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())) {
        closeList(); closeQuote();
        const tbl = [];
        while (i < lines.length && /^\|.*\|$/.test(lines[i].trim())) { tbl.push(lines[i]); i++; }
        html += renderTable(tbl);
        continue;
      }

      // 引用
      if (/^\s*>\s?/.test(line)) {
        closeList();
        if (!inQuote) { html += "<blockquote>"; inQuote = true; }
        html += `<p>${inlineMd(line.replace(/^\s*>\s?/, ""))}</p>`;
        i++; continue;
      }
      closeQuote();

      // 标题
      const h = line.match(/^(#{1,6})\s+(.*)$/);
      if (h) { closeList(); const lvl = h[1].length; html += `<h${lvl}>${inlineMd(h[2])}</h${lvl}>`; i++; continue; }

      // 分隔线
      if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { closeList(); html += "<hr>"; i++; continue; }

      // 无序列表
      const ul = line.match(/^\s*[-*+]\s+(.*)$/);
      if (ul) {
        if (inList !== "ul") { closeList(); html += "<ul>"; inList = "ul"; }
        html += `<li>${inlineMd(ul[1])}</li>`; i++; continue;
      }

      // 有序列表
      const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ol) {
        if (inList !== "ol") { closeList(); html += "<ol>"; inList = "ol"; }
        html += `<li>${inlineMd(ol[1])}</li>`; i++; continue;
      }

      // 普通段落
      closeList();
      html += `<p>${inlineMd(line)}</p>`;
      i++;
    }

    closeList(); closeQuote();
    return html;
  }

  // ------------------------------------------------------------------
  // DOM 工具
  // ------------------------------------------------------------------
  function scrollToBottom() { messagesEl.scrollTop = messagesEl.scrollHeight; }

  function appendMessage(role, html, extraClass = "") {
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    wrap.innerHTML = `<div class="msg-role">${role === "user" ? "你" : "🧭 旅行助手"}</div><div class="bubble ${extraClass}">${html}</div>`;
    messagesEl.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendWorking() {
    const wrap = document.createElement("div");
    wrap.className = "working";
    wrap.innerHTML = `
      <div class="working-card">
        <div class="working-title"><span class="spinner"></span><span class="working-text">智能体正在规划，请稍候…</span></div>
        <div class="working-steps"></div>
      </div>`;
    messagesEl.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function setWorkingTitle(wrap, text) {
    wrap.querySelector(".working-text").textContent = text;
  }

  function addWorkingStep(wrap, html, done = false) {
    const steps = wrap.querySelector(".working-steps");
    const div = document.createElement("div");
    div.className = "working-step" + (done ? " done" : "");
    div.innerHTML = `<span class="dot"></span><span>${html}</span>`;
    steps.appendChild(div);
    scrollToBottom();
    return div;
  }

  // 实时进度事件 -> 工作卡片
  function handleStepEvent(wrap, ev) {
    switch (ev.type) {
      case "llm_thinking":
        setWorkingTitle(wrap, `第 ${ev.step} 步：智能体正在分析需求与规划工具调度…`);
        break;
      case "tool_start": {
        const label = TOOL_LABELS[ev.tool_name] || ev.tool_name;
        const args = JSON.stringify(ev.arguments || {}, null, 0);
        addWorkingStep(wrap, `正在调用 <span class="step-tool">${ev.tool_name}</span>${args ? ` ${escapeHtml(args)}` : ""}`, false);
        setWorkingTitle(wrap, `正在${label}…`);
        break;
      }
      case "tool_end": {
        const label = TOOL_LABELS[ev.tool_name] || ev.tool_name;
        addWorkingStep(wrap, `<span class="step-tool">${ev.tool_name}</span> ${label}完成 · ${ev.latency_ms}ms · ${escapeHtml(ev.summary || "")}`, true);
        break;
      }
      case "llm_force_finalize":
        setWorkingTitle(wrap, "已获取全部工具信息，正在整理最终方案…");
        break;
      case "done":
        setWorkingTitle(wrap, "生成完成，正在渲染回复…");
        break;
    }
  }

  // 构建最终回复气泡（含可折叠工具轨迹 + 安全徽章 + 统计）
  function renderResult(wrap, data) {
    const reply = data.reply || "";
    const blocked = !!data.blocked;
    const toolCalls = data.tool_calls || [];
    const safety = data.safety_events || [];
    const meta = data.metadata || {};

    let html = renderMarkdown(reply);

    // 安全徽章
    if (safety.length) {
      html += '<div class="safety-badges">' + safety.map((s) => {
        const label = { blocked: "🛡️ 已拦截", annotated: "ℹ️ 已标注", warned: "⚠️ 已提醒" }[s.action] || s.action;
        return `<span class="safety-badge ${s.action}">${label} · ${escapeHtml(s.event_type)}</span>`;
      }).join("") + "</div>";
    }

    // 工具调用轨迹（可折叠）
    if (toolCalls.length) {
      const toolsHtml = toolCalls.map((t) => {
        const label = TOOL_LABELS[t.tool_name] || t.tool_name;
        const args = t.arguments && Object.keys(t.arguments).length
          ? `<pre class="args">${escapeHtml(JSON.stringify(t.arguments, null, 2))}</pre>` : "";
        return `
          <div class="trace-tool">
            <div class="trace-tool-head">
              <span class="status-pill ${t.status}">${t.status === "success" ? "✓" : t.status === "fallback" ? "⚠" : "✕"}</span>
              <span class="tool-name">${t.tool_name}</span>
              <span class="meta">${label} · ${t.latency_ms}ms</span>
            </div>
            ${t.source ? `<div class="source">数据来源：${escapeHtml(t.source)}</div>` : ""}
            ${t.result_summary ? `<div class="summary">${escapeHtml(t.result_summary)}</div>` : ""}
            ${args}
          </div>`;
      }).join("");

      const steps = meta.total_steps || 0;
      html += `
        <details class="trace">
          <summary>🔍 查看智能体运行轨迹（${toolCalls.length} 次工具调用 · ${steps} 步 · ${meta.latency_ms || 0}ms）</summary>
          <div class="trace-body">
            ${toolsHtml}
            <div class="trace-meta">
              <b>模型</b> ${escapeHtml(meta.model || "—")} ·
              <b>Prompt</b> ${escapeHtml(meta.prompt_version || "—")} ·
              <b>Tokens</b> ${meta.total_tokens || 0}
            </div>
          </div>
        </details>`;
    }

    wrap.remove();
    appendMessage("assistant", html, blocked ? "blocked" : "");
  }

  function showError(wrap, message, isConfig = false) {
    wrap.remove();
    if (isConfig) {
      appendMessage("assistant", `<p>⚠️ <strong>未配置大模型 API Key</strong></p><p>${escapeHtml(message)}</p><p>可先用 <code>python web_app.py --mock</code> 体验本地 Mock 模式（仍会调用真实工具与安全护栏）。</p>`);
    } else {
      appendMessage("assistant", `<p>⚠️ <strong>运行异常</strong></p><p>${escapeHtml(message)}</p>`);
    }
  }

  // ------------------------------------------------------------------
  // 发送消息（SSE 流式）
  // ------------------------------------------------------------------
  async function sendMessage(text) {
    if (state.streaming) return;
    const message = (text || "").trim();
    if (!message) return;

    state.streaming = true;
    sendBtn.disabled = true;

    appendMessage("user", escapeHtml(message));
    const wrap = appendWorking();

    let resultData = null;
    let errMsg = null;
    let isConfigError = false;

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message,
          session_id: state.sessionId,
          prompt_version: state.promptVersion,
        }),
      });

      if (!resp.ok || !resp.body) {
        throw new Error(`请求失败（HTTP ${resp.status}）`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let idx;
        while ((idx = buffer.indexOf("\n\n")) !== -1) {
          const raw = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const line = raw.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;

          let ev;
          try { ev = JSON.parse(payload); } catch (e) { continue; }

          if (ev.type === "result") {
            resultData = ev.data;
          } else if (ev.type === "config_error") {
            isConfigError = true; errMsg = ev.message;
          } else if (ev.type === "error") {
            errMsg = ev.message;
          } else {
            handleStepEvent(wrap, ev);
          }
        }
      }
    } catch (err) {
      errMsg = String(err && err.message ? err.message : err);
    } finally {
      state.streaming = false;
      sendBtn.disabled = false;
    }

    if (resultData) {
      renderResult(wrap, resultData);
    } else if (errMsg) {
      showError(wrap, errMsg, isConfigError);
    } else {
      showError(wrap, "未收到有效回复，请重试。");
    }
  }

  // ------------------------------------------------------------------
  // 配置加载
  // ------------------------------------------------------------------
  async function loadConfig() {
    try {
      const r = await fetch("/api/config");
      state.config = await r.json();
    } catch (e) {
      state.config = null;
    }

    // Prompt 版本选择器
    const versions = (state.config && state.config.prompt_versions) || ["v3"];
    const labels = { v1: "V1 · 基础", v2: "V2 · 结构化", v2_5_failed: "V2.5 · 失败留痕", v3: "V3 · 正式版" };
    promptSelect.innerHTML = versions.map((v) =>
      `<option value="${v}">${labels[v] || v}</option>`).join("");
    promptSelect.value = (state.config && state.config.current_prompt) || "v3";
    state.promptVersion = promptSelect.value;

    // 系统状态
    const mock = !!(state.config && state.config.mock_mode);
    $("#mode-badge").textContent = mock ? "本地 Mock 模式" : "真实大模型模式";
    $("#mode-badge").className = "badge " + (mock ? "mock" : "real");
    $("#model-name").textContent = (state.config && state.config.model) || "—";
    $("#prompt-current").textContent = state.promptVersion;

    // 工具列表
    const tools = (state.config && state.config.tools) || [];
    $("#tools-list").innerHTML = tools.map((t) =>
      `<span class="chip">${t}</span>`).join("");

    // 精选攻略卡片
    renderGuideCards();

    // 欢迎消息
    renderWelcome(mock);
  }

  function renderWelcome(mock) {
    messagesEl.innerHTML = "";
    const tips = mock
      ? "<p>当前为 <strong>本地 Mock 模式</strong>，点击右侧任意城市即可体验完整规划流程；填入 <code>.env</code> 中的 <code>LLM_API_KEY</code> 后启用真实大模型。</p>"
      : "<p>告诉我你的<strong>目的地、天数、预算和偏好</strong>，我会查询实时天气、推算日期、核算预算，为你定制可执行的行程。</p>";
    appendMessage("assistant", `<h2>👋 你好，我是智能旅行规划助手</h2>${tips}<p>也可以直接在右侧「精选攻略」点选一座城市试试。</p>`);
  }

  // ------------------------------------------------------------------
  // 事件绑定
  // ------------------------------------------------------------------
  function autoResize() {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
  }

  function doSend() {
    const text = inputEl.value;
    inputEl.value = "";
    autoResize();
    sendMessage(text);
  }

  sendBtn.addEventListener("click", doSend);
  inputEl.addEventListener("input", autoResize);
  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); doSend(); }
  });

  // 精选攻略卡片
  function renderGuideCards() {
    const grid = $("#guide-grid");
    if (!grid) return;
    grid.innerHTML = CITY_GUIDES.map((g) => `
      <button class="guide-card" data-q="${escapeHtml(g.q)}" title="规划${g.city}${g.days}行程">
        <span class="guide-emoji">${g.emoji}</span>
        <span class="guide-city">${g.city}<span class="guide-days">${g.days}</span></span>
        <span class="guide-desc">${g.desc}</span>
      </button>`).join("");
    grid.querySelectorAll(".guide-card").forEach((card) => {
      card.addEventListener("click", () => sendMessage(card.dataset.q));
    });
  }

  // 切换 Prompt 版本
  promptSelect.addEventListener("change", async () => {
    const v = promptSelect.value;
    try {
      const r = await fetch("/api/set_prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt_version: v }),
      });
      if (r.ok) {
        state.promptVersion = v;
        $("#prompt-current").textContent = v;
        messagesEl.innerHTML = "";
        renderWelcome(state.config && state.config.mock_mode);
      } else {
        promptSelect.value = state.promptVersion;
      }
    } catch (e) {
      promptSelect.value = state.promptVersion;
    }
  });

  // 清空对话
  clearBtn.addEventListener("click", async () => {
    try { await fetch("/api/reset", { method: "POST" }); } catch (e) { /* ignore */ }
    messagesEl.innerHTML = "";
    renderWelcome(state.config && state.config.mock_mode);
  });

  // 主题切换
  const savedTheme = localStorage.getItem("tpa-theme") || "light";
  document.documentElement.setAttribute("data-theme", savedTheme);
  themeToggle.textContent = savedTheme === "dark" ? "☀️" : "🌙";
  themeToggle.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    themeToggle.textContent = next === "dark" ? "☀️" : "🌙";
    localStorage.setItem("tpa-theme", next);
  });

  // 初始化
  loadConfig();
})();
