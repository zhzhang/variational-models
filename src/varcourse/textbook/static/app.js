/* Interactive textbook front end: routing, chapter rendering, LaTeX answer boxes, grading. */
(() => {
  "use strict";

  const MATH_DELIMS = [
    { left: "$$", right: "$$", display: true },
    { left: "\\[", right: "\\]", display: true },
    { left: "\\(", right: "\\)", display: false },
    { left: "$", right: "$", display: false },
  ];
  const KATEX_OPTS = {
    delimiters: MATH_DELIMS, throwOnError: false, strict: "ignore",
    macros: {
      "\\E": "\\mathbb{E}", "\\KL": "\\mathrm{KL}", "\\R": "\\mathbb{R}", "\\N": "\\mathcal{N}",
      "\\L": "\\mathcal{L}", "\\given": "\\mid", "\\d": "\\mathrm{d}",
    },
  };
  const SNIPPETS = [
    ["E", "\\mathbb{E}_{q}\\left[  \\right]"], ["KL", "\\mathrm{KL}(q \\,\\|\\, p)"], ["frac", "\\frac{}{}"],
    ["∇", "\\nabla_\\phi"], ["∑", "\\sum_{k=1}^{K}"], ["∫", "\\int  \\, dz"], ["N", "\\mathcal{N}(\\mu, \\sigma^2)"],
    ["log", "\\log"], ["ᾱ", "\\bar\\alpha_t"], ["align", "\\begin{aligned}\n  &=  \\\\\n  &= \n\\end{aligned}"],
    ["$$", "$$\n\n$$"],
  ];
  const VERDICT_LABEL = {
    correct: "Correct", mostly_correct: "Mostly correct", partially_correct: "Partially correct",
    incorrect: "Incorrect", incomplete: "Incomplete",
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    for (const c of children) n.append(c);
    return n;
  };
  const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function typeset(node) {
    if (window.renderMathInElement) window.renderMathInElement(node, KATEX_OPTS);
  }

  // Minimal Markdown for grader feedback: paragraphs, bold, italics, inline code. Math left for KaTeX.
  function miniMarkdown(text) {
    const parts = [];
    // Protect math so the emphasis regexes cannot touch it.
    const protect = (s) => s.replace(/\$\$[\s\S]+?\$\$|\$[^$\n]+?\$/g, (m) => { parts.push(m); return `\u0000${parts.length - 1}\u0000`; });
    let s = escapeHtml(protect(text || ""));
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|[\s(])\*([^*\n]+)\*/g, "$1<i>$2</i>");
    s = s.split(/\n{2,}/).map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`).join("");
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => escapeHtml(parts[+i]));
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
    let body = null;
    try { body = await res.json(); } catch { /* empty */ }
    if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
    return body;
  }

  const state = { chapters: [], status: null };

  async function loadSidebar() {
    [state.chapters, state.status] = await Promise.all([api("/api/chapters"), api("/api/status")]);
    const toc = $("#toc");
    toc.innerHTML = "";
    state.chapters.forEach((c, i) => {
      const pct = c.score == null ? 0 : Math.round(100 * c.score);
      toc.append(el("li", {}, el("a", { href: `#/${c.id}`, "data-id": c.id, html:
        `${i}. ${escapeHtml(c.title)}<div class="meta"><span>${c.hours} h</span><span>${c.n_exercises ? pct + "%" : ""}</span></div>` +
        (c.n_exercises ? `<div class="bar"><i style="width:${pct}%"></i></div>` : "") })));
    });
    const st = $("#status");
    if (state.status.grader_configured) {
      st.className = "status ok";
      st.innerHTML = `<b>Grader ready</b><br>Model: <code>${escapeHtml(state.status.model)}</code>`;
    } else {
      st.className = "status missing";
      st.innerHTML = "<b>Grader not configured</b><br>Add <code>ANTHROPIC_API_KEY</code> to <code>.env</code> in the repo root and restart the server. Everything else works without it.";
    }
    typeset(toc);
  }

  function highlightToc(id) {
    document.querySelectorAll(".toc a").forEach((a) => a.classList.toggle("active", a.dataset.id === id));
  }

  function renderHome() {
    highlightToc(null);
    const main = $("#main");
    const total = state.chapters.reduce((s, c) => s + c.hours, 0);
    const nEx = state.chapters.reduce((s, c) => s + c.n_exercises, 0);
    main.innerHTML = `<h1>Variational Models in Machine Learning</h1>
      <div class="chapter-meta">${state.chapters.length} chapters · ${total.toFixed(1)} hours · ${nEx} graded derivations</div>
      <p>One idea runs through the whole course: when a posterior or likelihood is intractable, optimise a lower bound on it instead. You will follow that idea from the variational free energy of statistical physics, through EM, mean-field and black-box VI, to VAEs, normalizing flows and diffusion models, which turn out to be hierarchical VAEs with a fixed encoder.</p>
      <p>Each chapter has animated demos, derivations you write in LaTeX and get graded by Claude, and a code lab whose functions are checked by <code>pytest</code>. Write the derivations on paper first; type the key steps into the answer box.</p>`;
    const grid = el("div", { class: "home-grid" });
    state.chapters.forEach((c, i) => grid.append(el("a", { class: "home-card", href: `#/${c.id}`, html:
      `<div class="n">Chapter ${i}</div><div class="t">${escapeHtml(c.title)}</div><div class="m">${c.hours} h · ${c.n_exercises} exercises${c.score != null && c.n_exercises ? " · " + Math.round(100 * c.score) + "% done" : ""}</div>` })));
    main.append(grid);
    typeset(main);
  }

  async function renderChapter(id) {
    highlightToc(id);
    const main = $("#main");
    main.innerHTML = '<div class="loading">Loading chapter...</div>';
    let ch;
    try { ch = await api(`/api/chapters/${encodeURIComponent(id)}`); } catch (e) {
      main.innerHTML = `<div class="error-box">${escapeHtml(e.message)}</div>`; return;
    }
    const idx = state.chapters.findIndex((c) => c.id === id);
    main.innerHTML = `<h1>${escapeHtml(ch.title)}</h1><div class="chapter-meta">Chapter ${idx} · about ${ch.hours} hours · ${Object.keys(ch.exercises).length} graded exercises</div>` + ch.html;
    const nav = el("div", { class: "chapter-nav" });
    nav.append(ch.nav.prev ? el("a", { href: `#/${ch.nav.prev}` }, "← Previous") : el("span"));
    nav.append(ch.nav.next ? el("a", { href: `#/${ch.nav.next}` }, "Next →") : el("span"));
    main.append(nav);
    main.querySelectorAll(".exercise").forEach((node) => mountExercise(node, ch.exercises[node.dataset.exerciseId]));
    typeset(main);
    main.querySelectorAll("figure.anim").forEach((fig) => {
      const name = fig.dataset.anim, fn = window.VarAnims && window.VarAnims[name];
      const stage = $(".anim-stage", fig);
      if (fn) { try { fn(stage); } catch (e) { stage.textContent = `Animation error: ${e.message}`; console.error(e); } }
      else stage.textContent = `Unknown animation: ${name}`;
    });
    window.scrollTo(0, 0);
  }

  function draftKey(id) { return `varcourse:draft:${id}`; }

  function mountExercise(node, ex) {
    if (!ex) { node.textContent = "Missing exercise data."; return; }
    const prog = ex.progress;
    const badge = prog && prog.best != null ? `<span class="ex-badge badge-${prog.best >= 0.8 ? "correct" : prog.best >= 0.4 ? "partially_correct" : "incorrect"}">best ${Math.round(prog.best * 100)}%</span>` : "";
    node.innerHTML = `<div class="ex-head"><span class="title">${escapeHtml(ex.title)}${badge}</span><span class="tag">${escapeHtml(ex.id)} · ${ex.points} pts</span></div>`;
    const body = el("div", { class: "ex-body" });
    body.append(el("div", { class: "ex-prompt", html: ex.prompt_html }));

    const ta = el("textarea", { spellcheck: "false", placeholder: "Write your derivation. Use $...$ for inline math and $$...$$ (or \\[...\\]) for display. Ctrl/Cmd+Enter to grade." });
    ta.value = localStorage.getItem(draftKey(ex.id)) || "";
    const preview = el("div", { class: "ex-preview" });
    const toolbar = el("div", { class: "ex-toolbar" });
    SNIPPETS.forEach(([label, snippet]) => toolbar.append(el("button", { type: "button", title: snippet, onclick: () => insertAt(ta, snippet) }, label)));

    let timer = null;
    const updatePreview = () => {
      const v = ta.value.trim();
      if (v) { preview.innerHTML = ""; preview.append(el("div", { class: "pre" }, ta.value)); }
      else preview.innerHTML = '<span class="ph">Live preview of your LaTeX appears here.</span>';
      typeset(preview);
      localStorage.setItem(draftKey(ex.id), ta.value);
    };
    ta.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(updatePreview, 250); });

    const gradeBtn = el("button", { class: "primary", type: "button" }, "Grade with Claude");
    const solBtn = el("button", { type: "button" }, "Show reference solution");
    const info = el("span", {}, "");
    const out = el("div");
    const sol = el("div");
    const history = el("details", { class: "history" }, el("summary", {}, "Previous attempts"));
    history.addEventListener("toggle", () => { if (history.open) loadHistory(ex.id, history, ta, updatePreview); });

    async function grade() {
      if (!ta.value.trim()) { info.textContent = "Write an answer first."; return; }
      gradeBtn.disabled = true; info.textContent = "Grading... (usually 10-30 s)";
      out.innerHTML = "";
      try {
        const r = await api("/api/grade", { method: "POST", body: JSON.stringify({ exercise_id: ex.id, answer: ta.value }) });
        out.append(renderFeedback(r));
        info.textContent = "";
        refreshSidebarScores();
      } catch (e) {
        out.append(el("div", { class: "error-box" }, e.message));
        info.textContent = "";
      } finally { gradeBtn.disabled = false; }
    }
    gradeBtn.addEventListener("click", grade);
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); grade(); }
      if (e.key === "Tab") { e.preventDefault(); insertAt(ta, "  "); }
    });
    solBtn.addEventListener("click", async () => {
      if (sol.innerHTML) { sol.innerHTML = ""; solBtn.textContent = "Show reference solution"; return; }
      if (!(prog && prog.attempts) && !confirm("You have not attempted this yet. Reveal the reference solution anyway?")) return;
      try {
        const s = await api(`/api/exercises/${encodeURIComponent(ex.id)}/solution`);
        sol.innerHTML = `<div class="solution"><div class="solution-title">Reference solution</div>${s.html}</div>`;
        typeset(sol); solBtn.textContent = "Hide reference solution";
      } catch (e) { sol.innerHTML = `<div class="error-box">${escapeHtml(e.message)}</div>`; }
    });

    const editor = el("div", { class: "ex-editor" }, ta, preview);
    const actions = el("div", { class: "ex-actions" }, gradeBtn, solBtn, info, el("span", { class: "spacer" }));
    body.append(toolbar, editor, actions, out, sol, history);
    node.append(body);
    updatePreview();
  }

  function insertAt(ta, text) {
    const [s, e] = [ta.selectionStart, ta.selectionEnd];
    ta.value = ta.value.slice(0, s) + text + ta.value.slice(e);
    ta.focus(); ta.selectionStart = ta.selectionEnd = s + text.length;
    ta.dispatchEvent(new Event("input"));
  }

  function renderFeedback(r) {
    const box = el("div", { class: "feedback" });
    box.innerHTML = `<div><span class="verdict v-${r.verdict}">${VERDICT_LABEL[r.verdict] || r.verdict}</span> · ${Math.round(r.score * 100)}%</div>` +
      `<div>${miniMarkdown(r.summary)}</div>`;
    if (r.steps && r.steps.length) {
      const ul = el("ul", { class: "steps" });
      r.steps.forEach((s) => ul.append(el("li", { class: s.assessment, html: `<span class="step-name">${miniMarkdown(s.step).replace(/^<p>|<\/p>$/g, "")}</span> ${miniMarkdown(s.comment)}` })));
      box.append(ul);
    }
    if (r.hint) box.append(el("div", { class: "hint", html: `<b>Hint.</b> ${miniMarkdown(r.hint)}` }));
    if (r.latex_notes) box.append(el("div", { class: "hint", html: `<b>Notation.</b> ${miniMarkdown(r.latex_notes)}` }));
    if (r.model) box.append(el("div", { class: "tag", style: "font-family:var(--sans);font-size:12px;color:var(--muted);margin-top:6px" }, `graded by ${r.model}`));
    typeset(box);
    return box;
  }

  async function loadHistory(id, details, ta, updatePreview) {
    const list = await api(`/api/exercises/${encodeURIComponent(id)}/attempts`);
    details.querySelectorAll("ul,.ph").forEach((n) => n.remove());
    if (!list.length) { details.append(el("div", { class: "ph" }, "No graded attempts yet.")); return; }
    const ul = el("ul");
    list.forEach((a) => {
      const when = new Date(a.created_at * 1000).toLocaleString();
      const li = el("li", { html: `${when} · <span class="v-${a.result.verdict}">${VERDICT_LABEL[a.result.verdict]}</span> ${Math.round(a.result.score * 100)}% ` });
      li.append(el("button", { type: "button", onclick: () => { ta.value = a.answer; updatePreview(); } }, "load answer"));
      li.append(" ", el("button", { type: "button", onclick: (ev) => { const fb = renderFeedback(a.result); ev.target.replaceWith(fb); } }, "show feedback"));
      ul.append(li);
    });
    details.append(ul);
  }

  async function refreshSidebarScores() {
    const active = location.hash.replace(/^#\//, "");
    await loadSidebar();
    highlightToc(active);
  }

  async function route() {
    updateChatContext();
    const id = location.hash.replace(/^#\/?/, "");
    if (!id) renderHome(); else await renderChapter(id);
  }

  const CHAT_KEY = "varcourse:chat";
  const CHAT_OPEN_KEY = "varcourse:chat-open";
  const chatMessages = [];
  let pendingSelection = "";
  let chatUserToggled = false;

  function currentChapter() {
    const id = location.hash.replace(/^#\/?/, "");
    return state.chapters.find((c) => c.id === id) || null;
  }

  function updateChatContext() {
    const label = $("#chat-context");
    if (!label) return;
    const ch = currentChapter();
    label.textContent = ch ? ch.title : "Highlight a passage, then ask";
  }

  function chatOpenPreference() {
    const saved = sessionStorage.getItem(CHAT_OPEN_KEY);
    if (saved === "1" || saved === "0") return saved === "1";
    return window.innerWidth > 1280;
  }

  function setChatOpen(open, persist) {
    document.body.classList.toggle("chat-collapsed", !open);
    if (persist) {
      chatUserToggled = true;
      try { sessionStorage.setItem(CHAT_OPEN_KEY, open ? "1" : "0"); } catch { /* ignore */ }
    }
  }

  function loadChatMessages() {
    try {
      const saved = JSON.parse(sessionStorage.getItem(CHAT_KEY) || "[]");
      if (Array.isArray(saved)) saved.forEach((m) => { if (m && (m.role === "user" || m.role === "assistant") && m.content) chatMessages.push(m); });
    } catch { /* ignore */ }
  }

  function saveChatMessages() {
    try { sessionStorage.setItem(CHAT_KEY, JSON.stringify(chatMessages.slice(-30))); } catch { /* ignore */ }
  }

  function renderChat() {
    const log = $("#chat-log");
    log.innerHTML = "";
    if (!chatMessages.length) {
      log.append(el("div", { class: "chat-empty" }, "Highlight a passage in the chapter and press “Ask about this”, or just type a question."));
      return;
    }
    for (const m of chatMessages) {
      const bubble = el("div", { class: `chat-msg ${m.role}` });
      bubble.append(el("div", { class: "who" }, m.role === "user" ? "You" : "Tutor"));
      if (m.selection) bubble.append(el("div", { class: "quote" }, m.selection.length > 280 ? m.selection.slice(0, 280) + "…" : m.selection));
      if (m.pending) bubble.append(el("div", { class: "chat-empty" }, "Thinking…"));
      else if (m.error) bubble.append(el("div", { class: "error-box" }, m.content));
      else if (m.role === "assistant") bubble.append(el("div", { html: miniMarkdown(m.content) }));
      else bubble.append(el("div", {}, m.content));
      log.append(bubble);
      if (m.role === "assistant" && !m.pending) typeset(bubble);
    }
    log.scrollTop = log.scrollHeight;
  }

  function setQuote(text) {
    pendingSelection = text || "";
    const box = $("#chat-quote");
    const label = $("#chat-quote-text");
    if (!pendingSelection) { box.hidden = true; label.textContent = ""; return; }
    label.textContent = pendingSelection.length > 280 ? pendingSelection.slice(0, 280) + "…" : pendingSelection;
    box.hidden = false;
  }

  function readMainSelection() {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
    const node = sel.anchorNode;
    const elNode = node && (node.nodeType === 1 ? node : node.parentElement);
    if (!elNode || !elNode.closest("#main")) return null;
    if (elNode.closest("textarea, input, select, #ask-pop")) return null;
    const text = sel.toString().replace(/\s+\n/g, "\n").trim();
    if (text.length < 2) return null;
    return { text: text.slice(0, 6000), rect: sel.getRangeAt(0).getBoundingClientRect() };
  }

  function hideAskPop() { const pop = $("#ask-pop"); if (pop) pop.hidden = true; }

  function refreshAskPop() {
    const pop = $("#ask-pop");
    const found = readMainSelection();
    if (!found) { pop.hidden = true; return; }
    pop.hidden = false;
    pop.dataset.text = found.text;
    const margin = 8;
    const top = Math.min(window.innerHeight - 40, Math.max(8, found.rect.bottom + margin));
    const left = Math.min(window.innerWidth - 140, Math.max(8, found.rect.left));
    pop.style.top = `${top}px`;
    pop.style.left = `${left}px`;
  }

  async function sendChat(question) {
    const selection = pendingSelection;
    const history = chatMessages.filter((m) => !m.pending && !m.error).slice(-12).map((m) => ({
      role: m.role,
      content: m.role === "user" && m.selection ? `About this passage:\n${m.selection}\n\n${m.content}` : m.content,
    }));
    chatMessages.push({ role: "user", content: question, selection });
    const pending = { role: "assistant", content: "", pending: true };
    chatMessages.push(pending);
    setQuote("");
    renderChat();
    const send = $("#chat-send");
    const input = $("#chat-input");
    send.disabled = true;
    input.disabled = true;
    try {
      const ch = currentChapter();
      const res = await api("/api/chat", {
        method: "POST",
        body: JSON.stringify({
          message: question,
          selection,
          chapter_id: ch ? ch.id : null,
          history,
        }),
      });
      pending.pending = false;
      pending.content = res.reply || "";
    } catch (e) {
      pending.pending = false;
      pending.error = true;
      pending.content = e.message;
    } finally {
      send.disabled = false;
      input.disabled = false;
      saveChatMessages();
      renderChat();
      input.focus();
    }
  }

  function initChat() {
    loadChatMessages();
    setChatOpen(chatOpenPreference(), false);
    chatUserToggled = sessionStorage.getItem(CHAT_OPEN_KEY) != null;
    renderChat();
    updateChatContext();
    $("#chat-collapse").addEventListener("click", () => setChatOpen(false, true));
    $("#chat-reopen").addEventListener("click", () => { setChatOpen(true, true); $("#chat-input").focus(); });
    $("#chat-quote-clear").addEventListener("click", () => setQuote(""));
    $("#chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("#chat-input");
      const q = input.value.trim();
      if (!q) return;
      input.value = "";
      sendChat(q);
    });
    $("#chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#chat-form").requestSubmit(); }
    });
    $("#ask-pop").addEventListener("mousedown", (e) => e.preventDefault());
    $("#ask-pop").addEventListener("click", () => {
      const text = $("#ask-pop").dataset.text || "";
      if (!text) return;
      setQuote(text);
      hideAskPop();
      window.getSelection().removeAllRanges();
      setChatOpen(true, true);
      $("#chat-input").focus();
    });
    document.addEventListener("mouseup", (e) => {
      if (e.target.closest && e.target.closest("#ask-pop")) return;
      setTimeout(refreshAskPop, 0);
    });
    document.addEventListener("keyup", (e) => {
      if (e.key === "Shift" || e.key.startsWith("Arrow")) refreshAskPop();
    });
    document.addEventListener("scroll", hideAskPop, true);
    window.addEventListener("resize", () => {
      hideAskPop();
      if (!chatUserToggled) setChatOpen(window.innerWidth > 1280, false);
    });
  }

  window.addEventListener("hashchange", route);
  window.addEventListener("DOMContentLoaded", async () => {
    initChat();
    try { await loadSidebar(); } catch (e) { $("#main").innerHTML = `<div class="error-box">Could not reach the server: ${escapeHtml(e.message)}</div>`; return; }
    updateChatContext();
    if (state.status && !state.status.grader_configured && !chatMessages.length) {
      $("#chat-log").innerHTML = "";
      $("#chat-log").append(el("div", { class: "chat-empty" }, "Add ANTHROPIC_API_KEY to .env and restart the server to ask questions. Highlighting a passage still works once the key is set."));
    }
    route();
  });
})();
