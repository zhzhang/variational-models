/* Canvas animations for the textbook. Each is registered by name and mounted into a <div class="anim-stage">.
   All maths is computed in the browser; Gaussian-mixture examples use exact scores/velocities so the
   pictures show the ideal behaviour of each algorithm. */
(() => {
  "use strict";
  const A = (window.VarAnims = window.VarAnims || {});
  const register = (name, fn) => { A[name] = fn; };

  // ---------- utilities ----------
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || "#888";
  const theme = () => ({
    ink: css("--ink"), muted: css("--muted"), rule: css("--rule"), accent: css("--accent"),
    good: css("--good"), warn: css("--warn"), bad: css("--bad"), panel: css("--panel"),
  });
  const PALETTE = ["#4c6ef5", "#f76707", "#12b886", "#e64980", "#7950f2", "#fab005", "#15aabf", "#82c91e"];

  function mulberry32(seed) {
    return () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  function makeRandn(rand) {
    let spare = null;
    return () => {
      if (spare !== null) { const s = spare; spare = null; return s; }
      let u = 0, v = 0; while (u === 0) u = rand(); v = rand();
      const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v); return r * Math.cos(2 * Math.PI * v);
    };
  }
  let seedCounter = 12345;
  const newRng = () => { const rand = mulberry32(seedCounter++); return { rand, randn: makeRandn(rand) }; };

  function canvas(stage, w = 760, h = 340) {
    const c = document.createElement("canvas");
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr; c.height = h * dpr; c.style.aspectRatio = `${w} / ${h}`;
    const ctx = c.getContext("2d"); ctx.scale(dpr, dpr);
    stage.append(c);
    return { c, ctx, w, h };
  }
  function controls(stage) { const d = document.createElement("div"); d.className = "anim-controls"; stage.append(d); return d; }
  function slider(ctrl, label, min, max, step, value, onInput, fmt = (v) => v.toFixed(2)) {
    const lab = document.createElement("label"); const inp = document.createElement("input"); const out = document.createElement("span");
    Object.assign(inp, { type: "range", min, max, step, value }); out.className = "readout"; out.textContent = fmt(+value);
    lab.append(label, inp, out); ctrl.append(lab);
    inp.addEventListener("input", () => { out.textContent = fmt(+inp.value); onInput(+inp.value); });
    return { get value() { return +inp.value; }, set value(v) { inp.value = v; out.textContent = fmt(+v); } };
  }
  function button(ctrl, label, onClick) { const b = document.createElement("button"); b.type = "button"; b.textContent = label; b.addEventListener("click", onClick); ctrl.append(b); return b; }
  function readout(ctrl) { const s = document.createElement("span"); s.className = "readout"; ctrl.append(s); return s; }

  /** requestAnimationFrame loop that pauses off-screen and stops once the stage leaves the DOM. */
  function loop(stage, frame) {
    let visible = true, raf = null, last = performance.now();
    const io = new IntersectionObserver((es) => { visible = es[0].isIntersecting; if (visible && !raf) tick(performance.now()); });
    io.observe(stage);
    function tick(now) {
      raf = null;
      if (!stage.isConnected) { io.disconnect(); return; }
      if (!visible) return;
      const dt = Math.max(0, Math.min(0.1, (now - last) / 1000)); last = Math.max(last, now);
      frame(dt);
      raf = requestAnimationFrame(tick);
    }
    raf = requestAnimationFrame(tick);
  }

  /** Linear map from data coordinates to a pixel rectangle. */
  function axes(x0, x1, y0, y1, rect) {
    const sx = (x) => rect.x + ((x - x0) / (x1 - x0)) * rect.w;
    const sy = (y) => rect.y + rect.h - ((y - y0) / (y1 - y0)) * rect.h;
    return { sx, sy, rect, x0, x1, y0, y1 };
  }
  function frame(ctx, ax, t) { ctx.strokeStyle = t.rule; ctx.lineWidth = 1; ctx.strokeRect(ax.rect.x, ax.rect.y, ax.rect.w, ax.rect.h); }
  function text(ctx, s, x, y, color, align = "left", size = 12, weight = "") {
    ctx.fillStyle = color; ctx.font = `${weight} ${size}px -apple-system, Segoe UI, Roboto, sans-serif`; ctx.textAlign = align; ctx.fillText(s, x, y);
  }
  function curve(ctx, xs, ys, ax, color, width = 2, fill = null) {
    ctx.beginPath();
    xs.forEach((x, i) => { const px = ax.sx(x), py = ax.sy(ys[i]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    if (fill) { ctx.lineTo(ax.sx(xs[xs.length - 1]), ax.sy(0)); ctx.lineTo(ax.sx(xs[0]), ax.sy(0)); ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); }
    else { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke(); }
  }
  function dot(ctx, x, y, r, color) { ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill(); }
  function withAlpha(hex, a) {
    if (!hex.startsWith("#")) return hex;
    const n = parseInt(hex.length === 4 ? hex.slice(1).split("").map((c) => c + c).join("") : hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }
  function ellipse(ctx, ax, mx, my, cov, k, color, width = 2) {
    // k-sigma ellipse of a 2x2 covariance.
    const a = cov[0], b = cov[1], d = cov[3];
    const tr = a + d, det = a * d - b * b, disc = Math.sqrt(Math.max(0, tr * tr / 4 - det));
    const l1 = tr / 2 + disc, l2 = Math.max(1e-9, tr / 2 - disc);
    const ang = Math.abs(b) < 1e-12 ? (a >= d ? 0 : Math.PI / 2) : Math.atan2(l1 - a, b);
    ctx.beginPath();
    for (let i = 0; i <= 64; i++) {
      const th = (2 * Math.PI * i) / 64, u = k * Math.sqrt(l1) * Math.cos(th), v = k * Math.sqrt(l2) * Math.sin(th);
      const x = mx + u * Math.cos(ang) - v * Math.sin(ang), y = my + u * Math.sin(ang) + v * Math.cos(ang);
      i ? ctx.lineTo(ax.sx(x), ax.sy(y)) : ctx.moveTo(ax.sx(x), ax.sy(y));
    }
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
  }
  const normPdf = (x, m, v) => Math.exp(-0.5 * (x - m) ** 2 / v) / Math.sqrt(2 * Math.PI * v);
  const logsumexp = (arr) => { const m = Math.max(...arr); return m + Math.log(arr.reduce((s, v) => s + Math.exp(v - m), 0)); };
  const linspace = (a, b, n) => Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

  // 8 Gaussians on a circle, shared by the diffusion demos.
  function ringGMM(radius = 2, std = 0.15, k = 8) {
    const means = Array.from({ length: k }, (_, i) => [radius * Math.cos((2 * Math.PI * i) / k), radius * Math.sin((2 * Math.PI * i) / k)]);
    return { means, weights: means.map(() => 1 / k), v: std * std };
  }
  /** Posterior responsibilities and E[x0 | x_t] for x_t = a x0 + s eps, x0 ~ GMM (isotropic components). */
  function gmmPosterior(x, y, a, s2, g) {
    const vk = a * a * g.v + s2;
    const logits = g.means.map((m, k) => Math.log(g.weights[k]) - 0.5 * ((x - a * m[0]) ** 2 + (y - a * m[1]) ** 2) / vk);
    const lse = logsumexp(logits);
    let ex = 0, ey = 0;
    g.means.forEach((m, k) => {
      const r = Math.exp(logits[k] - lse), gain = (a * g.v) / vk;
      ex += r * (m[0] + gain * (x - a * m[0])); ey += r * (m[1] + gain * (y - a * m[1]));
    });
    return [ex, ey];
  }
  /** Exact score of the noised GMM marginal: grad log q(x_t) = (a E[x0|x_t] - x_t) / s2. */
  function gmmScore(x, y, a, s2, g) { const [ex, ey] = gmmPosterior(x, y, a, s2, g); return [(a * ex - x) / s2, (a * ey - y) / s2]; }

  // =====================================================================
  register("kl-modes", (stage) => {
    const t0 = theme(); void t0;
    const { ctx, w, h } = canvas(stage, 760, 300);
    const ctrl = controls(stage);
    const xs = linspace(-8, 8, 400), dx = xs[1] - xs[0];
    const S2 = 0.5;
    let sep = 3.5, p = [], logp = [];
    const st = { rev: [1.5, 0], fwd: [1.5, 0] }; // [m, log sigma]
    function setTarget() {
      p = xs.map((x) => 0.5 * normPdf(x, -sep, S2) + 0.5 * normPdf(x, sep, S2));
      logp = p.map((v) => Math.log(Math.max(v, 1e-300)));
    }
    function obj(kind, [m, ls]) {
      const v = Math.exp(2 * ls); let s = 0;
      for (let i = 0; i < xs.length; i++) {
        const lq = -0.5 * Math.log(2 * Math.PI * v) - 0.5 * (xs[i] - m) ** 2 / v;
        s += kind === "rev" ? Math.exp(lq) * (lq - logp[i]) : p[i] * (logp[i] - lq);
      }
      return s * dx;
    }
    function step(kind) {
      const th = st[kind], e = 1e-4, lr = kind === "rev" ? 0.15 : 0.05;
      for (let j = 0; j < 2; j++) {
        const a = th.slice(), b = th.slice(); a[j] += e; b[j] -= e;
        const g = (obj(kind, a) - obj(kind, b)) / (2 * e);
        th[j] -= lr * Math.max(-5, Math.min(5, g));
      }
    }
    function restart() { st.rev = [1.5, 0]; st.fwd = [1.5, 0]; }
    slider(ctrl, "separation ", 0.3, 4, 0.05, sep, (v) => { sep = v; setTarget(); restart(); });
    button(ctrl, "restart", restart);
    const out = readout(ctrl);
    setTarget();
    loop(stage, () => {
      for (let k = 0; k < 4; k++) { step("rev"); step("fwd"); }
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const qpk = Math.max(...[st.rev, st.fwd].map((th) => 1 / Math.sqrt(2 * Math.PI * Math.exp(2 * th[1]))));
      const ax = axes(-8, 8, 0, Math.max(Math.max(...p) * 1.6, qpk * 1.15), { x: 30, y: 20, w: w - 60, h: h - 60 });
      frame(ctx, ax, t);
      curve(ctx, xs, p, ax, null, 0, withAlpha(t.muted, 0.25));
      curve(ctx, xs, p, ax, t.muted, 1.5);
      const qr = xs.map((x) => normPdf(x, st.rev[0], Math.exp(2 * st.rev[1])));
      const qf = xs.map((x) => normPdf(x, st.fwd[0], Math.exp(2 * st.fwd[1])));
      curve(ctx, xs, qr, ax, PALETTE[0], 2.5);
      curve(ctx, xs, qf, ax, PALETTE[1], 2.5);
      text(ctx, "target p", 40, 40, t.muted);
      text(ctx, "reverse KL(q‖p): mode seeking", 40, 58, PALETTE[0]);
      text(ctx, "forward KL(p‖q): mass covering", 40, 76, PALETTE[1]);
      out.textContent = `reverse: μ=${st.rev[0].toFixed(2)}, σ=${Math.exp(st.rev[1]).toFixed(2)} · forward: μ=${st.fwd[0].toFixed(2)}, σ=${Math.exp(st.fwd[1]).toFixed(2)} (moment match σ=${Math.sqrt(S2 + sep * sep).toFixed(2)})`;
    });
  });

  // =====================================================================
  register("elbo-gap", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 300);
    const ctrl = controls(stage);
    let x = 1.5, m = -1.0, s = 1.2;
    const draw = () => {
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const pm = x / 2, pv = 0.5, logpx = -0.5 * Math.log(2 * Math.PI * 2) - (x * x) / 4;
      const v = s * s, kl = 0.5 * (Math.log(pv / v) + (v + (m - pm) ** 2) / pv - 1), elbo = logpx - kl;
      const zs = linspace(-4, 4, 300);
      const ax = axes(-4, 4, 0, 1.0, { x: 30, y: 20, w: 470, h: h - 60 });
      frame(ctx, ax, t);
      const post = zs.map((z) => normPdf(z, pm, pv)), q = zs.map((z) => normPdf(z, m, v));
      curve(ctx, zs, post, ax, null, 0, withAlpha(t.muted, 0.25)); curve(ctx, zs, post, ax, t.muted, 1.5);
      curve(ctx, zs, q, ax, PALETTE[0], 2.5);
      text(ctx, "posterior p(z | x)", 40, 40, t.muted); text(ctx, "q(z) = N(m, s²)", 40, 58, PALETTE[0]);
      text(ctx, "z", 30 + 470 / 2, h - 18, t.muted, "center");
      // Number line on the right: log p(x) fixed, ELBO below it, gap = KL.
      const lo = logpx - 4, hi = logpx + 0.6;
      const yv = (val) => 20 + (h - 60) * (1 - (Math.max(lo, val) - lo) / (hi - lo));
      const bx = 580, bw = 70;
      ctx.fillStyle = withAlpha(PALETTE[0], 0.35); ctx.fillRect(bx, yv(elbo), bw, (h - 40) - yv(elbo));
      ctx.fillStyle = withAlpha(PALETTE[1], 0.45); ctx.fillRect(bx, yv(logpx), bw, yv(elbo) - yv(logpx));
      ctx.strokeStyle = t.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(bx - 10, yv(logpx)); ctx.lineTo(bx + bw + 10, yv(logpx)); ctx.stroke();
      text(ctx, `log p(x) = ${logpx.toFixed(3)}`, bx + bw + 14, yv(logpx) + 4, t.ink);
      text(ctx, `ELBO = ${elbo.toFixed(3)}`, bx + bw + 14, yv(elbo) + 4, PALETTE[0]);
      if (kl > 0.02) text(ctx, `KL = ${kl.toFixed(3)}`, bx + bw / 2, (yv(elbo) + yv(logpx)) / 2 + 4, t.ink, "center", 12, "600");
      if (elbo < lo) text(ctx, "(ELBO below axis)", bx + bw / 2, h - 26, t.muted, "center", 11);
    };
    slider(ctrl, "x ", -3, 3, 0.05, x, (v) => { x = v; draw(); });
    slider(ctrl, "m ", -3, 3, 0.02, m, (v) => { m = v; draw(); });
    slider(ctrl, "s ", 0.15, 2.5, 0.01, s, (v) => { s = v; draw(); });
    button(ctrl, "set q = posterior", () => { m = x / 2; s = Math.sqrt(0.5); ctrl.querySelectorAll("input")[1].value = m; ctrl.querySelectorAll("input")[2].value = s;
      ctrl.querySelectorAll("input").forEach((i) => i.dispatchEvent(new Event("input"))); });
    draw();
    window.addEventListener("resize", draw);
  });

  // =====================================================================
  register("em-gmm", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 400);
    const ctrl = controls(stage);
    const K = 3, N = 360;
    let X, params, lls, rng, playing = true, timer = 0, converged = false;
    const inv2 = (c) => { const det = c[0] * c[3] - c[1] * c[2]; return [c[3] / det, -c[1] / det, -c[2] / det, c[0] / det, det]; };
    function logN(x, y, mu, c) { const [a, b, , d, det] = inv2(c); const dx = x - mu[0], dy = y - mu[1];
      return -Math.log(2 * Math.PI) - 0.5 * Math.log(det) - 0.5 * (a * dx * dx + 2 * b * dx * dy + d * dy * dy); }
    function newData() {
      rng = newRng();
      const centers = Array.from({ length: K }, (_, k) => { const th = (2 * Math.PI * k) / K + rng.rand(); return [2.6 * Math.cos(th), 2.6 * Math.sin(th)]; });
      X = Array.from({ length: N }, () => {
        const k = Math.floor(rng.rand() * K), c = centers[k], r = 0.5 + 0.4 * rng.rand();
        const e1 = rng.randn(), e2 = rng.randn(), rho = k === 1 ? 0.7 : 0;
        return [c[0] + r * e1, c[1] + r * (rho * e1 + Math.sqrt(1 - rho * rho) * e2)];
      });
      params = { pi: [1 / 3, 1 / 3, 1 / 3], mu: Array.from({ length: K }, () => X[Math.floor(rng.rand() * N)].slice()), cov: Array.from({ length: K }, () => [2.5, 0, 0, 2.5]) };
      lls = []; converged = false; resp = null;
    }
    let resp = null;
    function emStep() {
      let ll = 0;
      resp = X.map(([x, y]) => {
        const l = params.mu.map((mu, k) => Math.log(params.pi[k]) + logN(x, y, mu, params.cov[k]));
        const lse = logsumexp(l); ll += lse; return l.map((v) => Math.exp(v - lse));
      });
      lls.push(ll);
      for (let k = 0; k < K; k++) {
        let nk = 1e-9, mx = 0, my = 0;
        X.forEach(([x, y], i) => { nk += resp[i][k]; mx += resp[i][k] * x; my += resp[i][k] * y; });
        mx /= nk; my /= nk;
        let a = 0, b = 0, d = 0;
        X.forEach(([x, y], i) => { const r = resp[i][k]; a += r * (x - mx) ** 2; b += r * (x - mx) * (y - my); d += r * (y - my) ** 2; });
        params.pi[k] = nk / N; params.mu[k] = [mx, my]; params.cov[k] = [a / nk + 1e-3, b / nk, b / nk, d / nk + 1e-3];
      }
      if (lls.length > 2 && lls[lls.length - 1] - lls[lls.length - 2] < 1e-4) converged = true;
    }
    const playBtn = button(ctrl, "pause", () => { playing = !playing; playBtn.textContent = playing ? "pause" : "play"; });
    button(ctrl, "step", () => { emStep(); });
    button(ctrl, "new data", () => { newData(); });
    const out = readout(ctrl);
    newData();
    loop(stage, (dt) => {
      timer += dt;
      if (playing && !converged && timer > 0.45) { timer = 0; emStep(); }
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-5.5, 5.5, -4.2, 4.2, { x: 20, y: 10, w: 440, h: h - 20 });
      frame(ctx, ax, t);
      const cols = PALETTE.slice(0, 3).map((c) => [parseInt(c.slice(1, 3), 16), parseInt(c.slice(3, 5), 16), parseInt(c.slice(5, 7), 16)]);
      X.forEach(([x, y], i) => {
        const r = resp ? resp[i] : [1 / 3, 1 / 3, 1 / 3];
        const rgb = [0, 1, 2].map((j) => Math.round(r[0] * cols[0][j] + r[1] * cols[1][j] + r[2] * cols[2][j]));
        dot(ctx, ax.sx(x), ax.sy(y), 2.6, `rgba(${rgb.join(",")},0.8)`);
      });
      params.mu.forEach((mu, k) => { ellipse(ctx, ax, mu[0], mu[1], params.cov[k], 2, PALETTE[k], 2.2); dot(ctx, ax.sx(mu[0]), ax.sy(mu[1]), 4, PALETTE[k]); });
      // log-likelihood trace
      const tr = { x: 490, y: 30, w: 250, h: h - 80 };
      ctx.strokeStyle = t.rule; ctx.strokeRect(tr.x, tr.y, tr.w, tr.h);
      text(ctx, "log-likelihood", tr.x, tr.y - 8, t.muted);
      if (lls.length > 1) {
        const lo = Math.min(...lls), hi = Math.max(...lls), n = Math.max(lls.length, 20);
        ctx.beginPath();
        lls.forEach((v, i) => { const px = tr.x + (i / (n - 1)) * tr.w, py = tr.y + tr.h - ((v - lo) / (hi - lo + 1e-9)) * tr.h; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
        ctx.strokeStyle = t.accent; ctx.lineWidth = 2; ctx.stroke();
      }
      text(ctx, "iteration →", tr.x + tr.w, tr.y + tr.h + 16, t.muted, "right");
      out.textContent = `iteration ${lls.length}${lls.length ? ` · log-lik ${lls[lls.length - 1].toFixed(1)}` : ""}${converged ? " · converged" : ""}`;
    });
  });

  // =====================================================================
  register("meanfield-gauss", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 360);
    const ctrl = controls(stage);
    const mu = [0.5, -0.3];
    let rho = 0.85, m, path, timer = 0, j = 0;
    const reset = () => { m = [-2.2, 2.0]; path = [m.slice()]; j = 0; };
    slider(ctrl, "correlation ρ ", 0, 0.98, 0.01, rho, (v) => { rho = v; reset(); });
    button(ctrl, "restart", reset);
    const out = readout(ctrl);
    reset();
    loop(stage, (dt) => {
      timer += dt;
      // Precision of [[1, rho],[rho, 1]]: (1/(1-rho^2)) [[1,-rho],[-rho,1]] -> update m_j = mu_j + rho (m_other - mu_other)
      if (timer > 0.5 && path.length < 60) {
        timer = 0; const o = 1 - j;
        m[j] = mu[j] + rho * (m[o] - mu[o]); path.push(m.slice()); j = o;
      }
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-3.2, 3.2, -3.2, 3.2, { x: (w - (h - 20)) / 2, y: 10, w: h - 20, h: h - 20 });
      frame(ctx, ax, t);
      [1, 2].forEach((k) => ellipse(ctx, ax, mu[0], mu[1], [1, rho, rho, 1], k, t.ink, 1.5));
      const vq = 1 - rho * rho;
      [1, 2].forEach((k) => ellipse(ctx, ax, m[0], m[1], [vq, 0, 0, vq], k, PALETTE[1], 2));
      ctx.beginPath(); path.forEach((p, i) => (i ? ctx.lineTo(ax.sx(p[0]), ax.sy(p[1])) : ctx.moveTo(ax.sx(p[0]), ax.sy(p[1]))));
      ctx.strokeStyle = PALETTE[3]; ctx.lineWidth = 2; ctx.stroke();
      path.forEach((p) => dot(ctx, ax.sx(p[0]), ax.sy(p[1]), 2.5, PALETTE[3]));
      text(ctx, "true posterior (black)", 16, 24, t.ink); text(ctx, "mean-field q (orange)", 16, 42, PALETTE[1]); text(ctx, "CAVI path of the mean", 16, 60, PALETTE[3]);
      out.textContent = `true marginal sd 1.00 · q sd ${Math.sqrt(vq).toFixed(2)} · distance to mean ${Math.hypot(m[0] - mu[0], m[1] - mu[1]).toFixed(3)}`;
    });
  });

  // =====================================================================
  register("grad-variance", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 320);
    const ctrl = controls(stage);
    let mu = 1.0, sigma = 1.0, rng = newRng(), S = [], R = [];
    const reset = () => { S = []; R = []; };
    slider(ctrl, "μ ", -2, 2, 0.05, mu, (v) => { mu = v; reset(); });
    slider(ctrl, "σ ", 0.1, 2.5, 0.05, sigma, (v) => { sigma = v; reset(); });
    button(ctrl, "reset", reset);
    const out = readout(ctrl);
    const stats = (a) => { const n = a.length; if (!n) return [0, 0]; const m = a.reduce((s, v) => s + v, 0) / n; return [m, Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(1, n - 1))]; };
    loop(stage, () => {
      for (let k = 0; k < 6 && S.length < 4000; k++) {
        const e = rng.randn(), z = mu + sigma * e;
        S.push((z * z * e) / sigma); R.push(2 * z);
      }
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const vs = mu ** 4 / sigma ** 2 + 14 * mu * mu + 15 * sigma * sigma;
      const half = 3.2 * Math.sqrt(vs), lo = 2 * mu - half, hi = 2 * mu + half;
      const rows = [["score function (REINFORCE)", S, PALETTE[1]], ["pathwise (reparameterisation)", R, PALETTE[0]]];
      rows.forEach(([name, arr, col], r) => {
        const y0 = 20 + r * 145, ax = axes(lo, hi, 0, 1, { x: 20, y: y0, w: w - 40, h: 120 });
        frame(ctx, ax, t);
        const bins = 60, counts = new Array(bins).fill(0);
        arr.forEach((v) => { const b = Math.floor(((v - lo) / (hi - lo)) * bins); if (b >= 0 && b < bins) counts[b]++; });
        const cmax = Math.max(1, ...counts);
        counts.forEach((c, b) => { ctx.fillStyle = withAlpha(col, 0.35); const bw = ax.rect.w / bins; ctx.fillRect(ax.rect.x + b * bw, ax.rect.y + ax.rect.h - (c / cmax) * (ax.rect.h - 20), bw - 1, (c / cmax) * (ax.rect.h - 20)); });
        arr.slice(-30).forEach((v) => dot(ctx, ax.sx(Math.max(lo, Math.min(hi, v))), y0 + 10, 2.5, col));
        ctx.setLineDash([5, 4]); ctx.strokeStyle = t.ink; ctx.beginPath(); ctx.moveTo(ax.sx(2 * mu), y0); ctx.lineTo(ax.sx(2 * mu), y0 + 120); ctx.stroke(); ctx.setLineDash([]);
        const [m, sd] = stats(arr);
        text(ctx, `${name}: mean ${m.toFixed(2)}, sd ${sd.toFixed(2)}`, 28, y0 + 34, col, "left", 12, "600");
      });
      out.textContent = `true gradient 2μ = ${(2 * mu).toFixed(2)} · exact sd: score ${Math.sqrt(vs).toFixed(2)}, pathwise ${(2 * sigma).toFixed(2)} · ${S.length} samples`;
    });
  });

  // =====================================================================
  register("reparam", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 360);
    const ctrl = controls(stage);
    let mu = [0.8, 0.4], sg = [0.9, 0.4], eps = [], rng = newRng(), wiggle = false, phase = 0;
    const resample = () => { eps = Array.from({ length: 80 }, () => [rng.randn(), rng.randn()]); };
    slider(ctrl, "μ₁ ", -2, 2, 0.05, mu[0], (v) => (mu[0] = v));
    slider(ctrl, "μ₂ ", -2, 2, 0.05, mu[1], (v) => (mu[1] = v));
    slider(ctrl, "σ₁ ", 0.05, 1.5, 0.01, sg[0], (v) => (sg[0] = v));
    slider(ctrl, "σ₂ ", 0.05, 1.5, 0.01, sg[1], (v) => (sg[1] = v));
    button(ctrl, "resample ε", resample);
    const wb = button(ctrl, "animate μ", () => { wiggle = !wiggle; wb.textContent = wiggle ? "stop" : "animate μ"; });
    resample();
    loop(stage, (dt) => {
      const t = theme();
      let m = mu.slice();
      if (wiggle) { phase += dt; m = [mu[0] + 0.8 * Math.cos(phase), mu[1] + 0.8 * Math.sin(phase)]; }
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-4.5, 4.5, -3.2, 3.2, { x: 20, y: 10, w: w - 40, h: h - 20 });
      frame(ctx, ax, t);
      eps.forEach(([a, b]) => {
        const zx = m[0] + sg[0] * a, zy = m[1] + sg[1] * b;
        ctx.strokeStyle = withAlpha(t.muted, 0.25); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(ax.sx(a), ax.sy(b)); ctx.lineTo(ax.sx(zx), ax.sy(zy)); ctx.stroke();
        dot(ctx, ax.sx(a), ax.sy(b), 2.2, withAlpha(t.muted, 0.6));
        dot(ctx, ax.sx(zx), ax.sy(zy), 3, PALETTE[0]);
      });
      ellipse(ctx, ax, m[0], m[1], [sg[0] ** 2, 0, 0, sg[1] ** 2], 1, PALETTE[0], 1.5);
      dot(ctx, ax.sx(m[0]), ax.sy(m[1]), 5, PALETTE[1]);
      text(ctx, "ε ~ N(0, I)  (grey, fixed)", 30, 30, t.muted); text(ctx, "z = μ + σ ⊙ ε  (blue)", 30, 48, PALETTE[0]); text(ctx, "μ", ax.sx(m[0]) + 8, ax.sy(m[1]) - 6, PALETTE[1], "left", 13, "600");
    });
  });

  // =====================================================================
  register("iwae-bound", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 320);
    const ctrl = controls(stage);
    let a = 0.15, s2 = 1.6, x = 1.5, bounds = [], pending = null;
    const Ks = [1, 2, 5, 10, 50, 200, 1000];
    const compute = () => {
      const rng = newRng(), reps = 400;
      bounds = Ks.map((K) => {
        let tot = 0;
        for (let r = 0; r < reps; r++) {
          const lw = new Array(K);
          for (let k = 0; k < K; k++) {
            const z = a * x + Math.sqrt(s2) * rng.randn();
            lw[k] = -0.5 * Math.log(2 * Math.PI) - 0.5 * z * z - 0.5 * Math.log(2 * Math.PI) - 0.5 * (x - z) ** 2 + 0.5 * Math.log(2 * Math.PI * s2) + 0.5 * (z - a * x) ** 2 / s2;
          }
          tot += logsumexp(lw) - Math.log(K);
        }
        return tot / reps;
      });
      draw();
    };
    const schedule = () => { clearTimeout(pending); pending = setTimeout(compute, 60); };
    const draw = () => {
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const logpx = -0.5 * Math.log(4 * Math.PI) - (x * x) / 4;
      const lo = Math.min(logpx - 0.3, ...bounds) - 0.15, hi = logpx + 0.25;
      const rect = { x: 60, y: 20, w: w - 90, h: h - 60 };
      const yv = (v) => rect.y + rect.h * (1 - (v - lo) / (hi - lo));
      ctx.strokeStyle = t.rule; ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      const bw = rect.w / Ks.length;
      bounds.forEach((b, i) => {
        ctx.fillStyle = withAlpha(PALETTE[0], 0.55); ctx.fillRect(rect.x + i * bw + 12, yv(b), bw - 24, rect.y + rect.h - yv(b));
        text(ctx, `K=${Ks[i]}`, rect.x + i * bw + bw / 2, rect.y + rect.h + 16, t.muted, "center");
        text(ctx, b.toFixed(3), rect.x + i * bw + bw / 2, yv(b) - 5, t.ink, "center", 11);
      });
      ctx.setLineDash([6, 4]); ctx.strokeStyle = t.bad; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(rect.x, yv(logpx)); ctx.lineTo(rect.x + rect.w, yv(logpx)); ctx.stroke(); ctx.setLineDash([]);
      text(ctx, `dashed: log p(x) = ${logpx.toFixed(3)}`, rect.x + 4, rect.y - 6, t.bad, "left", 12, "600");
      text(ctx, "L_K", 20, rect.y + 24, t.muted);
    };
    slider(ctrl, "a ", -0.5, 1.5, 0.05, a, (v) => { a = v; schedule(); });
    slider(ctrl, "s² ", 0.1, 3, 0.05, s2, (v) => { s2 = v; schedule(); });
    slider(ctrl, "x ", -3, 3, 0.1, x, (v) => { x = v; schedule(); });
    button(ctrl, "use true posterior", () => { const ins = ctrl.querySelectorAll("input"); ins[0].value = 0.5; ins[1].value = 0.5; a = 0.5; s2 = 0.5;
      ins.forEach((i) => i.dispatchEvent(new Event("input"))); });
    compute();
  });

  // =====================================================================
  register("planar-flow", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 380);
    const ctrl = controls(stage);
    const L = 8, N = 1500;
    let layers, Z, LD, k, frac, rng = newRng(), playing = true;
    function randomFlow() {
      layers = Array.from({ length: L }, () => {
        const th = rng.rand() * 2 * Math.PI, wv = [2.2 * Math.cos(th), 2.2 * Math.sin(th)];
        let u = [2 * rng.randn(), 2 * rng.randn()];
        const wu = wv[0] * u[0] + wv[1] * u[1], mm = -1 + Math.log(1 + Math.exp(wu)), ww = wv[0] ** 2 + wv[1] ** 2;
        u = [u[0] + ((mm - wu) * wv[0]) / ww, u[1] + ((mm - wu) * wv[1]) / ww];
        return { w: wv, u, b: rng.randn() * 0.8 };
      });
      const base = Array.from({ length: N }, () => [rng.randn(), rng.randn()]);
      Z = [base]; LD = [base.map(() => 0)];
      layers.forEach((ly) => {
        const prev = Z[Z.length - 1], pld = LD[LD.length - 1];
        Z.push(prev.map(([x, y]) => { const a = Math.tanh(ly.w[0] * x + ly.w[1] * y + ly.b); return [x + ly.u[0] * a, y + ly.u[1] * a]; }));
        LD.push(prev.map(([x, y], i) => { const a = Math.tanh(ly.w[0] * x + ly.w[1] * y + ly.b); const psiu = (1 - a * a) * (ly.w[0] * ly.u[0] + ly.w[1] * ly.u[1]); return pld[i] + Math.log(Math.abs(1 + psiu)); }));
      });
      k = 0; frac = 0;
    }
    const pb = button(ctrl, "pause", () => { playing = !playing; pb.textContent = playing ? "pause" : "play"; });
    button(ctrl, "random flow", randomFlow);
    button(ctrl, "replay", () => { k = 0; frac = 0; });
    const out = readout(ctrl);
    randomFlow();
    const color = (ld) => { const s = Math.max(-1, Math.min(1, ld / 2)); return s > 0 ? `rgba(230,73,128,${0.25 + 0.6 * s})` : `rgba(76,110,245,${0.25 - 0.6 * s})`; };
    loop(stage, (dt) => {
      if (playing) { frac += dt / 0.9; if (frac >= 1) { frac = 0; k = k < L ? k + 1 : 0; } }
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-5.5, 5.5, -3.6, 3.6, { x: 20, y: 10, w: w - 40, h: h - 20 });
      frame(ctx, ax, t);
      const A0 = Z[k], A1 = Z[Math.min(L, k + 1)], s = k < L ? frac * frac * (3 - 2 * frac) : 0;
      const ld0 = LD[k], ld1 = LD[Math.min(L, k + 1)];
      for (let i = 0; i < N; i++) {
        const x = A0[i][0] + s * (A1[i][0] - A0[i][0]), y = A0[i][1] + s * (A1[i][1] - A0[i][1]);
        dot(ctx, ax.sx(x), ax.sy(y), 1.8, color(ld0[i] + s * (ld1[i] - ld0[i])));
      }
      if (k < L) {
        const ly = layers[k], nrm = Math.hypot(ly.w[0], ly.w[1]);
        ctx.strokeStyle = withAlpha(t.ink, 0.4); ctx.setLineDash([4, 4]); ctx.beginPath();
        const px = -ly.b * ly.w[0] / (nrm * nrm), py = -ly.b * ly.w[1] / (nrm * nrm), dx = -ly.w[1] / nrm, dy = ly.w[0] / nrm;
        ctx.moveTo(ax.sx(px - 8 * dx), ax.sy(py - 8 * dy)); ctx.lineTo(ax.sx(px + 8 * dx), ax.sy(py + 8 * dy)); ctx.stroke(); ctx.setLineDash([]);
      }
      text(ctx, "blue: compressed (density up) · pink: expanded (density down) · dashed: hyperplane wᵀz + b = 0", 30, 28, t.muted);
      out.textContent = k < L ? `applying layer ${k + 1} of ${L}` : `after ${L} layers`;
    });
  });

  // =====================================================================
  register("ddpm-2d", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 400);
    const ctrl = controls(stage);
    const T = 100, N = 900, g = ringGMM(2, 0.15);
    const betas = linspace(1e-4 * 10, 0.02 * 10, T), alphas = betas.map((b) => 1 - b), abar = [];
    alphas.reduce((p, a, i) => (abar[i] = p * a), 1);
    const rng = newRng();
    // Forward trajectories: x_0 from data, then noising.
    const fwd = [Array.from({ length: N }, () => { const m = g.means[Math.floor(rng.rand() * 8)]; return [m[0] + 0.15 * rng.randn(), m[1] + 0.15 * rng.randn()]; })];
    for (let t = 1; t <= T; t++) fwd.push(fwd[t - 1].map(([x, y]) => [Math.sqrt(alphas[t - 1]) * x + Math.sqrt(betas[t - 1]) * rng.randn(), Math.sqrt(alphas[t - 1]) * y + Math.sqrt(betas[t - 1]) * rng.randn()]));
    // Reverse: ancestral sampling with the exact eps = -sqrt(1-abar) * score.
    const rev = new Array(T + 1);
    rev[T] = Array.from({ length: N }, () => [rng.randn(), rng.randn()]);
    for (let t = T; t >= 1; t--) {
      const ab = abar[t - 1], abPrev = t > 1 ? abar[t - 2] : 1, a = alphas[t - 1], b = betas[t - 1];
      const sig = Math.sqrt((b * (1 - abPrev)) / (1 - ab));
      rev[t - 1] = rev[t].map(([x, y]) => {
        const [sx, sy] = gmmScore(x, y, Math.sqrt(ab), 1 - ab, g);
        const ex = -Math.sqrt(1 - ab) * sx, ey = -Math.sqrt(1 - ab) * sy;
        let mx = (x - (b / Math.sqrt(1 - ab)) * ex) / Math.sqrt(a), my = (y - (b / Math.sqrt(1 - ab)) * ey) / Math.sqrt(a);
        if (t > 1) { mx += sig * rng.randn(); my += sig * rng.randn(); }
        return [mx, my];
      });
    }
    let mode = "reverse", tt = T, playing = true, hold = 0;
    const sl = slider(ctrl, "t ", 0, T, 1, T, (v) => { tt = v; playing = false; pb.textContent = "play"; }, (v) => v.toFixed(0));
    const pb = button(ctrl, "pause", () => { playing = !playing; pb.textContent = playing ? "pause" : "play"; });
    const fb = button(ctrl, "forward (noising)", () => { mode = "forward"; tt = 0; playing = true; pb.textContent = "pause"; });
    const rb = button(ctrl, "reverse (sampling)", () => { mode = "reverse"; tt = T; playing = true; pb.textContent = "pause"; });
    void fb; void rb;
    const out = readout(ctrl);
    loop(stage, (dt) => {
      if (playing) {
        if (hold > 0) hold -= dt;
        else if (mode === "reverse") { tt = Math.max(0, tt - dt * 30); if (tt === 0) { hold = 1.5; mode = "reverse-done"; } }
        else if (mode === "forward") { tt = Math.min(T, tt + dt * 30); if (tt === T) hold = 1.5; }
        else if (mode === "reverse-done" && hold <= 0) { mode = "reverse"; tt = T; }
        sl.value = Math.round(tt);
      }
      tt = Math.max(0, Math.min(T, tt));
      const ti = Math.round(tt), pts = mode === "forward" ? fwd[ti] : rev[ti];
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-4, 4, -3.2, 3.2, { x: (w - (h - 20) * 1.25) / 2, y: 10, w: (h - 20) * 1.25, h: h - 20 });
      frame(ctx, ax, t);
      g.means.forEach((m) => { ctx.strokeStyle = withAlpha(t.muted, 0.5); ctx.beginPath(); ctx.arc(ax.sx(m[0]), ax.sy(m[1]), 8, 0, 2 * Math.PI); ctx.stroke(); });
      pts.forEach(([x, y]) => dot(ctx, ax.sx(x), ax.sy(y), 1.8, withAlpha(mode === "forward" ? PALETTE[1] : PALETTE[0], 0.7)));
      const ab = ti > 0 ? abar[ti - 1] : 1;
      text(ctx, `${mode === "forward" ? "forward: q(x_t | x_0)" : "reverse: ancestral sampling, exact ε-predictor"}`, 30, 28, t.ink, "left", 13, "600");
      text(ctx, `t = ${ti}   ᾱ_t = ${ab.toFixed(4)}   signal √ᾱ = ${Math.sqrt(ab).toFixed(3)}`, 30, 48, t.muted);
      out.textContent = "circles mark the 8 data modes";
    });
  });

  // ---------- VP SDE helpers (beta_min = 0.1, beta_max = 20) ----------
  const BMIN = 0.1, BMAX = 20;
  const vpBeta = (t) => BMIN + t * (BMAX - BMIN);
  const vpMean = (t) => Math.exp(-0.5 * (BMIN * t + 0.5 * (BMAX - BMIN) * t * t));

  // =====================================================================
  register("sde-vs-ode", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 420);
    const ctrl = controls(stage);
    const g = ringGMM(2, 0.15), N = 220, STEPS = 200, tEps = 1e-3;
    let sde, ode, prog = 0, playing = true;
    function simulate() {
      const rng = newRng();
      const x0 = Array.from({ length: N }, () => [rng.randn(), rng.randn()]);
      sde = [x0.map((p) => p.slice())]; ode = [x0.map((p) => p.slice())];
      const ts = linspace(1, tEps, STEPS + 1);
      for (let i = 0; i < STEPS; i++) {
        const t = ts[i], dtt = ts[i + 1] - ts[i], m = vpMean(t), s2 = 1 - m * m, b = vpBeta(t);
        sde.push(sde[i].map(([x, y]) => { const [sx, sy] = gmmScore(x, y, m, s2, g);
          return [x + (-0.5 * b * x - b * sx) * dtt + Math.sqrt(b * -dtt) * rng.randn(), y + (-0.5 * b * y - b * sy) * dtt + Math.sqrt(b * -dtt) * rng.randn()]; }));
        ode.push(ode[i].map(([x, y]) => {
          const f = (px, py, tq) => { const mq = vpMean(tq), bq = vpBeta(tq), [sx, sy] = gmmScore(px, py, mq, 1 - mq * mq, g); return [-0.5 * bq * px - 0.5 * bq * sx, -0.5 * bq * py - 0.5 * bq * sy]; };
          const d0 = f(x, y, t), xp = x + dtt * d0[0], yp = y + dtt * d0[1], d1 = f(xp, yp, ts[i + 1]);
          return [x + 0.5 * dtt * (d0[0] + d1[0]), y + 0.5 * dtt * (d0[1] + d1[1])];
        }));
      }
      prog = 0;
    }
    const pb = button(ctrl, "pause", () => { playing = !playing; pb.textContent = playing ? "pause" : "play"; });
    button(ctrl, "new noise", simulate);
    const out = readout(ctrl);
    simulate();
    loop(stage, (dt) => {
      if (playing) prog = Math.min(STEPS, prog + dt * 70);
      const t = theme(), step = Math.floor(prog);
      ctx.clearRect(0, 0, w, h);
      const panels = [["reverse SDE", sde, PALETTE[1]], ["probability-flow ODE", ode, PALETTE[0]]];
      const hist = [];
      panels.forEach(([name, tr, col], p) => {
        const ax = axes(-3.3, 3.3, -3.3, 3.3, { x: 20 + p * 380, y: 24, w: 340, h: 300 });
        frame(ctx, ax, t);
        text(ctx, name, ax.rect.x + 6, ax.rect.y - 8, col, "left", 13, "600");
        for (let i = 0; i < N; i += p ? 2 : 4) {
          ctx.beginPath();
          for (let s = 0; s <= step; s += 2) { const [x, y] = tr[s][i]; s ? ctx.lineTo(ax.sx(x), ax.sy(y)) : ctx.moveTo(ax.sx(x), ax.sy(y)); }
          ctx.strokeStyle = withAlpha(col, p ? 0.18 : 0.07); ctx.lineWidth = 1; ctx.stroke();
        }
        tr[step].forEach(([x, y]) => dot(ctx, ax.sx(x), ax.sy(y), 2, col));
        const bins = new Array(48).fill(0);
        tr[step].forEach(([x, y]) => { bins[Math.floor(((Math.atan2(y, x) + Math.PI) / (2 * Math.PI)) * 48) % 48]++; });
        hist.push([bins, col]);
      });
      const strip = { x: 20, y: 344, w: 720, h: 50 };
      ctx.strokeStyle = t.rule; ctx.strokeRect(strip.x, strip.y, strip.w, strip.h);
      const cmax = Math.max(1, ...hist.flatMap(([b]) => b));
      hist.forEach(([bins, col]) => { ctx.beginPath(); bins.forEach((c, i) => { const px = strip.x + ((i + 0.5) / 48) * strip.w, py = strip.y + strip.h - (c / cmax) * strip.h; i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }); ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.stroke(); });
      text(ctx, "histogram of endpoint angle (both should show 8 equal peaks)", strip.x + 4, strip.y + strip.h + 14, t.muted, "left", 11);
      out.textContent = `t = ${(1 - (step / STEPS) * (1 - tEps)).toFixed(3)}`;
    });
  });

  // =====================================================================
  register("flow-vs-diffusion", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 380);
    const ctrl = controls(stage);
    const g = ringGMM(2, 0.15), N = 160;
    let steps = 4, start;
    const rng = newRng();
    start = Array.from({ length: N }, () => [rng.randn(), rng.randn()]);
    // Flow matching, x_t = (1-t) x0 + t eps: u_t(x) = E[eps - x0 | x_t] with x0 ~ GMM.
    function fmVel(x, y, t) {
      const a = 1 - t, s2 = t * t, [ex0, ey0] = gmmPosterior(x, y, a, s2, g);
      const eex = (x - a * ex0) / Math.max(t, 1e-6), eey = (y - a * ey0) / Math.max(t, 1e-6);
      return [eex - ex0, eey - ey0];
    }
    // Diffusion: cosine VP schedule abar(t) = cos^2(pi t / 2), DDIM steps with the exact predictors.
    const TMAX = 0.995, abarOf = (t) => Math.cos((Math.PI * t) / 2) ** 2;
    function runFM(n) {
      return start.map(([x, y]) => { const tr = [[x, y]]; const ts = linspace(1, 0, n + 1);
        for (let i = 0; i < n; i++) { const [vx, vy] = fmVel(x, y, ts[i]); x += (ts[i + 1] - ts[i]) * vx; y += (ts[i + 1] - ts[i]) * vy; tr.push([x, y]); }
        return tr; });
    }
    function runDDIM(n) {
      return start.map(([x, y]) => {
        // start from the same noise, scaled to the diffusion prior at TMAX (variance ~ 1)
        const tr = [[x, y]]; const ts = linspace(TMAX, 0, n + 1);
        for (let i = 0; i < n; i++) {
          const ab = abarOf(ts[i]), abn = abarOf(ts[i + 1]), a = Math.sqrt(ab), s = Math.sqrt(1 - ab);
          const [ex0, ey0] = gmmPosterior(x, y, a, s * s, g), epx = (x - a * ex0) / s, epy = (y - a * ey0) / s;
          x = Math.sqrt(abn) * ex0 + Math.sqrt(1 - abn) * epx; y = Math.sqrt(abn) * ey0 + Math.sqrt(1 - abn) * epy; tr.push([x, y]);
        }
        return tr;
      });
    }
    const near = (trs) => trs.filter((tr) => { const [x, y] = tr[tr.length - 1]; return g.means.some((m) => Math.hypot(x - m[0], y - m[1]) < 0.45); }).length / trs.length;
    const draw = () => {
      const t = theme(), fm = runFM(steps), dd = runDDIM(steps);
      ctx.clearRect(0, 0, w, h);
      [["flow matching (Euler)", fm, PALETTE[0]], ["diffusion ODE (DDIM)", dd, PALETTE[1]]].forEach(([name, trs, col], p) => {
        const ax = axes(-3.2, 3.2, -3.2, 3.2, { x: 20 + p * 380, y: 28, w: 340, h: 330 });
        frame(ctx, ax, t);
        g.means.forEach((m) => { ctx.strokeStyle = withAlpha(t.muted, 0.6); ctx.beginPath(); ctx.arc(ax.sx(m[0]), ax.sy(m[1]), 9, 0, 2 * Math.PI); ctx.stroke(); });
        trs.forEach((tr) => { ctx.beginPath(); tr.forEach(([x, y], i) => (i ? ctx.lineTo(ax.sx(x), ax.sy(y)) : ctx.moveTo(ax.sx(x), ax.sy(y)))); ctx.strokeStyle = withAlpha(col, 0.35); ctx.lineWidth = 1; ctx.stroke();
          const [x, y] = tr[tr.length - 1]; dot(ctx, ax.sx(x), ax.sy(y), 2.4, col); });
        text(ctx, `${name}: ${(100 * near(trs)).toFixed(0)}% land on a mode`, ax.rect.x + 4, ax.rect.y - 10, col, "left", 13, "600");
      });
    };
    slider(ctrl, "steps ", 1, 64, 1, steps, (v) => { steps = v; draw(); }, (v) => v.toFixed(0));
    button(ctrl, "new noise", () => { start = Array.from({ length: N }, () => [rng.randn(), rng.randn()]); draw(); });
    draw();
  });

  // =====================================================================
  register("cfg-guidance", (stage) => {
    const { ctx, w, h } = canvas(stage, 760, 360);
    const ctrl = controls(stage);
    const gA = { means: [[-0.9, 0]], weights: [1], v: 0.36 }, gB = { means: [[0.9, 0]], weights: [1], v: 0.36 };
    const gU = { means: [[-0.9, 0], [0.9, 0]], weights: [0.5, 0.5], v: 0.36 };
    let wgt = 1, pts = [], pending = null;
    const sample = () => {
      const rng = newRng(), N = 700, STEPS = 150, ts = linspace(1, 1e-3, STEPS + 1);
      pts = Array.from({ length: N }, () => [rng.randn(), rng.randn()]);
      for (let i = 0; i < STEPS; i++) {
        const t = ts[i], dtt = ts[i + 1] - t, m = vpMean(t), s2 = 1 - m * m, b = vpBeta(t);
        pts = pts.map(([x, y]) => {
          const [ux, uy] = gmmScore(x, y, m, s2, gU), [cx, cy] = gmmScore(x, y, m, s2, gA);
          const sx = ux + wgt * (cx - ux), sy = uy + wgt * (cy - uy);
          return [x + (-0.5 * b * x - b * sx) * dtt + Math.sqrt(b * -dtt) * rng.randn(), y + (-0.5 * b * y - b * sy) * dtt + Math.sqrt(b * -dtt) * rng.randn()];
        });
      }
      draw();
    };
    const draw = () => {
      const t = theme();
      ctx.clearRect(0, 0, w, h);
      const ax = axes(-3.5, 3.5, -2, 2, { x: 20, y: 10, w: w - 40, h: h - 20 });
      frame(ctx, ax, t);
      [gA, gB].forEach((gg, k) => [1, 2].forEach((s) => ellipse(ctx, ax, gg.means[0][0], gg.means[0][1], [gg.v, 0, 0, gg.v], s, withAlpha(k ? PALETTE[1] : PALETTE[0], 0.6), 1.2)));
      pts.forEach(([x, y]) => dot(ctx, ax.sx(x), ax.sy(y), 2, withAlpha(PALETTE[0], 0.6)));
      const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length;
      const fracB = pts.filter((p) => p[0] > 0).length / pts.length;
      text(ctx, "class A (blue contours) is the condition; class B (orange) is the other class", 30, 28, t.muted);
      text(ctx, `w = ${wgt.toFixed(1)} · mean x = ${mx.toFixed(2)} · fraction on B's side = ${(100 * fracB).toFixed(0)}%`, 30, 46, t.ink, "left", 13, "600");
    };
    slider(ctrl, "guidance w ", 0, 8, 0.1, wgt, (v) => { wgt = v; clearTimeout(pending); pending = setTimeout(sample, 80); }, (v) => v.toFixed(1));
    sample();
  });
})();
