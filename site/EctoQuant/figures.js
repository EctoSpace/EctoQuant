// Figures for the overview page. Reads the same window.EQ as page.js.
// Loaded before page.js, so the .reveal figures here are picked up by its scroll reveal.
(function () {
  "use strict";
  var EQ = window.EQ || {};
  var NS = "http://www.w3.org/2000/svg";
  // Same entity colours as page.js: EctoQuant cyan, community / MLX purple, plain or reference gray.
  var C = { eq: "#5FD8FF", other: "#A99BFF", plain: "#8FA8BA", warm: "#FFB86B", good: "#6BF2B2", bad: "#FF7A7A" };
  var GIB_PER_GB = 1e9 / 1073741824;

  function $(id) { return document.getElementById(id); }
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function txt(parent, x, y, s, cls, anchor) {
    var t = el("text", { x: x, y: y, "class": cls || "chart-label", "text-anchor": anchor || "start" }, parent);
    t.textContent = s;
    return t;
  }
  function f(v, n) { return v === null || v === undefined || isNaN(v) ? "pending" : Number(v).toFixed(n === undefined ? 2 : n); }
  function safe(name, fn) { try { fn(); } catch (e) { if (window.console) console.error("EctoQuant figure failed: " + name, e); } }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;"); }

  // ---------------------------------------------------------------- one shared hover tooltip
  var tipBox = document.createElement("div");
  tipBox.className = "alt-tip";
  tipBox.setAttribute("role", "tooltip");
  tipBox.hidden = true;
  document.body.appendChild(tipBox);
  function tip(node, text) {
    node.addEventListener("mouseenter", function () { tipBox.textContent = text; tipBox.hidden = false; });
    node.addEventListener("mousemove", function (e) {
      var x = e.clientX + 14, y = e.clientY + 14, w = tipBox.offsetWidth, h = tipBox.offsetHeight;
      if (x + w > window.innerWidth - 8) x = e.clientX - w - 14;
      if (y + h > window.innerHeight - 8) y = e.clientY - h - 14;
      tipBox.style.left = x + "px"; tipBox.style.top = y + "px";
    });
    node.addEventListener("mouseleave", function () { tipBox.hidden = true; });
  }
  function legend(id, items) {
    var n = $(id);
    if (n) n.innerHTML = items.map(function (it) { return '<span class="lg"><i style="background:' + it[1] + '"></i>' + esc(it[0]) + "</span>"; }).join("");
  }

  // Horizontal bars on one axis. rows: {label, value, text, color, tip}; opts: {min, max, left, rowH, ticks, unit}
  function bars(svgId, rows, opts) {
    var s = $(svgId);
    if (!s) return null;
    var W = opts.width || 640, L = opts.left || 170, R = opts.right || 150, rowH = opts.rowH || 30, T = opts.top || 6, gap = 2;
    var lo = opts.min, hi = opts.max, H = T + rows.length * rowH + 24;
    function X(v) { return L + (Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo) * (W - L - R); }
    s.setAttribute("viewBox", "0 0 " + W + " " + H);
    var ax = el("g", { "class": "axis" }, s);
    (opts.ticks || []).forEach(function (t) {
      el("line", { x1: X(t), x2: X(t), y1: T, y2: T + rows.length * rowH, "class": "grid-line" }, ax);
      txt(ax, X(t), H - 6, (opts.tickFmt ? opts.tickFmt(t) : t), null, "middle");
    });
    rows.forEach(function (r, i) {
      var y = T + i * rowH;
      txt(s, L - 10, y + rowH / 2 + 4, r.label, "chart-label", "end");
      if (r.value === null || r.value === undefined || isNaN(r.value)) { txt(s, L + 6, y + rowH / 2 + 4, "pending", "chart-label"); return; }
      var w = Math.max(2, X(r.value) - X(lo));
      if (opts.dots) {
        el("line", { x1: X(lo), x2: X(r.value), y1: y + rowH / 2, y2: y + rowH / 2, stroke: r.color, "stroke-width": 2, "stroke-opacity": 0.5 }, s);
        var d = el("circle", { cx: X(r.value), cy: y + rowH / 2, r: 6, fill: r.color, stroke: "#0E1A28", "stroke-width": 2, "class": "dot", style: "transition-delay:" + (i * 90) + "ms" }, s);
        tip(d, r.tip || (r.label + ": " + r.text));
        txt(s, X(r.value) + 12, y + rowH / 2 + 4, r.text, "val", "start");
        return;
      }
      var b = el("rect", { x: X(lo), y: y + gap + 4, height: rowH - 2 * gap - 8, rx: 4, fill: r.color, "class": "hbar", style: "width:" + w + "px;transition-delay:" + (i * 90) + "ms" }, s);
      if (r.dashed) { b.setAttribute("fill", "none"); b.setAttribute("stroke", r.color); b.setAttribute("stroke-width", 1.6); b.setAttribute("stroke-dasharray", "4 3"); }
      tip(b, r.tip || (r.label + ": " + r.text));
      txt(s, X(lo) + w + 8, y + rowH / 2 + 4, r.text, "val", "start");
    });
    return { svg: s, X: X, T: T, rowH: rowH, n: rows.length };
  }

  // ---------------------------------------------------------------- data
  var rowsB = (EQ.baselines || {}).rows || [];
  var v1 = rowsB.filter(function (r) { return r.label === "EctoQuant v1"; })[0] || {};
  var V2 = EQ.v2 || {};
  var Q = EQ.qwen4 || {};

  // ---------------------------------------------------------------- tested on: peak memory line
  safe("tested", function () {
    var n = $("testedNote");
    if (!n || !v1.memory_gib) return;
    n.textContent = "Other Macs: the 24 GB minimum follows from the peak memory measured here (" + f(v1.memory_gib, 1) + " GiB for Qwen3.8-27B" + (Q.peak_gib ? ", " + f(Q.peak_gib, 1) + " GiB for Qwen4-35B-A3B" : "") + "), not from runs on those Macs.";
  });

  // ---------------------------------------------------------------- what: bits per weight
  safe("bits", function () {
    var s = $("altBits");
    if (!s) return;
    var sq = 14, g = 3, x0 = 16;
    [["full precision (BF16)", 16, C.plain, "16 bits"], ["EctoQuant", 4, C.eq, "about 4 bits"]].forEach(function (r, i) {
      var y = 26 + i * 70;
      txt(s, x0, y, r[0], "chart-label");
      for (var k = 0; k < 16; k++) {
        var on = k < r[1];
        var c = el("rect", { x: x0 + k * (sq + g), y: y + 10, width: sq, height: sq, rx: 3, fill: on ? r[2] : "none", stroke: on ? "none" : "rgba(255,255,255,.14)", "class": "dot", style: "transition-delay:" + (k * 40 + i * 200) + "ms" }, s);
        if (on) tip(c, r[0] + ": bit " + (k + 1) + " of " + r[1]);
      }
      txt(s, x0, y + 44, r[3], "val");
    });
  });

  // ---------------------------------------------------------------- what: model size against Mac memory
  safe("size", function () {
    if (!$("altSize")) return;
    var q8full = 54 * GIB_PER_GB;
    var rows = [
      { label: "Qwen3.8-27B full", value: q8full, text: f(q8full, 0) + " GiB", color: C.plain, tip: "Qwen3.8-27B at full precision: 54 GB, " + f(q8full, 1) + " GiB" },
      { label: "Qwen3.8-27B EctoQuant", value: v1.gib, text: f(v1.gib, 2) + " GiB", color: C.eq },
      { label: "Qwen4-35B full", value: 106, text: "106 GiB", color: C.plain },
      { label: "Qwen4-35B EctoQuant", value: (Q.ours || {}).gib, text: f((Q.ours || {}).gib, 2) + " GiB", color: C.eq }
    ];
    var b = bars("altSize", rows, { min: 0, max: 110, left: 150, right: 62, rowH: 34, width: 400, top: 24, ticks: [0, 25, 50, 75, 100] });
    if (!b) return;
    [[24, "24 GB Mac"], [48, "48 GB Mac"]].forEach(function (m, i) {
      var x = b.X(m[0] * GIB_PER_GB);
      el("line", { x1: x, x2: x, y1: b.T - 2, y2: b.T + b.n * b.rowH, stroke: C.warm, "stroke-width": 1.5, "stroke-dasharray": "3 3" }, b.svg);
      var t = txt(b.svg, i === 0 ? x - 4 : x + 4, b.T - 8, m[1], "chart-label", i === 0 ? "end" : "start");
      t.style.fill = C.warm;
    });
    var cap = $("altSizeCap");
    if (cap) cap.textContent = "Dashed lines: the memory of a 24 GB and a 48 GB Mac, in GiB. macOS and other apps need part of it, so a model has to fit with room to spare. Full precision is 54 GB for Qwen3.8-27B and 106 GiB for Qwen4-35B-A3B.";
  });

  // ---------------------------------------------------------------- how: inside the file
  safe("file", function () {
    var s = $("altFile"), out = $("altFileDetail");
    if (!s || !out) return;
    var nh = V2.content_hashes ? V2.content_hashes.toLocaleString("en-US") + " tensors" : "every tensor";
    var parts = [
      { key: "hdr", x: 20, w: 74, name: "header", sub: "128 B", color: C.eq,
        info: "Header, 128 bytes: the magic word ECQF, version, alignment (128), tensor count, where the tensors and the manifest start and end, the file size, and two SHA-256 hashes: one of the tensor table (the model's fingerprint) and one of the manifest bytes." },
      { key: "ten", x: 98, w: 352, name: "tensors", sub: "about 13 GiB", color: C.other,
        info: "Tensor region: the weights as packed 3-bit and 4-bit codes with their scales, plus the parts kept at higher precision. Every tensor starts on a 128-byte boundary and the gaps between them must be zero. The runner maps this region straight into memory, so nothing is copied." },
      { key: "man", x: 454, w: 120, name: "manifest", sub: "JSON", color: C.warm,
        info: "Manifest, UTF-8 JSON: the model's settings, how each module was quantized, the tensor table (type, shape, offset, size and a SHA-256 of each tensor's bytes for " + nh + "), and the pinned hashes of the tokenizer and config files." },
      { key: "pad", x: 578, w: 42, name: "pad", sub: "zeros", color: C.plain,
        info: "Padding: zero bytes up to a multiple of 128." },
      { key: "side", x: 470, w: 150, y: 156, h: 40, name: "tokenizer files", sub: "next to the file", color: C.plain, outside: true,
        info: "Tokenizer and chat-template files travel next to the .ecqf file, not inside it. Their SHA-256 hashes are pinned in the manifest, and every reader refuses a missing or changed file." }
    ];
    var Y = 64, H = 50;
    var d = el("defs", {}, s), m = el("marker", { id: "altArrow", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, d);
    el("path", { d: "M0 0 L10 5 L0 10 z", fill: "#C9DAE6" }, m);
    // hash links: header -> manifest (above), manifest -> tensors (below), manifest -> tokenizer files
    el("path", { d: "M57 " + Y + " Q 290 -4 500 " + Y, fill: "none", stroke: "#C9DAE6", "stroke-width": 1.4, "stroke-dasharray": "4 4", "marker-end": "url(#altArrow)" }, s);
    txt(s, 290, 22, "the header holds the SHA-256 of the manifest and of the tensor table", "chart-label", "middle");
    el("path", { d: "M480 " + (Y + H) + " Q 380 196 280 " + (Y + H), fill: "none", stroke: "#C9DAE6", "stroke-width": 1.4, "stroke-dasharray": "4 4", "marker-end": "url(#altArrow)" }, s);
    txt(s, 230, 168, "the manifest holds a SHA-256 of every tensor", "chart-label", "middle");
    el("path", { d: "M545 " + (Y + H) + " V 154", fill: "none", stroke: "#C9DAE6", "stroke-width": 1.4, "stroke-dasharray": "4 4", "marker-end": "url(#altArrow)" }, s);
    txt(s, 551, 140, "pins", "chart-label", "start");
    var nodes = [];
    function show(p) {
      out.innerHTML = "<strong>" + esc(p.name.charAt(0).toUpperCase() + p.name.slice(1)) + ".</strong> " + esc(p.info.replace(/^[^:]*: /, "").replace(/^./, function (c) { return c.toUpperCase(); }));
      nodes.forEach(function (n) { n.r.setAttribute("stroke-width", n.p === p ? 2.4 : 1.2); n.r.setAttribute("fill-opacity", n.p === p ? 0.34 : 0.16); });
    }
    parts.forEach(function (p) {
      var g = el("g", { "class": "file-part", tabindex: 0, role: "button", "aria-label": p.name }, s);
      var y = p.y || Y, h = p.h || H;
      var r = el("rect", { x: p.x, y: y, width: p.w, height: h, rx: 6, fill: p.color, "fill-opacity": 0.16, stroke: p.color, "stroke-width": 1.2 }, g);
      txt(g, p.x + p.w / 2, y + h / 2 - 1, p.name, "val", "middle");
      if (p.w > 60) txt(g, p.x + p.w / 2, y + h / 2 + 14, p.sub, "chart-label", "middle");
      nodes.push({ p: p, r: r });
      g.addEventListener("mouseenter", function () { show(p); });
      g.addEventListener("focus", function () { show(p); });
      g.addEventListener("click", function () { show(p); });
    });
    show(parts[0]);
  });

  // ---------------------------------------------------------------- Qwen4: KL and agreement, small multiples
  safe("q4mini", function () {
    var box = $("altQ4Mini"), O = Q.ours, Cm = Q.community;
    if (!box || !O) return;
    var panels = [
      { title: "KL per token", max: 0.5, ticks: [0, 0.25, 0.5], fmt: function (v) { return f(v, 3); }, get: function (r) { return r.kl; } },
      { title: "agrees with the original", max: 100, ticks: [0, 50, 100], fmt: function (v) { return f(v, 1) + "%"; }, get: function (r) { return r.top1 * 100; } }
    ];
    var series = [["EctoQuant", O, C.eq]];
    if (Cm) series.push(["community 4-bit", Cm, C.other]);
    panels.forEach(function (p) {
      var wrap = document.createElement("div");
      wrap.className = "mini";
      wrap.innerHTML = '<div class="mini-title">' + esc(p.title) + "</div>";
      box.appendChild(wrap);
      var W = 300, Hh = 170, L = 40, B = 26, T = 18, bw = 64;
      var s = el("svg", { viewBox: "0 0 " + W + " " + Hh, role: "img", "aria-label": p.title }, null);
      wrap.appendChild(s);
      function Yv(v) { return T + (1 - v / p.max) * (Hh - T - B); }
      var ax = el("g", { "class": "axis" }, s);
      p.ticks.forEach(function (t) { el("line", { x1: L, x2: W - 10, y1: Yv(t), y2: Yv(t), "class": "grid-line" }, ax); txt(ax, L - 6, Yv(t) + 4, p.max > 1 ? t : t.toFixed(2), null, "end"); });
      series.forEach(function (sr, i) {
        var v = p.get(sr[1]), x = L + 30 + i * (bw + 40);
        var r = el("rect", { x: x, y: Yv(v), width: bw, height: Math.max(2, Yv(0) - Yv(v)), rx: 4, fill: sr[2], "class": "vbar", style: "transition-delay:" + (i * 120) + "ms" }, s);
        tip(r, sr[0] + ", " + p.title + ": " + p.fmt(v));
        txt(s, x + bw / 2, Yv(v) - 6, p.fmt(v), "val", "middle");
        txt(s, x + bw / 2, Hh - 8, sr[0], "chart-label", "middle");
      });
    });
    legend("altQ4MiniLegend", series.map(function (sr) { return [sr[0], sr[2]]; }));
  });

  // ---------------------------------------------------------------- Qwen4: writing speed by prompt length, ours against community
  safe("q4speed", function () {
    var s = $("altQ4Speed"), sp = Q.speed || [], cs = {};
    if (!s || !sp.length) return;
    (Q.community_speed || []).forEach(function (r) { cs[r.n] = r; });
    var W = 640, Hh = 230, L = 44, R = 12, T = 18, B = 34, max = 50;
    function Yv(v) { return T + (1 - v / max) * (Hh - T - B); }
    var ax = el("g", { "class": "axis" }, s);
    [0, 10, 20, 30, 40, 50].forEach(function (t) { el("line", { x1: L, x2: W - R, y1: Yv(t), y2: Yv(t), "class": "grid-line" }, ax); txt(ax, L - 6, Yv(t) + 4, t, null, "end"); });
    var gw = (W - L - R) / sp.length, bw = 44, g2 = 2;
    sp.forEach(function (r, i) {
      var cx = L + gw * i + gw / 2;
      var pair = [["EctoQuant", r.decode, C.eq]];
      if (cs[r.n]) pair.push(["community 4-bit", cs[r.n].decode, C.other]);
      pair.forEach(function (p, j) {
        var x = cx - (pair.length * bw + (pair.length - 1) * g2) / 2 + j * (bw + g2);
        var b = el("rect", { x: x, y: Yv(p[1]), width: bw, height: Yv(0) - Yv(p[1]), rx: 4, fill: p[2], "class": "vbar", style: "transition-delay:" + ((i * 2 + j) * 70) + "ms" }, s);
        tip(b, p[0] + ", " + r.n.toLocaleString("en-US") + "-token prompt: " + f(p[1], 1) + " tokens per second");
        txt(s, x + bw / 2, Yv(p[1]) - 6, f(p[1], 1), "val", "middle");
      });
      txt(s, cx, Hh - 12, r.n.toLocaleString("en-US") + " tokens", "chart-label", "middle");
    });
    legend("altQ4SpeedLegend", [["EctoQuant", C.eq], ["MLX community 4-bit", C.other]]);
  });

  // ---------------------------------------------------------------- Qwen4: speed mode
  safe("q4mtp", function () {
    var M = Q.mtp;
    if (!M || !M.plain || !M.k1) return;
    bars("altQ4Mtp", [
      { label: "plain", value: M.plain.decode_tok_s, text: f(M.plain.decode_tok_s, 1) + " tok/s", color: C.plain },
      { label: "speed mode, 1 guess", value: M.k1.decode_tok_s, text: f(M.k1.decode_tok_s, 1) + " tok/s, " + f(M.k1.speedup, 2) + "x", color: C.eq, tip: "Speed mode, one guess per step: " + f(M.k1.decode_tok_s, 1) + " tokens per second, " + f(M.k1.acceptance * 100, 0) + "% of guesses right" }
    ], { min: 0, max: 50, left: 170, right: 150, rowH: 34, ticks: [0, 10, 20, 30, 40, 50] });
  });

  // ---------------------------------------------------------------- Qwen3.8 speed mode
  safe("mtp", function () {
    var M = EQ.mtp;
    if (!M || !M.general || !$("altMtp")) return;
    var rows = [];
    [["everyday prompts", M.general], ["with a cartridge", M.cartridge]].forEach(function (g) {
      if (!g[1]) return;
      rows.push({ label: g[0] + ", plain", value: g[1].plain, text: f(g[1].plain, 1) + " tok/s", color: C.plain });
      rows.push({ label: g[0] + ", speed", value: g[1].mtp, text: f(g[1].mtp, 1) + " tok/s, " + f(g[1].speedup, 2) + "x", color: C.eq, tip: g[0] + ", speed mode: " + f(g[1].mtp, 1) + " tokens per second, " + f(g[1].acceptance * 100, 1) + "% of guesses right, " + g[1].prompts + " prompts" });
    });
    bars("altMtp", rows, { min: 0, max: 25, left: 200, right: 150, rowH: 32, ticks: [0, 5, 10, 15, 20, 25] });
    legend("altMtpLegend", [["plain mode", C.plain], ["speed mode (--mtp)", C.eq]]);
    var cap = $("altMtpCap");
    if (cap) cap.textContent = "Medians over " + M.general.prompts + " everyday prompts and " + (M.cartridge ? M.cartridge.prompts : "the") + " prompts with a cartridge loaded. Time to the first token barely moves (" + f(M.general.ttft_plain, 2) + " s plain, " + f(M.general.ttft_mtp, 2) + " s in speed mode, everyday prompts), and the output is identical in both modes.";
  });

  // ---------------------------------------------------------------- trust: check flow
  safe("trust", function () {
    var list = $("altTrust");
    if (!list) return;
    var nh = V2.content_hashes ? V2.content_hashes.toLocaleString("en-US") : "all";
    var steps = [
      ["Header", "magic word, version, sizes and offsets add up", "inspector"],
      ["Layout", "every tensor's offset, size and padding; gaps are zero", "inspector"],
      ["Manifest", "its bytes match the SHA-256 in the header", "inspector"],
      ["Weights", "each tensor's bytes match its own SHA-256 (" + nh + " hashes)", "inspector"],
      ["Tokenizer", "tokenizer, config and chat template match their pins", "inspector and runner"],
      ["Cartridge", "its fingerprint matches this exact file", "runner"]
    ];
    var cases = {
      ok: { fail: -1, result: "Loads. " + (V2.inspect_checks ? V2.inspect_checks.toLocaleString("en-US") + " checks pass on the released file." : "Every check passes.") },
      bit: { fail: 3, result: V2.tamper_caught === false ? "Not caught (see the report)." : "Refused. The inspector names the changed tensor." },
      tok: { fail: 4, result: "Refused. Every runner refuses a changed tokenizer or chat template." },
      cart: { fail: 5, result: V2.refuses_v1_cartridge === false ? "Not refused (see the report)." : "Refused. A cartridge made for another model file does not load." }
    };
    var ICON_OK = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M6 10.5l2.6 2.6L14 7.6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    var ICON_NO = '<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="8.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M7 7l6 6M13 7l-6 6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>';
    function render(key) {
      var c = cases[key];
      list.innerHTML = steps.map(function (s, i) {
        var st = c.fail < 0 || i < c.fail ? "pass" : (i === c.fail ? "fail" : "after");
        var badge = st === "pass" ? '<span class="tbadge pass">' + ICON_OK + "pass</span>" : st === "fail" ? '<span class="tbadge fail">' + ICON_NO + "fail</span>" : '<span class="tbadge after">not needed</span>';
        return '<li class="tstep ' + st + '" style="transition-delay:' + (i * 70) + 'ms"><span class="tnum">' + (i + 1) + '</span><span class="tbody"><strong>' + esc(s[0]) + ":</strong> " + esc(s[1]) + '<span class="twho">' + esc(s[2]) + "</span></span>" + badge + "</li>";
      }).join("") + '<li class="tresult ' + (c.fail < 0 ? "pass" : "fail") + '">' + (c.fail < 0 ? ICON_OK : ICON_NO) + "<span>" + esc(c.result) + "</span></li>";
    }
    var btns = document.querySelectorAll(".tmode");
    btns.forEach(function (b) {
      b.setAttribute("aria-pressed", b.classList.contains("on") ? "true" : "false");
      b.addEventListener("click", function () {
        btns.forEach(function (x) { x.classList.toggle("on", x === b); x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
        render(b.getAttribute("data-case"));
      });
    });
    render("ok");
  });

  // ---------------------------------------------------------------- what is new: tally with icons
  safe("tally", function () {
    var box = $("altTally");
    if (!box) return;
    var counts = { known: 0, open: 0, ours: 0 };
    document.querySelectorAll("#new td .tag").forEach(function (t) { ["known", "open", "ours"].forEach(function (k) { if (t.classList.contains(k)) counts[k]++; }); });
    var ICON = {
      known: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5C4 4.7 4.7 4 5.5 4H11v16H5.5C4.7 20 4 19.3 4 18.5zM20 5.5c0-.8-.7-1.5-1.5-1.5H13v16h5.5c.8 0 1.5-.7 1.5-1.5z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>',
      open: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="10.5" cy="10.5" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M15 15l5 5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
      ours: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M14.5 4.5a4.5 4.5 0 0 0-4.3 5.8L4 16.5 7.5 20l6.2-6.2a4.5 4.5 0 0 0 5.8-4.3l-2.6 2.6-2.8-.6-.6-2.8z" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/></svg>'
    };
    var groups = [["known", "known", "published by others first"], ["open", "not found elsewhere", "one detail of the cartridge design"], ["ours", "engineering", "careful build and measurement"]];
    box.innerHTML = groups.map(function (g) {
      var cells = "";
      for (var i = 0; i < counts[g[0]]; i++) cells += '<span class="tcell ' + g[0] + '" title="' + g[1] + '">' + ICON[g[0]] + "</span>";
      return '<div class="tgroup"><div class="tcells">' + cells + '</div><div class="tlab"><b>' + counts[g[0]] + " " + g[1] + "</b><span>" + g[2] + "</span></div></div>";
    }).join("");
  });

  // ---------------------------------------------------------------- what did not work: healing, lossless floor, vision tiles
  safe("heal", function () {
    var H = EQ.heal;
    if (!H || !H.length) return;
    bars("altHeal", H.map(function (r) {
      var healed = /^Healed/.test(r.label);
      return { label: r.label, value: r.wiki_ppl, text: f(r.wiki_ppl, 3), color: healed ? C.warm : C.plain, tip: r.label + ": WikiText-2 perplexity " + f(r.wiki_ppl, 3) + ", Python " + f(r.code_ppl, 3) };
    }), { dots: true, min: 9.0, max: 10.0, left: 210, right: 90, rowH: 32, ticks: [9.0, 9.25, 9.5, 9.75, 10.0], tickFmt: function (t) { return t.toFixed(2); } });
  });
  safe("lossless", function () {
    var Lz = EQ.lossless;
    if (!Lz) return;
    var save = Lz.file_gib - Lz.floor_gib;
    bars("altLossless", [
      { label: "whole file as stored", value: Lz.file_gib, text: f(Lz.file_gib, 2) + " GiB, 4.19 bpw (" + f(Lz.stored_bpw, 2) + " weight codes only)", color: C.eq, tip: "Stored file: " + f(Lz.file_gib, 2) + " GiB, 4.19 bpw whole-file (" + f(Lz.stored_bpw, 2) + " bpw weight codes only)" },
      { label: "lossless floor", value: Lz.floor_gib, text: f(Lz.floor_gib, 2) + " GiB, " + f(save, 2) + " GiB less", color: C.plain, dashed: true, tip: "Entropy floor: " + f(Lz.floor_gib, 2) + " GiB (" + f(Lz.entropy_bpw, 2) + " bpw weight codes only, " + Math.round((1 - Lz.floor_gib / Lz.file_gib) * 100) + "% smaller)" }
    ], { min: 0, max: 14, left: 140, right: 300, rowH: 32, ticks: [0, 4, 8, 12] });
  });
  safe("vision", function () {
    var box = $("altVision"), V = EQ.vision;
    if (!box || !V) return;
    box.innerHTML = V.map(function (v) {
      var name = v.image.replace(/\.png$/, "").replace(/_/g, " ");
      return '<div class="vtile ' + (v.pass ? "pass" : "fail") + '"><span class="vmark">' + (v.pass ? "pass" : "fail") + '</span><b>' + esc(name) + '</b><span class="vans">' + esc(v.answer) + "</span></div>";
    }).join("");
  });

  // ---------------------------------------------------------------- limits: counts, once page.js has filled the lines it owns
  document.addEventListener("DOMContentLoaded", function () {
    safe("vcount", function () {
      document.querySelectorAll("#limits .verdict").forEach(function (v) {
        var n = 0;
        v.querySelectorAll("p").forEach(function (p) { if (p.textContent.trim()) n++; });
        var c = v.querySelector(".vcount");
        if (c) c.textContent = n;
      });
    });
  });
})();
