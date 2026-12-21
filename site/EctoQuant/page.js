(function () {
  "use strict";
  var EQ = window.EQ || {};
  var NS = "http://www.w3.org/2000/svg";
  var C = { v1: "#8FA8BA", v2: "#5FD8FF", iq4: "#FFB86B", q4k: "#FF7A7A", mlx: "#A99BFF", bfly: "#5FD8FF", lora1: "#FFB86B", lora1d: "#FF7A7A", lora4: "#A99BFF" };
  var PENDING = '<span class="pending">pending</span>';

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
  function f(v, n) { return v === null || v === undefined ? null : Number(v).toFixed(n === undefined ? 2 : n); }
  function pct(v, n) { if (v === null || v === undefined) return null; var s = (v * 100).toFixed(n === undefined ? 1 : n); return (v > 0 ? "+" : "") + s + "%"; }
  function or(v) { return v === null || v === undefined ? PENDING : v; }
  function colorFor(label) {
    if (/v2/.test(label) || label === "EctoQuant") return C.v2;
    if (/v1/.test(label)) return C.v1;
    if (/IQ4/.test(label)) return C.iq4;
    if (/Q4_K/.test(label)) return C.q4k;
    return C.mlx;
  }
  function table(id, head, rows, bestIdx) {
    var t = $(id);
    if (!t) return;
    var h = "<thead><tr>" + head.map(function (c) { return "<th" + (c.num ? ' class="num"' : "") + ">" + c.t + "</th>"; }).join("") + "</tr></thead><tbody>";
    rows.forEach(function (r, i) {
      h += "<tr" + (bestIdx && bestIdx.indexOf(i) >= 0 ? ' class="best"' : "") + ">" + r.map(function (c, j) { return "<td" + (head[j].num ? ' class="num"' : "") + ">" + or(c) + "</td>"; }).join("") + "</tr>";
    });
    t.innerHTML = h + "</tbody>";
  }

  var B = (EQ.baselines || {}).rows || [];
  var byLabel = {};
  B.forEach(function (r) { byLabel[r.label] = r; });
  var v1 = byLabel["EctoQuant v1"] || {}, v2 = byLabel["EctoQuant v2"] || {}, iq4 = byLabel["llama.cpp IQ4_XS"] || {}, mlx = byLabel["MLX 4-bit"] || {};
  var V2 = EQ.v2 || {};
  var v2speed = V2.speed;
  // the released file is the only EctoQuant row shown; it has the same size and layout as the earlier internal file,
  // so its memory is that measurement, and its speed is its own paired measurement
  B = B.filter(function (r) { return r.label !== "EctoQuant v1"; }).map(function (r) {
    if (r.label !== "EctoQuant v2") return r;
    var o = {}; for (var k in r) o[k] = r[k];
    o.label = "EctoQuant";
    if (v2speed) { o.decode_min = v2speed.v2; o.decode_max = v2speed.v2; }
    o.memory_gib = v1.memory_gib;
    return o;
  });
  v2 = B.filter(function (r) { return r.label === "EctoQuant"; })[0] || v2;

  // ---------------------------------------------------------------- headline facts
  (function () {
    var facts = [
      [f(v2.gib, 2) + " GiB", "one file holds the whole 27B model, so it fits a 24 GB Mac"],
      [f(v2.ppl, 3), "WikiText-2 perplexity on the full test set (lower is better); MLX 4-bit: " + f(mlx.ppl, 3)],
      [f(v2.decode_min, 1), "tokens per second in plain mode on an M4 Pro, about 10 words per second"],
      [cartKiB() + " KiB", "skill cartridge file; it only changes rotation angles the runner already applies, so no extra work per token"]
    ];
    function cartKiB() {
      var b = ((EQ.step3 || {}).runs || []).filter(function (r) { return r.arm === "bfly" && r.ecpl_bytes; }).map(function (r) { return r.ecpl_bytes; });
      if (!b.length) return "~340"; b.sort(function (x, y) { return x - y; }); return "~" + Math.round(b[b.length >> 1] / 10240) * 10;
    }
    var M = EQ.mtp, Tk = {}, Lc = EQ.longctx;
    (EQ.tasks || []).forEach(function (t) { Tk[t.key] = t; });
    if (M && M.general) facts.push([f(M.general.mtp, 1) + " tok/s", "in speed mode, " + f(M.general.speedup, 2) + "x its own plain mode, with exactly the same output"]);
    if (Tk.humaneval) facts.push([f(Tk.humaneval.accuracy * 100, 1) + "%", "of " + Tk.humaneval.items + " Python tasks pass their hidden tests (HumanEval)"]);
    if (Tk.global_mmlu) facts.push([f(Tk.global_mmlu.accuracy * 100, 1) + "%", "right on multiple choice in German, Spanish, Chinese, Japanese and Arabic"]);
    if (Lc && Lc.exact && Lc.llama) {
      var le = Lc.exact[Lc.exact.length - 1], ll = Lc.llama[Lc.llama.length - 1];
      facts.push([f(le.tok_s, 0) + " tok/s", "reading speed on a " + le.n.toLocaleString("en-US") + "-token prompt; llama.cpp reads " + f(ll.tok_s, 0) + ". The weak spot.", "warn"]);
    }
    $("facts").innerHTML = facts.map(function (x) { return '<div class="fact solid' + (x[2] ? " " + x[2] : "") + '"><strong>' + x[0] + "</strong><span>" + x[1] + "</span></div>"; }).join("");
  })();

  // ---------------------------------------------------------------- comparison table
  (function () {
    var rows = B.map(function (r) {
      var speed = r.decode_min ? (Math.abs(r.decode_max - r.decode_min) < 0.05 ? f(r.decode_min) : f(r.decode_min) + " to " + f(r.decode_max)) : null;
      return [r.label, f(r.gib), speed, r.memory_gib ? f(r.memory_gib) : null, f(r.ppl, 3)];
    });
    table("cmpTable", [{ t: "runner and file" }, { t: "file GiB", num: 1 }, { t: "decode tok/s", num: 1 }, { t: "memory GiB", num: 1 }, { t: "perplexity", num: 1 }], rows, [0]);
  })();

  // ---------------------------------------------------------------- size vs quality scatter
  (function () {
    var s = $("scatter");
    if (!s) return;
    var W = 640, H = 300, L = 60, R = 24, T = 18, Bm = 44;
    var xs = [12.8, 16.8], ys = [8.3, 8.95];
    function X(v) { return L + (v - xs[0]) / (xs[1] - xs[0]) * (W - L - R); }
    function Y(v) { return T + (ys[1] - v) / (ys[1] - ys[0]) * (H - T - Bm); }
    var ax = el("g", { "class": "axis" }, s);
    for (var g = 13; g <= 16.5; g += 1) { el("line", { x1: X(g), x2: X(g), y1: T, y2: H - Bm, "class": "grid-line" }, ax); txt(ax, X(g), H - Bm + 18, g + " GiB", null, "middle"); }
    for (var p = 8.4; p <= 8.91; p += 0.1) { el("line", { x1: L, x2: W - R, y1: Y(p), y2: Y(p), "class": "grid-line" }, ax); txt(ax, L - 8, Y(p) + 4, p.toFixed(1), null, "end"); }
    txt(ax, W / 2, H - 6, "file size", null, "middle");
    var yl = txt(ax, 14, H / 2, "perplexity", null, "middle"); yl.setAttribute("transform", "rotate(-90 14 " + H / 2 + ")");
    B.forEach(function (r, i) {
      if (!r.ppl || !r.gib) return;
      var c = el("circle", { cx: X(r.gib), cy: Y(r.ppl), r: 8, fill: colorFor(r.label), "class": "dot", style: "transition-delay:" + (i * 120) + "ms" }, s);
      el("title", {}, c).textContent = r.label + ": " + f(r.gib) + " GiB, perplexity " + f(r.ppl, 3);
      var right = r.gib > 15, below = r.label === "EctoQuant";
      txt(s, X(r.gib) + (right ? -14 : (below ? 0 : 14)), Y(r.ppl) + (below ? 26 : 4), r.label + "  " + f(r.ppl, 3), "val", right ? "end" : "start");
    });
  })();

  // ---------------------------------------------------------------- Qwen4-35B-A3B
  function qwen4() {
    var Q = EQ.qwen4;
    if (!Q || !$("q4Table")) return;
    var O = Q.ours, Cm = Q.community, sp = Q.speed || [], M = Q.mtp;
    var dmin = Math.min.apply(null, sp.map(function (r) { return r.decode; })), dmax = Math.max.apply(null, sp.map(function (r) { return r.decode; }));
    var facts = [
      [f(O.gib, 1) + " GiB", "one file for a model that is 106 GiB at full precision; runs on a 48 GB Mac (peak memory " + f(Q.peak_gib, 1) + " GiB)"],
      [pct(O.ppl / Q.ref_ppl - 1), "perplexity over the original model; the community 4-bit build of the same size: " + (Cm ? pct(Cm.ppl / Q.ref_ppl - 1) : PENDING)],
      [f(dmin, 0) + " to " + f(dmax, 0) + " tok/s", "decode speed on an M4 Pro, prompts of 128 to 4,096 tokens"],
      [f(Q.vision_mib, 0) + " + " + f(Q.mtp_mib, 0) + " MiB", "side files for images and for speed mode, both checked against the original code"]
    ];
    $("q4Facts").innerHTML = facts.map(function (x) { return '<div class="fact solid"><strong>' + x[0] + "</strong><span>" + x[1] + "</span></div>"; }).join("");
    $("q4QualLine").textContent = "Same text, same runner, " + Q.windows + " windows of " + Q.seq + " tokens of WikiText-2. Perplexity measures how surprised a model is by real text (lower is better). \"Agrees\" is how often the file picks the same next token as the original model; KL measures how far its whole prediction drifts from the original's.";
    var rows = [["Original BF16 (Qwen)", "106", f(Q.ref_ppl, 3), "reference", "0", "100%"],
                ["EctoQuant", f(O.gib, 2), f(O.ppl, 3), pct(O.ppl / Q.ref_ppl - 1), f(O.kl, 3), f(O.top1 * 100, 1) + "%"]];
    if (Cm) rows.push(["MLX community 4-bit", f(Cm.gib, 2), f(Cm.ppl, 3), pct(Cm.ppl / Q.ref_ppl - 1), f(Cm.kl, 3), f(Cm.top1 * 100, 1) + "%"]);
    table("q4Table", [{ t: "file" }, { t: "GiB", num: 1 }, { t: "perplexity", num: 1 }, { t: "vs original", num: 1 }, { t: "KL per token", num: 1 }, { t: "agrees with original", num: 1 }], rows, [1]);
    var bars = [{ label: "EctoQuant", value: (O.ppl / Q.ref_ppl - 1) * 100, text: pct(O.ppl / Q.ref_ppl - 1), color: colorFor("EctoQuant v2") }];
    if (Cm) bars.push({ label: "MLX community 4-bit", value: (Cm.ppl / Q.ref_ppl - 1) * 100, text: pct(Cm.ppl / Q.ref_ppl - 1), color: colorFor("MLX 4-bit") });
    hbars("q4Bars", bars, { min: 0, max: 30, rowH: 40 });
    $("q4Cap").textContent = "Both files are about 30 GiB. Original BF16 perplexity " + f(Q.ref_ppl, 3) + ".";
    if (Q.ablation) table("q4Ablation", [{ t: "community build, put back to full precision" }, { t: "perplexity", num: 1 }, { t: "KL", num: 1 }, { t: "agrees", num: 1 }],
      Q.ablation.map(function (r) { return [r.restored_to_bf16, f(r.ppl, 3), f(r.kl, 3), f(r.top1 * 100, 1) + "%"]; }).concat([["EctoQuant file (for comparison)", f(O.ppl, 3), f(O.kl, 3), f(O.top1 * 100, 1) + "%"]]));
    var cs = {}; (Q.community_speed || []).forEach(function (r) { cs[r.n] = r; });
    table("q4Speed", [{ t: "prompt tokens", num: 1 }, { t: "EctoQuant reading, tok/s", num: 1 }, { t: "EctoQuant writing, tok/s", num: 1 }, { t: "community writing, tok/s", num: 1 }],
      sp.map(function (r) { return [r.n.toLocaleString("en-US"), f(r.prefill, 0), f(r.decode, 1), cs[r.n] ? f(cs[r.n].decode, 1) : null]; }));
    $("q4SpeedNote").textContent = "Same runner, 128 new tokens, greedy, after a warm-up. The community build writes a little faster because it also rounds the output layer to 4 bits; its reading speed was measured with an older warm-up and is left out. Peak memory " + f(Q.peak_gib, 1) + " GiB (community " + f(Q.community_peak_gib, 1) + " GiB).";
    if (Q.vision) {
      var vc = Q.vision_check, np = Q.vision.filter(function (v) { return v.pass; }).length;
      $("q4VisLine").innerHTML = "The image encoder is kept at full precision in its own side file. Run on the same picture, it gives the same output as the official Qwen4 code to within rounding (relative difference " + (vc ? vc.rel_error.toExponential(1) : PENDING) + "). On four questions about simple test pictures, " + np + " of " + Q.vision.length + " answers contain the expected words. The encoder runs on the CPU, under a second per picture; the answer is written at about " + f(Q.vision[Q.vision.length - 1].decode_tok_s, 0) + " tokens per second.";
      table("q4Vision", [{ t: "picture" }, { t: "question" }, { t: "answer" }, { t: "pass" }],
        Q.vision.map(function (v) { return [v.image.replace(".png", "").replace(/_/g, " "), v.question, v.answer, v.pass ? "pass" : "fail"]; }));
    }
    if (M) {
      $("q4MtpLine").textContent = "The checkpoint's own draft head (MTP) is kept as a 4-bit side file. It guesses the next token; the main model checks the guess in the same pass. With one guess per step it is right " + f(M.k1.acceptance * 100, 0) + "% of the time and writing is " + f(M.k1.speedup, 2) + "x faster. The text follows the model's own greedy choices; where two tokens tie exactly after rounding, the order of the computation can pick the other one.";
      table("q4Mtp", [{ t: "mode" }, { t: "writing, tok/s", num: 1 }, { t: "guesses right", num: 1 }, { t: "tokens per main pass", num: 1 }, { t: "vs plain", num: 1 }],
        [["plain", f(M.plain.decode_tok_s, 1), "", "1.00", "1.00x"]].concat([1, 2, 3].filter(function (k) { return M["k" + k]; }).map(function (k) { var r = M["k" + k]; return [k + (k === 1 ? " guess" : " guesses") + " per step", f(r.decode_tok_s, 1), f(r.acceptance * 100, 0) + "%", f(r.tokens_per_pass, 2), f(r.speedup, 2) + "x"]; })), [1]);
    }
    if ($("holdQ4")) $("holdQ4").innerHTML = "Qwen4-35B-A3B in " + f(O.gib, 1) + " GiB loses " + pct(O.ppl / Q.ref_ppl - 1) + " perplexity; the community build of the same size loses " + (Cm ? pct(Cm.ppl / Q.ref_ppl - 1) : PENDING) + ".";
  }

  // ---------------------------------------------------------------- horizontal bars helper
  function hbars(svgId, items, opts) {
    var s = $(svgId);
    if (!s) return;
    var W = 640, L = opts.left || 170, R = 70, rowH = opts.rowH || 34, T = 8;
    var lo = opts.min, hi = opts.max;
    function X(v) { return L + (v - lo) / (hi - lo) * (W - L - R); }
    s.setAttribute("viewBox", "0 0 " + W + " " + (T + items.length * rowH + 22));
    if (opts.zero !== undefined) el("line", { x1: X(opts.zero), x2: X(opts.zero), y1: 0, y2: T + items.length * rowH, stroke: "rgba(255,255,255,.3)" }, s);
    items.forEach(function (it, i) {
      var y = T + i * rowH;
      txt(s, L - 10, y + rowH / 2 + 4, it.label, "chart-label", "end");
      if (it.value === null || it.value === undefined) { txt(s, L + 6, y + rowH / 2 + 4, "pending", "chart-label"); return; }
      var x0 = X(Math.max(lo, Math.min(it.base === undefined ? lo : it.base, it.value)));
      var x1 = X(Math.max(lo, Math.min(hi, Math.max(it.base === undefined ? lo : it.base, it.value))));
      var r = el("rect", { x: x0, y: y + 7, height: rowH - 14, rx: 6, fill: it.color, "class": "hbar", style: "width:" + Math.max(2, x1 - x0) + "px;transition-delay:" + (i * 90) + "ms" }, s);
      el("title", {}, r).textContent = it.label + ": " + it.text;
      if (it.lo !== undefined && it.hi !== undefined) {
        el("line", { x1: X(it.lo), x2: X(it.hi), y1: y + rowH / 2, y2: y + rowH / 2, stroke: "#EAF4FA", "stroke-width": 1.5 }, s);
        el("line", { x1: X(it.lo), x2: X(it.lo), y1: y + rowH / 2 - 5, y2: y + rowH / 2 + 5, stroke: "#EAF4FA", "stroke-width": 1.5 }, s);
        el("line", { x1: X(it.hi), x2: X(it.hi), y1: y + rowH / 2 - 5, y2: y + rowH / 2 + 5, stroke: "#EAF4FA", "stroke-width": 1.5 }, s);
      }
      var vx = it.value >= (opts.zero === undefined ? lo : opts.zero) ? Math.max(x1, it.hi !== undefined ? X(it.hi) : 0) + 8 : Math.min(x0, it.lo !== undefined ? X(it.lo) : 1e9) - 8;
      txt(s, vx, y + rowH / 2 + 4, it.text, "val", it.value >= (opts.zero === undefined ? lo : opts.zero) ? "start" : "end");
    });
  }

  qwen4();
  hbars("speedBars", B.filter(function (r) { return r.decode_min; }).map(function (r) {
    var v = (r.decode_min + r.decode_max) / 2;
    var t = Math.abs(r.decode_max - r.decode_min) < 0.05 ? f(r.decode_min) : f(r.decode_min, 1) + " to " + f(r.decode_max, 1);
    return { label: r.label, value: v, text: t, color: colorFor(r.label) };
  }), { min: 0, max: 17, rowH: 32 });

  hbars("pplBars", B.slice().sort(function (a, b) { return b.ppl - a.ppl; }).map(function (r) {
    return { label: r.label + " (" + f(r.gib) + " GiB)", value: r.ppl, text: f(r.ppl, 3), color: colorFor(r.label) };
  }), { min: 8.0, max: 9.0, left: 230, rowH: 40 });

  (function () {
    var cap = $("v2cap");
    if (!cap || !v2.ppl) return;
    cap.innerHTML = "EctoQuant scores " + f(v2.ppl, 3) + " at " + f(v2.gib) + " GiB: about the same as MLX 4-bit (" + f(mlx.ppl, 3) + ") with a " + Math.round((1 - v2.gib / mlx.gib) * 100) + "% smaller file. llama.cpp's IQ4_XS is " + Math.round((1 - iq4.ppl / v2.ppl) * 1000) / 10 + "% better at " + f(iq4.gib) + " GiB. All files scored by the same script on the same 567 windows.";
  })();

  var ORDER = ["repro", "attn_gptq", "attn4_gu3", "gu3", "mlp3", "bf16"];
  hbars("gateBars", (EQ.gate || []).filter(function (g) { return g.recipe !== "shipped"; }).sort(function (a, b) { return ORDER.indexOf(a.recipe) - ORDER.indexOf(b.recipe); }).map(function (g) {
    var good = g.wiki < 0;
    return { label: g.label + " (" + f(g.gib) + " GiB)", value: g.wiki * 100, base: 0, lo: g.wiki_ci[0] * 100, hi: g.wiki_ci[1] * 100, text: pct(g.wiki, 2), color: g.recipe === "bf16" ? "#8FA8BA" : (good ? C.v2 : C.lora1) };
  }), { min: -3, max: 3, zero: 0, left: 290, rowH: 34 });

  // ---------------------------------------------------------------- trust list
  (function () {
    var items = [
      "<strong>" + (V2.inspect_checks ? V2.inspect_checks.toLocaleString("en-US") : PENDING) + " checks</strong> pass on the model file: header, every tensor's offset, size and padding, every module's description, and the hash of all 13 GiB of weights.",
      "<strong>" + (V2.content_hashes ? V2.content_hashes.toLocaleString("en-US") : PENDING) + " per-tensor hashes</strong> bind the fingerprint to the actual weight bytes.",
      "<strong>One flipped bit</strong> inside one weight tensor: " + (V2.tamper_caught === true ? "caught, and the inspector names the tensor." : V2.tamper_caught === false ? "NOT caught (see the report)." : PENDING),
      "<strong>Wrong cartridge:</strong> " + (V2.refuses_v1_cartridge === true ? "the runner refuses a cartridge made for any other model file, even one with the same size and layout." : PENDING),
      "<strong>Tokenizer files</strong> are pinned by hash too: every runner refuses a changed tokenizer or chat template.",
      "<strong>Same answer every time:</strong> repeated greedy runs give identical tokens, and the native runner matches an independent MLX reference token for token over 256 tokens."
    ];
    $("trustList").innerHTML = items.map(function (x) { return "<li>" + x + "</li>"; }).join("");
  })();

  // ---------------------------------------------------------------- cartridges
  (function () {
    var S = EQ.step3 || {}, runs = S.runs || [];
    var names = { bfly: "Butterfly cartridge (layers 54-63)", lora1: "LoRA rank 1 (layers 60-63)", lora1d: "LoRA rank 1 (layers 54-63)", lora4: "LoRA rank 4 (layers 54-63, 10x params)" };
    var short = { bfly: "Butterfly", lora1: "LoRA r1, L60-63", lora1d: "LoRA r1, L54-63", lora4: "LoRA r4, L54-63" };
    var s = $("cartScatter");
    var W = 640, H = 330, L = 56, R = 20, T = 14, Bm = 44, xmax = 60, ymax = 120;
    function X(v) { return L + Math.min(v, xmax) / xmax * (W - L - R); }
    function Y(v) { return T + (ymax - v) / ymax * (H - T - Bm); }
    var ax = el("g", { "class": "axis" }, s);
    for (var gx = 0; gx <= xmax; gx += 10) { el("line", { x1: X(gx), x2: X(gx), y1: T, y2: H - Bm, "class": "grid-line" }, ax); txt(ax, X(gx), H - Bm + 18, "+" + gx + "%", null, "middle"); }
    for (var gy = 0; gy <= ymax; gy += 20) { el("line", { x1: L, x2: W - R, y1: Y(gy), y2: Y(gy), "class": "grid-line" }, ax); txt(ax, L - 8, Y(gy) + 4, gy, null, "end"); }
    txt(ax, W / 2, H - 6, "Python forgetting (perplexity increase on Python source)", null, "middle");
    var yl = txt(ax, 12, H / 2, "exact translations, of 120", null, "middle"); yl.setAttribute("transform", "rotate(-90 12 " + H / 2 + ")");
    var diverged = 0;
    runs.forEach(function (r, i) {
      var fc = r.code * 100;
      if (fc > xmax || r.test === 0) { diverged++; return; }
      var c = el("circle", { cx: X(fc), cy: Y(r.test), r: r.kl > 0 ? 7 : 6, fill: r.kl > 0 ? "none" : C[r.arm], stroke: C[r.arm], "stroke-width": 2, opacity: .92, "class": "dot", style: "transition-delay:" + (i * 50) + "ms" }, s);
      el("title", {}, c).textContent = names[r.arm] + ", lr " + r.lr + (r.kl ? ", KL " + r.kl : "") + ", seed " + r.seed + ": " + r.test + "/120 exact, Python " + pct(r.code) + ", WikiText " + pct(r.wiki);
    });
    $("cartLegend").innerHTML = Object.keys(names).map(function (k) { return '<span class="lg"><i style="background:' + C[k] + '"></i>' + names[k] + "</span>"; }).join("") + '<span class="lg"><i style="border:2px solid #C9DAE6;background:none"></i>with forgetting penalty (KL)</span>';
    $("cartCap").textContent = "Each dot is one training run (hover for details). " + diverged + " runs that diverged (0 exact, or forgetting above +60%) are left out of the chart and listed in the table. Base model: " + S.base_test + " of 120.";

    var groups = {};
    runs.forEach(function (r) { var k = r.arm + "|" + r.lr + "|" + r.kl; (groups[k] = groups[k] || []).push(r); });
    var rows = Object.keys(groups).sort().map(function (k) {
      var g = groups[k], r0 = g[0];
      function m(key) { return g.reduce(function (a, r) { return a + r[key]; }, 0) / g.length; }
      var tests = g.map(function (r) { return r.test; }).join(", ");
      return [short[r0.arm], r0.params.toLocaleString("en-US"), r0.lr, r0.kl || "0", g.length, tests, g.map(function (r) { return r.ood; }).join(", "), m("wiki") > 10 ? "diverged" : pct(m("wiki")), m("code") > 10 ? "diverged" : pct(m("code"))];
    });
    table("cartTable", [{ t: "arm" }, { t: "params", num: 1 }, { t: "lr", num: 1 }, { t: "KL", num: 1 }, { t: "seeds", num: 1 }, { t: "test exact (each seed)" }, { t: "OOD exact of 80" }, { t: "WikiText forgetting", num: 1 }, { t: "Python forgetting", num: 1 }], rows);
    var T = EQ.trainer;
    $("trainerLine").innerHTML = T ? "Smoke test on 60 examples: " + Math.round(T.total_seconds) + " s end to end on the M4 Pro, held-out token accuracy " + f(T.held_out_token_acc_before, 3) + " to " + f(T.held_out_token_acc_after, 3) + " after 3 steps, and the cartridge loads in the native runner." : "";
  })();

  // ---------------------------------------------------------------- speed lever
  (function () {
    var M = EQ.mtp;
    if (!M) return;
    var G = M.general, C = M.cartridge;
    var facts = [
      [f(G.mtp, 1) + " tok/s", "with the head, against " + f(G.plain, 1) + " without (median, " + G.prompts + " everyday prompts)"],
      [f(G.speedup, 2) + "x", "faster, paired per prompt (" + f(G.speedup_min, 2) + " to " + f(G.speedup_max, 2) + "x); " + f(C.speedup, 2) + "x with a cartridge loaded"],
      [f(G.acceptance * 100, 1) + "%", "of the head's guesses are right (" + f(C.acceptance * 100, 1) + "% on the cartridge prompts)"],
      [(G.identical && C.identical) ? "Identical" : "NOT identical", "text, token for token, and the same top-10 scores bit for bit at every step, on all " + (G.prompts + C.prompts) + " prompts"],
      [f(M.head_mib, 0) + " MiB", "extra file for the head (" + (M.params / 1e6).toFixed(0) + " M parameters at 4 bits)"],
      [f(G.ttft_mtp, 2) + " s", "to the first token with the head (" + f(G.ttft_plain, 2) + " s without)"]
    ];
    $("mtpFacts").innerHTML = facts.map(function (x) { return '<div class="fact solid"><strong>' + x[0] + "</strong><span>" + x[1] + "</span></div>"; }).join("");
  })();

  // ---------------------------------------------------------------- negative results
  (function () {
    table("healTable", [{ t: "setting" }, { t: "WikiText perplexity", num: 1 }, { t: "Python perplexity", num: 1 }],
      (EQ.heal || []).map(function (h) { return [h.label, f(h.wiki_ppl, 3), f(h.code_ppl, 3)]; }));
    var Lz = EQ.lossless;
    if (Lz) $("losslessLine").textContent = "Could the file be packed tighter without changing a single weight? The stored codes use " + f(Lz.stored_bpw) + " bits per weight but carry only " + f(Lz.entropy_bpw) + " bits of information, because rotation makes them almost uniformly spread. A perfect lossless coder would shrink the file from " + f(Lz.file_gib) + " to " + f(Lz.floor_gib) + " GiB, " + Math.round((1 - Lz.floor_gib / Lz.file_gib) * 100) + "% smaller, and it only pays off if decoding is fused into the GPU kernel. Published work already does this for other formats, so it is not new.";
    table("visionTable", [{ t: "test image" }, { t: "answer" }, { t: "result" }, { t: "answer without the image" }],
      (EQ.vision || []).map(function (v) { return [v.image.replace(".png", "").replace(/_/g, " "), v.answer, v.pass ? "pass" : "fail", v.no_image + (v.pass && v.no_image === v.answer ? " (guessable)" : "")]; }));
  })();

  // ---------------------------------------------------------------- hero diagram cells and decode ticker
  (function () {
    var gA = $("gridA"), gB = $("gridB"), gpu = $("gpu");
    var seed = 7;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    for (var r = 0; r < 6; r++) for (var c = 0; c < 7; c++) {
      var v = rnd(), out = rnd() > .9;
      el("rect", { x: 20 + c * 18, y: 34 + r * 18, width: 15, height: 15, rx: 3, fill: out ? "#FFB86B" : "rgba(142,123,255," + (.25 + v * .6).toFixed(2) + ")" }, gA);
      var q = Math.floor(rnd() * 4);
      el("rect", { x: 262 + c * 18, y: 34 + r * 18, width: 15, height: 15, rx: 3, fill: "rgba(95,216,255," + (.25 + q * .22).toFixed(2) + ")" }, gB);
    }
    for (var i = 0; i < 12; i++) el("rect", { x: 262 + (i % 6) * 22, y: 252 + Math.floor(i / 6) * 26, width: 18, height: 20, rx: 4, fill: "#8E7BFF", "class": "cell", style: "animation-delay:" + (i * 0.2) + "s" }, gpu);

    var tk = $("ticker");
    var sample = (EQ.v2 && EQ.v2.sample) || "";
    var rate = v2.decode_min || 13.5;
    if (!tk || !sample) return;
    sample = sample.replace(/<\|im_end\|>/g, "").replace(/^```\w*\n?/gm, "").trim();
    var pieces = sample.match(/\s+|\w+|[^\w\s]/g) || [];
    var reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    function run() {
      var i = 0, out = "";
      tk.innerHTML = "";
      var meta = '<span class="meta">replayed at about the measured decode speed, ' + rate.toFixed(1) + " tokens/s (real output)</span>";
      if (reduced) { tk.innerHTML = sample.replace(/<\|im_end\|>/g, "").slice(0, 220) + meta; return; }
      var timer = setInterval(function () {
        if (i >= pieces.length || out.length > 330) { clearInterval(timer); setTimeout(run, 3000); return; }
        out += pieces[i++];
        tk.innerHTML = out.replace(/&/g, "&amp;").replace(/</g, "&lt;").split("\n").slice(-9).join("\n") + '<span class="caret"></span>' + meta;
      }, 1000 / rate);
    }
    run();
  })();

  // ================================================================ real tasks, long prompts, embedding check,
  // image test, illustrations. Every block is guarded so that one failure cannot stop the rest of the page.
  var reduced = !!(window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches);
  function safe(fn) { try { fn(); } catch (e) { if (window.console) console.error("EctoQuant page block failed:", e); } }
  function set(id, html) { var n = $(id); if (n) n.innerHTML = html; }
  function ci(lo, hi, n) { return "[" + f(lo, n) + ", " + f(hi, n) + "]"; }
  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;"); }
  // run(step) is called on every animation frame with the seconds elapsed while the element was on screen
  function whileVisible(node, step) {
    var on = false, last = null, clock = 0;
    function frame(ts) { if (!on) { last = null; return; } if (last !== null) clock += Math.min(0.1, (ts - last) / 1000); last = ts; step(clock); requestAnimationFrame(frame); }
    if (!("IntersectionObserver" in window)) { on = true; requestAnimationFrame(frame); return; }
    new IntersectionObserver(function (es) { es.forEach(function (e) { var was = on; on = e.isIntersecting; if (on && !was) requestAnimationFrame(frame); }); }, { threshold: 0.15 }).observe(node);
  }

  // ---------------------------------------------------------------- real tasks
  safe(function () {
    var T = EQ.tasks;
    if (!T) return;
    hbars("taskBars", T.map(function (t) {
      return { label: t.label + " (" + t.items.toLocaleString("en-US") + ")", value: t.accuracy * 100, lo: t.ci[0] * 100, hi: t.ci[1] * 100, text: f(t.accuracy * 100, 1) + "%", color: C.v2 };
    }), { min: 0, max: 100, left: 170, rowH: 36 });
    set("taskCap", "Number of items in brackets. GSM8K and HumanEval answers were written out in speed mode. The two multiple-choice sets are scored on the single answer letter.");
    table("taskTable", [{ t: "task" }, { t: "what it asks" }, { t: "items", num: 1 }, { t: "correct", num: 1 }, { t: "95% interval", num: 1 }, { t: "cut off at the token limit", num: 1 }, { t: "decode tok/s", num: 1 }, { t: "draft guesses right", num: 1 }],
      T.map(function (t) {
        return [t.label, t.what, t.items.toLocaleString("en-US"), f(t.accuracy * 100, 1) + "%", f(t.ci[0] * 100, 1) + " to " + f(t.ci[1] * 100, 1) + "%",
                t.truncated === null ? "one letter" : f(t.truncated * 100, 1) + "%", t.tok_s === null ? "not timed" : f(t.tok_s, 1), t.acceptance === null ? "not used" : f(t.acceptance * 100, 1) + "%"];
      }));
    var by = {};
    T.forEach(function (t) { by[t.key] = t; });
    var g = by.global_mmlu && by.global_mmlu.by_group, names = { de: "German", es: "Spanish", zh: "Chinese", ja: "Japanese", ar: "Arabic" };
    if (g) hbars("langBars", Object.keys(names).filter(function (k) { return g[k] !== undefined; }).map(function (k) {
      return { label: names[k], value: g[k] * 100, text: f(g[k] * 100, 1) + "%", color: C.mlx };
    }), { min: 0, max: 100, left: 110, rowH: 32 });
    var gs = by.gsm8k;
    set("taskNote", "How to read this: these are the scores of this one file under these settings, not a comparison. The other runners were not run on these tasks." +
      (gs && gs.truncated ? " GSM8K answers were limited to 512 tokens and " + f(gs.truncated * 100, 1) + "% of them hit the limit before finishing, so its score is a lower bound." : "") +
      " The multiple-choice sets are answered with a single letter and no reasoning, which is the hardest way to take them.");
    set("holdTasks", "Real tasks: " + ["humaneval", "gsm8k", "global_mmlu", "mmlu_pro"].filter(function (k) { return by[k]; }).map(function (k) {
      return by[k].label + " " + f(by[k].accuracy * 100, 1) + "%" + (k === "gsm8k" && by[k].truncated ? " (a lower bound)" : "");
    }).join(", ") + ".");
  });

  // ---------------------------------------------------------------- long prompts
  safe(function () {
    var Lc = EQ.longctx;
    if (!Lc || !Lc.exact) return;
    var ex = Lc.exact, fa = Lc.fast || [], ll = Lc.llama || [], last = ex[ex.length - 1];
    function at(rows, n) { for (var i = 0; i < rows.length; i++) if (rows[i].n === n) return rows[i]; return null; }
    var found = ex.reduce(function (a, r) { return a + r.retrieved; }, 0), of = ex.reduce(function (a, r) { return a + r.of; }, 0);
    set("longLine", "It was found " + found + " of " + of + " times, so the model reads long prompts correctly. It reads them slowly: with " + last.n.toLocaleString("en-US") + " tokens in the prompt, the first word of the answer arrives after " + f(last.first_token_s / 60, 1) + " minutes.");
    var ratios = ex.map(function (r) { var l = at(ll, r.n); return l ? l.tok_s / r.tok_s : null; }).filter(function (x) { return x; });
    if (ratios.length) {
      var rr = f(Math.min.apply(null, ratios), 1) + " to " + f(Math.max.apply(null, ratios), 1) + " times";
      set("sumLong", rr); set("negLong", rr);
    }
    var s = $("prefillChart"), W = 640, H = 290, L = 52, R = 92, T = 16, Bm = 44, ymax = 130;
    var ns = [512, 1024, 2048, 4096, 8192, 16384];
    function X(n) { return L + (Math.log(n) / Math.LN2 - 9) / 5 * (W - L - R); }
    function Y(v) { return T + (ymax - v) / ymax * (H - T - Bm); }
    var ax = el("g", { "class": "axis" }, s);
    ns.forEach(function (n) { el("line", { x1: X(n), x2: X(n), y1: T, y2: H - Bm, "class": "grid-line" }, ax); txt(ax, X(n), H - Bm + 18, n.toLocaleString("en-US"), null, "middle"); });
    for (var gy = 0; gy <= ymax; gy += 20) { el("line", { x1: L, x2: W - R, y1: Y(gy), y2: Y(gy), "class": "grid-line" }, ax); txt(ax, L - 8, Y(gy) + 4, gy, null, "end"); }
    txt(ax, (L + W - R) / 2, H - 6, "prompt length in tokens", null, "middle");
    var series = [{ rows: ll, color: C.q4k, name: "llama.cpp Q4_K_XL" }, { rows: fa, color: "#6BF2B2", name: "EctoQuant, fast path" }, { rows: ex, color: C.v2, name: "EctoQuant, exact" }];
    series.forEach(function (S, k) {
      if (!S.rows.length) return;
      el("path", { d: S.rows.map(function (r, i) { return (i ? "L" : "M") + X(r.n).toFixed(1) + " " + Y(r.tok_s).toFixed(1); }).join(" "), stroke: S.color, pathLength: 1, "class": "line-path", style: "transition-delay:" + (k * 250) + "ms" }, s);
      S.rows.forEach(function (r, i) {
        var c = el("circle", { cx: X(r.n), cy: Y(r.tok_s), r: 5, fill: S.color, "class": "dot", style: "transition-delay:" + (k * 250 + i * 150) + "ms" }, s);
        el("title", {}, c).textContent = S.name + ", " + r.n.toLocaleString("en-US") + " tokens: " + f(r.tok_s, 1) + " tokens/s";
      });
      var e = S.rows[S.rows.length - 1];
      txt(s, X(e.n) + 10, Y(e.tok_s) + (k === 1 ? -6 : (k === 2 ? 14 : 4)), f(e.tok_s, 0) + " tok/s", "val");
    });
    set("prefillLegend", series.filter(function (S) { return S.rows.length; }).map(function (S) { return '<span class="lg"><i style="background:' + S.color + '"></i>' + S.name + "</span>"; }).join(""));
    set("prefillCap", "EctoQuant: median of 5 prompts per length. llama.cpp: " + (ll.length && ll[0].samples === 1 ? "one run" : "runs") + " per length of its own benchmark tool, on its Q4_K_XL file, which is larger than EctoQuant's. The horizontal axis doubles at every step.");
    table("prefillTable", [{ t: "prompt tokens", num: 1 }, { t: "EctoQuant exact, tok/s", num: 1 }, { t: "wait for the first word", num: 1 }, { t: "EctoQuant fast path, tok/s", num: 1 }, { t: "llama.cpp Q4_K_XL, tok/s", num: 1 }, { t: "llama.cpp is faster by", num: 1 }, { t: "passkey found" }],
      ex.map(function (r) {
        var q = at(fa, r.n), l = at(ll, r.n);
        return [r.n.toLocaleString("en-US"), f(r.tok_s, 1), r.first_token_s < 120 ? f(r.first_token_s, 0) + " s" : f(r.first_token_s / 60, 1) + " min", q ? f(q.tok_s, 1) : "not run", l ? f(l.tok_s, 1) : "not run", l ? f(l.tok_s / r.tok_s, 1) + "x" : "not run", r.retrieved + " of " + r.of];
      }));
  });

  // ---------------------------------------------------------------- 4-bit embedding check
  safe(function () {
    var E = EQ.embed4;
    if (!E) return;
    function p2(r) { return pct(r - 1, 2); }
    set("embLine", "The table that turns tokens into vectors is stored in 8 bits. Storing it in 4 bits (in groups of 64) would free " + f(E.saves_gib, 2) + " GiB. Measured cost: WikiText perplexity " + p2(E.wiki_ratio) + " [" + p2(E.wiki_ci[0]) + ", " + p2(E.wiki_ci[1]) + "], Python code perplexity " + p2(E.code_ratio) + " [" + p2(E.code_ci[0]) + ", " + p2(E.code_ci[1]) + "]." +
      (E.code_ratio_g128 ? " With groups of 128 the code cost rises to " + p2(E.code_ratio_g128) + ", above the limit set before the test, so that variant is out." : "") +
      (E.rawtext_ratio ? " On plain text in five non-English languages (" + E.rawtext_tokens.toLocaleString("en-US") + " tokens) the likelihood ratio is " + f(E.rawtext_ratio, 4) + " " + ci(E.rawtext_ci[0], E.rawtext_ci[1], 4) + ", no change." : ""));
    if (!E.tasks || !E.tasks.length) return;
    hbars("embBars", E.tasks.map(function (t) {
      var d = (t.other - t.base) * 100;
      return { label: t.label + " (" + t.gained + " gained, " + t.lost + " lost)", value: d, base: 0, lo: t.diff_ci[0] * 100, hi: t.diff_ci[1] * 100, text: (d > 0 ? "+" : "") + f(d, 1) + " pt", color: C.v2 };
    }), { min: -4, max: 4, zero: 0, left: 250, rowH: 36 });
    var allZero = E.tasks.every(function (t) { return t.diff_ci[0] <= 0 && t.diff_ci[1] >= 0; });
    set("embCap", (allZero ? "No task moved beyond noise: every interval includes zero." : "At least one task moved beyond noise; see the intervals.") + " Only the cost side is measured so far. What the freed space would buy (4 bits instead of 3 for the attention weights) is not measured yet, so the file ships with its 8-bit table.");
  });

  // ---------------------------------------------------------------- butterfly illustration (made-up values, real formula)
  safe(function () {
    var s = $("bfly");
    if (!s) return;
    var n = 8, strides = [2, 1], rowH = 26, top = 30, cx = [78, 320, 562], unit = 92, half = 60;
    var x0 = [0.9, -0.35, 0.6, 0.15, -0.7, 0.45, -0.2, 0.55];
    var nrm = Math.sqrt(x0.reduce(function (a, v) { return a + v * v; }, 0));
    x0 = x0.map(function (v) { return v / nrm; });
    var base = [[0.25, -0.4, 0.15, 0.5], [-0.3, 0.2, 0.45, -0.15]], delta = [[0.75, 0.4, -0.65, -0.55], [0.6, -0.7, -0.45, 0.8]];
    function y(i) { return top + i * rowH + rowH / 2; }
    function pairs(t) { var out = []; for (var g = 0; g < n / (2 * t); g++) for (var u = 0; u < t; u++) out.push([g * 2 * t + u, g * 2 * t + t + u]); return out; }
    ["input", "after stage 1", "output"].forEach(function (t, k) { txt(s, cx[k], 16, t, "chart-label", "middle"); });
    ["stage 1: pairs two apart", "stage 2: neighbours"].forEach(function (t, k) { txt(s, (cx[k] + cx[k + 1]) / 2, top + n * rowH + 18, t, "chart-label", "middle"); });
    var bars = [], wires = [], dials = [];
    for (var k = 0; k < 3; k++) {
      el("line", { x1: cx[k], x2: cx[k], y1: top, y2: top + n * rowH, stroke: "rgba(255,255,255,.18)" }, s);
      bars.push([]);
      for (var i = 0; i < n; i++) bars[k].push(el("rect", { x: cx[k], y: y(i) - 6, width: 0, height: 12, rx: 3, fill: "#5FD8FF" }, s));
    }
    strides.forEach(function (t, k) {
      var xs = cx[k] + half, xe = cx[k + 1] - half, mid = (xs + xe) / 2;
      wires.push([]); dials.push([]);
      pairs(t).forEach(function (p, q) {
        var i = p[0], j = p[1], w = {};
        w.s1 = el("line", { x1: xs, y1: y(i), x2: xe, y2: y(i), stroke: "#8FA8BA", "stroke-width": 1.4 }, s);
        w.s2 = el("line", { x1: xs, y1: y(j), x2: xe, y2: y(j), stroke: "#8FA8BA", "stroke-width": 1.4 }, s);
        w.c1 = el("line", { x1: xs, y1: y(i), x2: xe, y2: y(j), stroke: "#5FD8FF", "stroke-width": 1.8 }, s);
        w.c2 = el("line", { x1: xs, y1: y(j), x2: xe, y2: y(i), stroke: "#5FD8FF", "stroke-width": 1.8 }, s);
        wires[k].push(w);
      });
      pairs(t).forEach(function (p, q) {
        var dx = t > 1 ? (q % 2 ? 22 : -22) : 0, g = el("g", { transform: "translate(" + (mid + dx) + "," + ((y(p[0]) + y(p[1])) / 2) + ")" }, s);
        el("circle", { r: 10, fill: "#0B1E33", stroke: "rgba(95,216,255,.55)", "stroke-width": 1.2 }, g);
        dials[k].push(el("line", { x1: 0, y1: 0, x2: 0, y2: -8, stroke: "#FFB86B", "stroke-width": 2, "stroke-linecap": "round" }, g));
      });
    });
    var shown = -1;
    function draw(m) {
      if (Math.abs(m - shown) < 0.002) return;
      shown = m;
      var cols = [x0.slice()], x = x0.slice();
      strides.forEach(function (t, k) {
        pairs(t).forEach(function (p, q) {
          var th = base[k][q] + m * delta[k][q], c = Math.cos(th), sn = Math.sin(th), a = x[p[0]], b = x[p[1]];
          x[p[0]] = c * a - sn * b; x[p[1]] = sn * a + c * b;
          var w = wires[k][q], oc = (0.12 + 0.88 * Math.abs(sn)).toFixed(2), os = (0.12 + 0.6 * Math.abs(c)).toFixed(2);
          w.c1.setAttribute("opacity", oc); w.c2.setAttribute("opacity", oc); w.s1.setAttribute("opacity", os); w.s2.setAttribute("opacity", os);
          dials[k][q].setAttribute("transform", "rotate(" + (th * 180 / Math.PI).toFixed(1) + ")");
        });
        cols.push(x.slice());
      });
      cols.forEach(function (col, k) {
        col.forEach(function (v, i) {
          var w = Math.abs(v) * unit, r = bars[k][i];
          r.setAttribute("x", (v >= 0 ? cx[k] : cx[k] - w).toFixed(1)); r.setAttribute("width", w.toFixed(1)); r.setAttribute("fill", v >= 0 ? "#5FD8FF" : "#8E7BFF");
        });
      });
      function len(col) { return Math.sqrt(col.reduce(function (a, v) { return a + v * v; }, 0)).toFixed(3); }
      set("bflyNorm", "length of the vector: " + len(cols[0]) + " going in, " + len(cols[2]) + " coming out");
      var cart = m >= 0.5;
      $("chipBase").classList.toggle("on", !cart); $("chipCart").classList.toggle("on", cart);
    }
    if (reduced) { draw(1); return; }
    draw(0);
    function ease(u) { return u < 0 ? 0 : (u > 1 ? 1 : u * u * (3 - 2 * u)); }
    whileVisible($("bflyFig"), function (t) {
      var u = t % 8;
      draw(u < 2 ? 0 : (u < 3.4 ? ease((u - 2) / 1.4) : (u < 6 ? 1 : (u < 7.4 ? 1 - ease((u - 6) / 1.4) : 0))));
    });
  });

  // ---------------------------------------------------------------- plain mode against speed mode (replay of real output)
  safe(function () {
    var M = EQ.mtp, sample = (EQ.v2 && EQ.v2.sample) || "";
    if (!M || !M.general) return;
    var G = M.general, Cg = M.cartridge;
    set("sumMtp", f(G.speedup, 2) + "x to " + f(Cg.speedup, 2) + "x");
    var tk = (EQ.tasks || []).filter(function (t) { return t.tok_s; });
    if (tk.length) set("mtpTasks", "On the real task sets the head was right more often than on the everyday prompts: " + tk.map(function (t) { return t.label + " ran at " + f(t.tok_s, 1) + " tokens/s with " + f(t.acceptance * 100, 1) + "% of guesses right"; }).join(", and ") + ". Step-by-step maths and code are probably easier to guess than open conversation.");
    if (mlx.decode_min && iq4.decode_min) set("plainRef", "In plain mode, in a single run on 2026-12-02 on this Mac, mlx-lm 4-bit decoded " + f((mlx.decode_min + mlx.decode_max) / 2, 1) + " and llama.cpp IQ4_XS " + f((iq4.decode_min + iq4.decode_max) / 2, 1) + " tokens/s.");
    set("racePlainRate", f(G.plain, 1) + " tokens/s"); set("raceMtpRate", f(G.mtp, 1) + " tokens/s");
    sample = sample.replace(/<\|im_end\|>/g, "").replace(/^```\w*\n?/gm, "").trim();
    var pieces = (sample.match(/\s+|\w+|[^\w\s]/g) || []).slice(0, 110);
    if (!pieces.length) return;
    // which pieces count as confirmed guesses: each step gives the main model's token, then with the measured
    // acceptance rate one more token from the draft head
    var seed = 20261205, draft = [], i = 0;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    while (i < pieces.length) { draft[i++] = false; if (i < pieces.length && rnd() < G.acceptance) draft[i++] = true; }
    function html(k, mark) { var h = ""; for (var j = 0; j < k; j++) h += mark && draft[j] ? '<span class="dr">' + esc(pieces[j]) + "</span>" : esc(pieces[j]); return h; }
    var N = pieces.length, tPlain = N / G.plain, tMtp = N / G.mtp, shownP = -1, shownM = -1;
    set("raceCap", "Illustration: the same real answer replayed at the two measured median speeds. Word pieces stand in for tokens. Green pieces were guessed by the draft head and confirmed by the main model in the same step; which pieces are green is random here, at the measured rate of " + f(G.acceptance * 100, 1) + "% right guesses. The text of both lanes is identical, as in the real runs.");
    function draw(t) {
      var kp = Math.min(N, Math.floor(t * G.plain)), km = Math.min(N, Math.floor(t * G.mtp));
      if (km < N && draft[km]) km++;
      if (kp !== shownP) { shownP = kp; $("racePlain").innerHTML = html(kp, false) + (kp < N ? '<span class="caret"></span>' : ""); $("racePlainBar").style.width = (100 * kp / N).toFixed(1) + "%"; if (kp === N) set("racePlainRate", f(G.plain, 1) + " tokens/s, done after " + f(tPlain, 1) + " s"); }
      if (km !== shownM) { shownM = km; $("raceMtp").innerHTML = html(km, true) + (km < N ? '<span class="caret"></span>' : ""); $("raceMtpBar").style.width = (100 * km / N).toFixed(1) + "%"; if (km === N) set("raceMtpRate", f(G.mtp, 1) + " tokens/s, done after " + f(tMtp, 1) + " s"); }
    }
    if (reduced) { draw(tPlain + 1); return; }
    var cycle = tPlain + 4;
    whileVisible($("raceFig"), function (t) {
      var u = t % cycle;
      if (u < 0.05 && shownP === N) { set("racePlainRate", f(G.plain, 1) + " tokens/s"); set("raceMtpRate", f(G.mtp, 1) + " tokens/s"); }
      draw(u);
    });
  });

  // ---------------------------------------------------------------- count-up for the big numbers (ends on the exact text)
  safe(function () {
    if (reduced || !("IntersectionObserver" in window)) return;
    var num = /\d[\d,]*(?:\.\d+)?/g;
    function countUp(node) {
      var fin = node.textContent, t0 = null;
      if (!/\d/.test(fin)) return;
      function frame(ts) {
        if (t0 === null) t0 = ts;
        var p = Math.min(1, (ts - t0) / 1200), e = 1 - Math.pow(1 - p, 3);
        if (p >= 1) { node.textContent = fin; return; }
        node.textContent = fin.replace(num, function (m) {
          var raw = m.replace(/,/g, ""), dec = (raw.split(".")[1] || "").length, v = (parseFloat(raw) * e).toFixed(dec);
          return m.indexOf(",") >= 0 ? Number(v).toLocaleString("en-US", { minimumFractionDigits: dec, maximumFractionDigits: dec }) : v;
        });
        requestAnimationFrame(frame);
      }
      requestAnimationFrame(frame);
    }
    var cio = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { countUp(e.target); cio.unobserve(e.target); } }); }, { threshold: 0.6 });
    document.querySelectorAll(".fact strong").forEach(function (n) { cio.observe(n); });
  });

  // ---------------------------------------------------------------- panels and fact cards slide in; scroll progress bar
  safe(function () {
    var pr = $("progress");
    if (pr) {
      var prog = function () { var h = document.documentElement.scrollHeight - window.innerHeight; pr.style.transform = "scaleX(" + (h > 0 ? Math.min(1, window.scrollY / h) : 0).toFixed(4) + ")"; };
      addEventListener("scroll", prog, { passive: true }); addEventListener("resize", prog); prog();
    }
    if (reduced || !("IntersectionObserver" in window)) return;
    var pio = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.remove("pre"); pio.unobserve(e.target); } }); }, { threshold: 0, rootMargin: "0px 0px -8% 0px" });
    document.querySelectorAll(".panel, .grid-facts .fact").forEach(function (p, i) {
      if (p.getBoundingClientRect().top < window.innerHeight * 0.92) return;
      if (p.classList.contains("fact")) p.style.transitionDelay = (i % 4) * 90 + "ms";
      p.classList.add("pre"); pio.observe(p);
    });
  });
  // ---------------------------------------------------------------- copy buttons
  document.querySelectorAll("pre.cmd .copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var t = b.parentNode.innerText.replace(/^Copy\s*/, "");
      navigator.clipboard && navigator.clipboard.writeText(t).then(function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); });
    });
  });


  // ---------------------------------------------------------------- walkthrough: real numbers, 16 weights
  (function () {
    var svg = $("walkSvg"), cap = $("walkCap");
    if (!svg) return;
    var N = 16, NS = "http://www.w3.org/2000/svg";
    function rnd(seed) { return function () { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; }; }
    var r = rnd(7), w = [], x = [], sg = [];
    for (var i = 0; i < N; i++) { w.push((r() - 0.5) * 0.6); x.push((r() - 0.5) * 2); sg.push(r() < 0.5 ? -1 : 1); }
    w[5] = 3.2; // the outlier
    function had(v) { // signs, then a normalised fast Walsh-Hadamard transform: an exact rotation
      var a = v.map(function (t, k) { return t * sg[k]; });
      for (var h = 1; h < N; h *= 2) for (var s0 = 0; s0 < N; s0 += 2 * h) for (var k = s0; k < s0 + h; k++) { var p = a[k], q = a[k + h]; a[k] = p + q; a[k + h] = p - q; }
      return a.map(function (t) { return t / 4; });
    }
    function quant(v) { var m = Math.max.apply(null, v.map(Math.abs)), s = m / 7; return { s: s, q: v.map(function (t) { return Math.max(-8, Math.min(7, Math.round(t / s))) * s; }) }; }
    function relerr(a, b) { var n = 0, d = 0; a.forEach(function (t, k) { n += (t - b[k]) * (t - b[k]); d += t * t; }); return Math.sqrt(n / d); }
    function dot(a, b) { var t = 0; a.forEach(function (u, k) { t += u * b[k]; }); return t; }
    function turn(v, th) { var o = v.slice(); for (var k = 0; k < N; k += 2) { var c = Math.cos(th[k >> 1]), s = Math.sin(th[k >> 1]); o[k] = c * v[k] - s * v[k + 1]; o[k + 1] = s * v[k] + c * v[k + 1]; } return o; }
    var wr = had(w), Q = quant(wr), Qd = quant(w), xr = had(x);
    var eRot = relerr(wr, Q.q), eDir = relerr(w, Qd.q);
    var yTrue = dot(w, x), yQ = dot(Q.q, xr);
    var th = []; for (var k = 0; k < N / 2; k++) th.push((r() - 0.5) * 0.5);
    var xc = turn(xr, th), yC = dot(Q.q, xc);
    var f3 = function (v) { return v.toFixed(3); };
    var stages = [
      { t: "Weights", bars: w, x: null, cap: "One row of 16 weights from a layer. One weight is much larger than the rest. That outlier is what makes plain 4-bit rounding lose quality." },
      { t: "1 Rotate", bars: wr, x: null, cap: "Random signs and a Hadamard transform rotate the row. Nothing is lost (a rotation can be undone exactly), but the outlier is now spread across all 16 values: the largest is " + f3(Math.max.apply(null, wr.map(Math.abs))) + " instead of " + f3(3.2) + "." },
      { t: "2 Round", bars: Q.q, x: null, grid: Q.s, cap: "Each value is rounded to one of 16 levels (4 bits) with one scale per group. Error here: " + (eRot * 100).toFixed(1) + "%. Rounding the original row the same way would cost " + (eDir * 100).toFixed(1) + "%, because the outlier stretches the scale." },
      { t: "3 Run", bars: Q.q, x: xr, cap: "On the GPU the input is rotated the same way, then one kernel reads the 4-bit codes and multiplies. The two rotations cancel, so the result is the original product up to the rounding: " + f3(yQ) + " against the exact " + f3(yTrue) + "." },
      { t: "4 Adapt", bars: Q.q, x: xc, cap: "A cartridge only changes small rotation angles applied to the input. Same 4-bit weights, same work per token, a different answer: " + f3(yC) + ". That is how a 340 KiB file can teach a skill." }
    ];
    var W = 640, H = 300, L = 30, top = 30, mid = 150, scale = 34, bw = (W - 2 * L) / N;
    function mk(tag, at, par) { var e = document.createElementNS(NS, tag); for (var k in at) e.setAttribute(k, at[k]); (par || svg).appendChild(e); return e; }
    mk("line", { x1: L, x2: W - L, y1: mid, y2: mid, stroke: "rgba(255,255,255,.25)" });
    var grid = mk("g", {}), title = mk("text", { x: L, y: 20, fill: "#C9DAE6", "font-size": 14, "font-weight": 600 });
    var wb = [], xb = [];
    for (var i2 = 0; i2 < N; i2++) {
      wb.push(mk("rect", { x: L + i2 * bw + 3, width: bw - 6, rx: 3, fill: "#5FD8FF" }));
      xb.push(mk("rect", { x: L + i2 * bw + bw / 2 - 3, width: 6, rx: 2, fill: "#FFB86B", opacity: 0 }));
    }
    var xl = mk("text", { x: W - L, y: H - 8, fill: "#FFB86B", "font-size": 12, "text-anchor": "end", opacity: 0 }); xl.textContent = "input, rotated";
    var cur = w.slice(), curx = new Array(N).fill(0), xo = 0, st = 0, playing = !matchMedia("(prefers-reduced-motion: reduce)").matches, timer = null;
    function draw(b, xv, xop) {
      b.forEach(function (v, k) { var h = Math.abs(v) * scale; wb[k].setAttribute("y", v >= 0 ? mid - h : mid); wb[k].setAttribute("height", Math.max(h, 1)); wb[k].setAttribute("fill", k === 5 && st === 0 ? "#FF7A7A" : "#5FD8FF"); });
      xv.forEach(function (v, k) { var h = Math.abs(v) * 18; xb[k].setAttribute("y", v >= 0 ? H - 40 - h : H - 40); xb[k].setAttribute("height", Math.max(h, 1)); xb[k].setAttribute("opacity", xop); });
      xl.setAttribute("opacity", xop);
    }
    function go(n) {
      st = n; var S = stages[n], from = cur.slice(), fx = curx.slice(), fo = xo, to = S.bars, tx = S.x || new Array(N).fill(0), toO = S.x ? 1 : 0, t0 = performance.now(), D = playing ? 900 : 1;
      title.textContent = S.t; cap.textContent = S.cap;
      while (grid.firstChild) grid.removeChild(grid.firstChild);
      if (S.grid) for (var lv = -8; lv <= 7; lv++) mk("line", { x1: L, x2: W - L, y1: mid - lv * S.grid * scale, y2: mid - lv * S.grid * scale, stroke: "rgba(95,216,255,.12)" }, grid);
      Array.prototype.forEach.call($("walkDots").children, function (b, k) { b.classList.toggle("on", k === n); b.setAttribute("aria-pressed", k === n ? "true" : "false"); });
      (function frame(now) {
        var u = Math.min(1, (now - t0) / D), e = u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
        cur = from.map(function (v, k) { return v + (to[k] - v) * e; }); curx = fx.map(function (v, k) { return v + (tx[k] - v) * e; }); xo = fo + (toO - fo) * e;
        draw(cur, curx, xo);
        if (u < 1) requestAnimationFrame(frame);
      })(t0);
    }
    stages.forEach(function (S, k) { var b = document.createElement("button"); b.type = "button"; b.textContent = S.t; b.addEventListener("click", function () { setPlay(false); go(k); }); $("walkDots").appendChild(b); });
    function tick() { go((st + 1) % stages.length); }
    function setPlay(p) { playing = p; $("walkPlay").textContent = p ? "Pause" : "Play"; $("walkPlay").setAttribute("aria-pressed", p ? "true" : "false"); clearInterval(timer); if (p) timer = setInterval(tick, 5200); }
    $("walkPlay").addEventListener("click", function () { setPlay(!playing); if (playing) tick(); });
    go(0);
    if (playing) {
      if ("IntersectionObserver" in window) { var io2 = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { setPlay(true); io2.disconnect(); } }); }, { threshold: 0.3 }); io2.observe(svg); }
      else setPlay(true);
    } else setPlay(false);
  })();

  // ---------------------------------------------------------------- reveal charts on scroll
  var figs = document.querySelectorAll(".reveal");
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.remove("reveal"); io.unobserve(e.target); } }); }, { threshold: 0.25 });
    figs.forEach(function (x) { io.observe(x); });
  } else figs.forEach(function (x) { x.classList.remove("reveal"); });

  // ---------------------------------------------------------------- jump nav scroll spy, top bar, mobile menu (same as the SCT page)
  var jl = document.querySelectorAll("#jump a"), targets = [];
  jl.forEach(function (a) { var t = document.getElementById(a.getAttribute("href").slice(1)); if (t) targets.push(t); });
  function spy() {
    var y = window.innerHeight * 0.3, cur = null;
    targets.forEach(function (t) { if (t.getBoundingClientRect().top <= y) cur = t; });
    jl.forEach(function (a) {
      var on = cur && a.getAttribute("href") === "#" + cur.id;
      a.classList.toggle("on", !!on);
      if (on) { var box = a.parentNode, l = a.offsetLeft - box.clientWidth / 2 + a.clientWidth / 2; if (Math.abs(box.scrollLeft - l) > 40) box.scrollTo({ left: l, behavior: "smooth" }); }
    });
  }
  var tb = document.querySelector(".topnav");
  if (tb) { var onS = function () { tb.classList.toggle("scrolled", window.scrollY > 30); }; addEventListener("scroll", onS, { passive: true }); onS(); }
  var nt = $("navToggle"), nm = $("navMenu");
  if (nt && nm) {
    var setMenu = function (open) { nm.hidden = !open; nt.setAttribute("aria-expanded", open ? "true" : "false"); };
    nt.addEventListener("click", function () { setMenu(nm.hidden); });
    nm.addEventListener("click", function (e) { if (e.target.closest("a")) setMenu(false); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !nm.hidden) setMenu(false); });
  }
  addEventListener("scroll", spy, { passive: true }); spy();
})();

// Overview hero: one Nocturne player with Base and Plate. Switching keeps the playback position.
(function () {
  "use strict";
  var box = document.getElementById("heroAudio");
  if (!box) return;
  var audio = box.querySelector("audio");
  var buttons = Array.prototype.slice.call(box.querySelectorAll("button[data-arm]"));
  buttons.forEach(function (b) {
    b.addEventListener("click", function () {
      if (b.getAttribute("aria-pressed") === "true") return;
      var t = audio.currentTime || 0, playing = !audio.paused;
      buttons.forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
      audio.src = "assets/audio/nocturne-" + b.getAttribute("data-arm") + ".mp3";
      audio.load();
      audio.addEventListener("loadedmetadata", function once() {
        audio.removeEventListener("loadedmetadata", once);
        if (t > 0 && t < audio.duration) audio.currentTime = t;
        if (playing) { var pr = audio.play(); if (pr && pr.catch) pr.catch(function () {}); }
      });
    });
  });
})();

// Links to a section inside a folded group open the group first, then scroll to the section.
(function () {
  "use strict";
  function reveal(id, smooth) {
    var t = id && document.getElementById(id);
    if (!t) return false;
    for (var d = t.closest("details"); d; d = d.parentElement && d.parentElement.closest("details")) d.open = true;
    t.scrollIntoView({ behavior: smooth ? "smooth" : "auto", block: "start" });
    return true;
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest('a[href^="#"]');
    if (!a) return;
    var id = decodeURIComponent(a.getAttribute("href").slice(1));
    if (!id || !document.getElementById(id)) return;
    e.preventDefault();
    if (location.hash !== "#" + id) history.pushState(null, "", "#" + id);
    reveal(id, true);
  });
  addEventListener("hashchange", function () { reveal(decodeURIComponent(location.hash.slice(1)), true); });
  if (location.hash) requestAnimationFrame(function () { reveal(decodeURIComponent(location.hash.slice(1)), false); });
})();
