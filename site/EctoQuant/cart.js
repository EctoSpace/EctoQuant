// Cartridges page: A/B/C listening blocks. Each clip has one <audio>; Base, LoRA and Plate switch its source and
// keep the playback position. Files: assets/audio/<clip>-<arm>.mp3 (for example assets/audio/nocturne-plate.mp3).
(function () {
  "use strict";
  var ARMS = ["base", "lora", "plate"];
  var NAMES = { base: "Base", lora: "LoRA", plate: "Plate" };
  var box = document.getElementById("players");
  if (!box) return;
  var players = Array.prototype.slice.call(box.querySelectorAll(".player"));
  var ready = 0, checked = 0, total = players.length * ARMS.length;

  function src(clip, arm) { return "assets/audio/" + clip + "-" + arm + ".mp3"; }

  function finish() {
    if (checked < total) return;
    if (ready === 0) {
      box.classList.add("empty");
      players.forEach(function (p) { p.querySelector(".pstate").textContent = "Recordings are not in this copy of the page yet."; });
    }
  }

  players.forEach(function (p) {
    var clip = p.getAttribute("data-clip");
    var audio = p.querySelector("audio");
    var state = p.querySelector(".pstate");
    var buttons = Array.prototype.slice.call(p.querySelectorAll("button[data-arm]"));
    var current = "", have = {}, seen = 0;

    function select(arm, autoplay) {
      var t = audio.currentTime || 0;
      var wasPlaying = !audio.paused;
      current = arm;
      buttons.forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-arm") === arm ? "true" : "false"); });
      audio.src = src(clip, arm);
      audio.load();
      audio.addEventListener("loadedmetadata", function once() {
        audio.removeEventListener("loadedmetadata", once);
        if (t > 0 && t < audio.duration) audio.currentTime = t;
        if (wasPlaying || autoplay) { var pr = audio.play(); if (pr && pr.catch) pr.catch(function () {}); }
      });
      state.textContent = "Selected: " + NAMES[arm];
    }

    buttons.forEach(function (b) {
      b.setAttribute("aria-pressed", "false");
      b.disabled = true;
      b.addEventListener("click", function () { if (b.getAttribute("data-arm") !== current) select(b.getAttribute("data-arm"), false); });
    });

    // Probe each file once (metadata only) and enable the buttons whose file exists.
    ARMS.forEach(function (arm) {
      var probe = new Audio();
      probe.preload = "metadata";
      var done = false;
      function settle(ok) {
        if (done) return;
        done = true;
        checked++;
        var b = p.querySelector('button[data-arm="' + arm + '"]');
        seen++;
        if (ok) {
          ready++;
          have[arm] = true;
          b.disabled = false;
        } else {
          b.title = NAMES[arm] + " recording not available";
        }
        probe.removeAttribute("src");
        if (seen === ARMS.length) {
          var first = ARMS.filter(function (x) { return have[x]; })[0];
          if (first) select(first, false);
        }
        finish();
      }
      probe.addEventListener("loadedmetadata", function () { settle(true); });
      probe.addEventListener("error", function () { settle(false); });
      probe.src = src(clip, arm);
    });

    audio.addEventListener("error", function () { if (current) state.textContent = NAMES[current] + " recording could not be played."; });
  });
})();

// Shared page behaviour for this page (same as page.js on the overview): mobile menu, top bar, progress bar, copy.
(function () {
  "use strict";
  function $(id) { return document.getElementById(id); }
  var pr = $("progress");
  if (pr) {
    var prog = function () { var h = document.documentElement.scrollHeight - window.innerHeight; pr.style.transform = "scaleX(" + (h > 0 ? Math.min(1, window.scrollY / h) : 0).toFixed(4) + ")"; };
    addEventListener("scroll", prog, { passive: true }); addEventListener("resize", prog); prog();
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
  document.querySelectorAll("pre.cmd .copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var t = b.parentNode.innerText.replace(/^Copy\s*/, "");
      navigator.clipboard && navigator.clipboard.writeText(t).then(function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); });
    });
  });
})();

// LoRA against cartridge: signal dots on both paths, the butterfly turn, the signal-length dial and the size bars.
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  function $(id) { return document.getElementById(id); }
  var svgL = $("vsLora"), svgC = $("vsCart");
  if (!svgL || !svgC) return;
  var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function dots(group, n, cls) {
    var out = [];
    for (var i = 0; i < n; i++) out.push(el("circle", { r: 4, "class": cls }, group));
    return out;
  }
  function place(path, list, phase, colorAt) {
    var L = path.getTotalLength();
    list.forEach(function (d, i) {
      var u = (phase + i / list.length) % 1, p = path.getPointAtLength(u * L);
      d.setAttribute("cx", p.x.toFixed(1)); d.setAttribute("cy", p.y.toFixed(1));
      if (colorAt) d.setAttribute("class", colorAt(p.x));
    });
  }
  var mainL = $("pLoraMain"), sideL = $("pLoraSide"), mainC = $("pCartMain");
  var dL = dots($("dLora"), 5, "dot-a"), dS = dots($("dLora"), 4, "dot-b"), dC = dots($("dCart"), 5, "dot-a");

  // Butterfly inside the turn block: two pairs of lanes, mixed by an angle.
  var bf = $("bfly"), lanes = [42, 56, 72, 86], x0 = 76, x1 = 132, lines = [];
  [[0, 1], [2, 3]].forEach(function (pr) {
    var a = lanes[pr[0]], b = lanes[pr[1]];
    lines.push({ s: true, e: el("path", { "class": "bf", d: "M" + x0 + " " + a + " H" + x1 }, bf) });
    lines.push({ s: true, e: el("path", { "class": "bf", d: "M" + x0 + " " + b + " H" + x1 }, bf) });
    lines.push({ s: false, e: el("path", { "class": "bf", d: "M" + x0 + " " + a + " L" + x1 + " " + b }, bf) });
    lines.push({ s: false, e: el("path", { "class": "bf", d: "M" + x0 + " " + b + " L" + x1 + " " + a }, bf) });
  });
  lanes.forEach(function (y) { el("circle", { cx: x0, cy: y, r: 2.6, "class": "dot-c" }, bf); el("circle", { cx: x1, cy: y, r: 2.6, "class": "dot-c" }, bf); });

  // Signal-length dials.
  var CX = 86, CY = 270, R = 46, PHI = -0.75;
  function line(id, x1, y1, x2, y2) { var e = $(id); e.setAttribute("x1", x1.toFixed(1)); e.setAttribute("y1", y1.toFixed(1)); e.setAttribute("x2", x2.toFixed(1)); e.setAttribute("y2", y2.toFixed(1)); }
  var bx = CX + R * Math.cos(PHI), by = CY + R * Math.sin(PHI);
  line("lBase", CX, CY, bx, by); line("cBase", CX, CY, bx, by);

  function frame(t) {
    var s = t / 1000;
    place(mainL, dL, s / 3.2);
    place(sideL, dS, s / 3.2);
    place(mainC, dC, s / 3.2, function (x) { return x > 104 ? "dot-c" : "dot-a"; });
    var th = 0.62 * Math.sin(s * 0.9);
    lines.forEach(function (l) { l.e.style.opacity = (l.s ? Math.pow(Math.cos(th), 2) : Math.pow(Math.sin(th), 2) * 1.6 + 0.05).toFixed(3); });
    // LoRA: base plus a learned change; the result can leave the circle.
    var dx = 0.5 * R * Math.cos(s * 1.1), dy = 0.5 * R * Math.sin(s * 0.7 + 1);
    line("lDelta", bx, by, bx + dx, by + dy);
    line("lRes", CX, CY, bx + dx, by + dy);
    $("lLen").textContent = (Math.hypot(bx + dx - CX, by + dy - CY) / R).toFixed(2);
    // Cartridge: the same vector turned by the angle; it stays on the circle.
    var a = PHI + th, rx = CX + R * Math.cos(a), ry = CY + R * Math.sin(a);
    line("cRes", CX, CY, rx, ry);
    var r2 = 24, ax = CX + r2 * Math.cos(PHI), ay = CY + r2 * Math.sin(PHI), ex = CX + r2 * Math.cos(a), ey = CY + r2 * Math.sin(a);
    $("cArc").setAttribute("d", "M" + ax.toFixed(1) + " " + ay.toFixed(1) + " A" + r2 + " " + r2 + " 0 0 " + (th > 0 ? 1 : 0) + " " + ex.toFixed(1) + " " + ey.toFixed(1));
    $("cLen").textContent = (Math.hypot(rx - CX, ry - CY) / R).toFixed(2);
  }

  var sizes = $("sizes"), fig = svgL.closest(".vs") || svgL, btn = $("vsPlay");
  var playing = !reduced, visible = false, raf = 0;
  function loop(t) { frame(t); if (playing && visible) raf = requestAnimationFrame(loop); }
  function update() {
    cancelAnimationFrame(raf);
    if (playing && visible) raf = requestAnimationFrame(loop);
    if (btn) { btn.textContent = playing ? "Pause" : "Play"; btn.setAttribute("aria-pressed", playing ? "true" : "false"); }
  }
  if (btn) btn.addEventListener("click", function () { playing = !playing; update(); });
  frame(1800);
  if (!("IntersectionObserver" in window)) { visible = true; update(); if (sizes) sizes.classList.add("grow"); return; }
  new IntersectionObserver(function (es) { es.forEach(function (e) { visible = e.isIntersecting; update(); }); }, { threshold: 0.05 }).observe(fig);
  if (sizes) {
    if (reduced) sizes.classList.add("grow");
    else {
      var so = new IntersectionObserver(function (es) { es.forEach(function (e) { if (e.isIntersecting) { sizes.classList.add("grow"); so.disconnect(); } }); }, { threshold: 0.4 });
      so.observe(sizes);
    }
  }
  update();
})();
