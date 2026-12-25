// Interactive figures: systems widgets. Registered with the core in notebook-widgets.js.
// float-bits, number-line, loss-scaling, roofline, parallelism, flash-tiling,
// ring-allreduce, dp-step, batching, logsumexp, data-movement
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var svgEl = H.svgEl,
    htmlEl = H.htmlEl,
    text = H.text,
    clear = H.clear;
  var tr = H.T;

  // ---------- shared helpers ----------
  // A labelled drop-down. options: [[value, label], ...]
  function select(box, label, options, value, onchange) {
    var wrap = htmlEl("label", { class: "nbw-ctl" }, box);
    htmlEl("span", { class: "nbw-label" }, wrap, tr(label));
    var s = htmlEl("select", { class: "nbw-text", style: "margin-bottom:0" }, wrap);
    options.forEach(function (o) {
      var op = htmlEl("option", { value: o[0] }, s, tr(o[1]));
      if (o[0] === value) op.selected = true;
    });
    s.addEventListener("change", function () {
      onchange(s.value);
    });
    return s;
  }
  // Update the value shown next to a slider's label without firing its input event.
  function setSlider(input, v, str) {
    input.value = v;
    var b = input.parentNode.querySelector("b");
    if (b) b.textContent = str;
  }
  var SUP = { "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻" };
  function sup(n) {
    return String(n)
      .split("")
      .map(function (ch) {
        return SUP[ch] || ch;
      })
      .join("");
  }
  function stripE(s) {
    var p = s.split("e");
    var m = p[0];
    if (m.indexOf(".") >= 0) m = m.replace(/0+$/, "").replace(/\.$/, "");
    return m + (p[1] ? "e" + p[1].replace("+", "") : "");
  }
  // Full value (up to 15 significant digits), numpy-style names for the special values.
  function fmtV(v) {
    if (v !== v) return "nan";
    if (v === Infinity) return "inf";
    if (v === -Infinity) return "−inf";
    if (v === 0) return 1 / v < 0 ? "−0" : "0";
    var av = Math.abs(v);
    return stripE(av < 1e-4 || av >= 1e15 ? v.toExponential(14) : v.toPrecision(15)).replace("-", "−");
  }
  // Short value with 3 significant digits.
  function fmtS(v, p) {
    if (v !== v) return "nan";
    if (!isFinite(v)) return v > 0 ? "inf" : "−inf";
    if (v === 0) return "0";
    var a = Math.abs(v);
    var s = a >= 1e5 || a < 1e-3 ? stripE(v.toExponential((p || 3) - 1)) : stripE(v.toPrecision(p || 3));
    return s.replace("-", "−");
  }
  function commas(n) {
    return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }
  // Decimal bytes (1 GB = 10⁹ B), as GPU specs quote them.
  function fmtB(b) {
    var u = ["B", "KB", "MB", "GB", "TB"],
      i = 0;
    while (b >= 1000 && i < u.length - 1) {
      b /= 1000;
      i++;
    }
    return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + " " + u[i];
  }
  function exp2floor(a) {
    var k = Math.floor(Math.log(a) / Math.LN2);
    while (Math.pow(2, k) > a) k--;
    while (Math.pow(2, k + 1) <= a) k++;
    return k;
  }

  // ---------- floating-point formats ----------
  var FMT = {
    fp32: { key: "fp32", name: "fp32", e: 8, m: 23 },
    fp16: { key: "fp16", name: "fp16", e: 5, m: 10 },
    bf16: { key: "bf16", name: "bf16", e: 8, m: 7 },
    e4m3: { key: "e4m3", name: "fp8 E4M3", e: 4, m: 3, fn: true },
    e5m2: { key: "e5m2", name: "fp8 E5M2", e: 5, m: 2 },
  };
  var FMT_OPTIONS = [
    ["fp32", "fp32 (1/8/23)"],
    ["fp16", "fp16 (1/5/10)"],
    ["bf16", "bf16 (1/8/7)"],
    ["e4m3", "fp8 E4M3 (1/4/3)"],
    ["e5m2", "fp8 E5M2 (1/5/2)"],
  ];
  Object.keys(FMT).forEach(function (k) {
    var f = FMT[k];
    f.bits = 1 + f.e + f.m;
    f.bias = Math.pow(2, f.e - 1) - 1;
    // E4M3 (OCP "FN" variant) has no infinities: exponent all ones is a normal binade except S.1111.111 = NaN.
    f.emax = f.fn ? Math.pow(2, f.e) - 1 - f.bias : Math.pow(2, f.e) - 2 - f.bias;
    f.max = (2 - Math.pow(2, f.fn ? 1 - f.m : -f.m)) * Math.pow(2, f.emax);
    f.minNormal = Math.pow(2, 1 - f.bias);
    f.minSub = Math.pow(2, 1 - f.bias - f.m);
    f.eps = Math.pow(2, -f.m);
  });
  function fmtKey(s) {
    s = String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
    if (s.indexOf("e4m3") >= 0) return "e4m3";
    if (s.indexOf("e5m2") >= 0) return "e5m2";
    if (s === "fp8") return "e4m3";
    if (s === "float32" || s === "f32") return "fp32";
    if (s === "float16" || s === "half" || s === "f16") return "fp16";
    if (s === "bfloat16") return "bf16";
    return FMT[s] ? s : null;
  }
  // Gap between v (a representable positive value) and the next float up.
  function ulpAt(a, f) {
    return a >= f.minNormal ? Math.pow(2, exp2floor(a) - f.m) : f.minSub;
  }
  // Round a double to the format with round-to-nearest, ties to even.
  function roundTo(x, f) {
    if (x !== x) return { v: NaN };
    var neg = x < 0 || (x === 0 && 1 / x < 0),
      a = Math.abs(x);
    if (a === Infinity) return { v: f.fn ? NaN : x, overflow: true };
    var q = ulpAt(a, f);
    var n = a / q,
      fl = Math.floor(n),
      d = n - fl;
    var r = d > 0.5 ? fl + 1 : d < 0.5 ? fl : fl % 2 === 0 ? fl : fl + 1;
    var v = r * q,
      res = {};
    if (v > f.max) {
      res.overflow = true;
      res.v = f.fn ? NaN : neg ? -Infinity : Infinity;
      return res;
    }
    if (v === 0 && a > 0) res.underflow = true;
    res.v = neg ? -v : v;
    return res;
  }
  // Bit pattern [s, e..., m...] of a value that is representable (or inf / NaN).
  function encode(v, f) {
    var Emask = Math.pow(2, f.e) - 1,
      Fn = Math.pow(2, f.m),
      s = v < 0 || (v === 0 && 1 / v < 0) ? 1 : 0,
      E,
      F;
    if (v !== v) {
      s = 0;
      E = Emask;
      F = f.fn ? Fn - 1 : Fn / 2;
    } else if (Math.abs(v) === Infinity) {
      E = Emask;
      F = 0;
    } else {
      var a = Math.abs(v);
      if (a < f.minNormal) {
        E = 0;
        F = Math.round(a / f.minSub);
      } else {
        var k = exp2floor(a);
        E = k + f.bias;
        F = Math.round(a / Math.pow(2, k - f.m)) - Fn;
      }
    }
    var bits = [s],
      i;
    for (i = f.e - 1; i >= 0; i--) bits.push(Math.floor(E / Math.pow(2, i)) % 2);
    for (i = f.m - 1; i >= 0; i--) bits.push(Math.floor(F / Math.pow(2, i)) % 2);
    return bits;
  }
  function fields(bits, f) {
    var E = 0,
      F = 0,
      i;
    for (i = 1; i <= f.e; i++) E = E * 2 + bits[i];
    for (i = 1 + f.e; i < f.bits; i++) F = F * 2 + bits[i];
    return { s: bits[0], E: E, F: F };
  }
  function decode(bits, f) {
    var r = fields(bits, f),
      Emask = Math.pow(2, f.e) - 1,
      Fn = Math.pow(2, f.m);
    if (r.E === Emask) {
      if (f.fn) {
        if (r.F === Fn - 1) return NaN;
      } else return r.F === 0 ? (r.s ? -Infinity : Infinity) : NaN;
    }
    var mag = r.E === 0 ? r.F * f.minSub : (1 + r.F / Fn) * Math.pow(2, r.E - f.bias);
    return r.s ? -mag : mag;
  }
  function parseNum(s) {
    s = String(s).trim().toLowerCase().replace(/−/g, "-").replace(/\s/g, "");
    if (s === "inf" || s === "+inf" || s === "infinity" || s === "+infinity") return Infinity;
    if (s === "-inf" || s === "-infinity") return -Infinity;
    if (s === "nan") return NaN;
    if (s === "") return null;
    var v = Number(s);
    return v === v ? v : null;
  }
  function formatSummary(f) {
    return (
      f.name +
      tr(": max ") +
      fmtS(f.max, 5) +
      tr(", smallest normal 2") +
      sup(1 - f.bias) +
      " ≈ " +
      fmtS(f.minNormal) +
      tr(", smallest subnormal 2") +
      sup(1 - f.bias - f.m) +
      " ≈ " +
      fmtS(f.minSub) +
      tr(", machine ε = 2") +
      sup(-f.m) +
      " ≈ " +
      fmtS(f.eps)
    );
  }

  // ---------- float-bits: encode a number, flip bits ----------
  window.NBWidgets.register("float-bits", function (root, c) {
    var f = FMT[fmtKey(c.format) || "fp32"];
    var typed = c.value !== undefined && parseNum(c.value) !== null ? parseNum(c.value) : 0.1;
    var bits, stored, edited = false, info = {};
    var box = H.controls(root);
    var wrapIn = htmlEl("label", { class: "nbw-ctl" }, box);
    htmlEl("span", { class: "nbw-label" }, wrapIn, tr("type a number (e.g. 0.1, -6.25, 1e-8, 70000, inf, nan)"));
    var input = htmlEl("input", { type: "text", class: "nbw-text", style: "margin-bottom:0", spellcheck: "false", "aria-label": tr("number to encode") }, wrapIn);
    input.value = toBox(typed);
    select(box, "format", FMT_OPTIONS, f.key, function (k) {
      f = FMT[k];
      edited = false;
      update();
    });
    var mag = H.slider(box, {
      label: "or slide the magnitude |x| =",
      min: -10,
      max: 10,
      step: 0.01,
      value: magOf(typed),
      fmt: function (v) {
        return fmtS(Math.pow(10, v), 4);
      },
      oninput: function (v) {
        var sgn = typed < 0 || (typed === 0 && 1 / typed < 0) ? -1 : 1;
        typed = sgn * Number(Math.pow(10, v).toPrecision(4));
        input.value = toBox(typed);
        edited = false;
        update();
      },
    });
    input.addEventListener("input", function () {
      var v = parseNum(input.value);
      if (v === null) {
        out.textContent = tr("Cannot read “") + input.value + tr("” as a number.");
        return;
      }
      typed = v;
      edited = false;
      if (isFinite(v) && v !== 0) setSlider(mag, magOf(v), fmtS(Math.abs(v), 4));
      update();
    });
    function magOf(v) {
      return isFinite(v) && v !== 0 ? Math.max(-10, Math.min(10, Math.log(Math.abs(v)) / Math.LN10)) : 0;
    }
    function toBox(v) {
      if (v !== v) return "nan";
      if (!isFinite(v)) return v > 0 ? "inf" : "-inf";
      if (v === 0 && 1 / v < 0) return "-0";
      return String(v);
    }
    var Wd = 540,
      Hd = 196;
    var svg = H.makeSvg(root, Wd, Hd, "bits of a floating-point number");
    var out = H.readout(root);
    function update() {
      info = roundTo(typed, f);
      stored = info.v;
      bits = encode(stored, f);
      draw();
    }
    function flip(i) {
      bits[i] = 1 - bits[i];
      stored = decode(bits, f);
      typed = stored;
      info = {};
      edited = true;
      input.value = toBox(stored);
      if (isFinite(stored) && stored !== 0) setSlider(mag, magOf(stored), fmtS(Math.abs(stored), 4));
      draw();
    }
    function draw() {
      clear(svg);
      var n = f.bits,
        cw = Math.min(32, 520 / n),
        x0 = (Wd - cw * n) / 2,
        y0 = 34,
        ch = 26;
      var groups = [
        { from: 0, len: 1, cls: "f2", name: "sign" },
        { from: 1, len: f.e, cls: "f3", name: tr("exponent (") + f.e + ")" },
        { from: 1 + f.e, len: f.m, cls: "f1", name: (f.m * cw < 90 ? tr("mant. (") : tr("mantissa (")) + f.m + ")" },
      ];
      groups.forEach(function (g) {
        text(svg, x0 + (g.from + g.len / 2) * cw, y0 - 8, g.len === 1 && cw < 30 ? "s" : g.name, "ts tc");
      });
      bits.forEach(function (b, i) {
        var g = groups[i === 0 ? 0 : i <= f.e ? 1 : 2];
        var cell = svgEl("g", { class: "nbw-cell" }, svg);
        svgEl("rect", { x: x0 + i * cw, y: y0, width: cw, height: ch, class: g.cls, "fill-opacity": b ? 0.7 : 0.12 }, cell);
        svgEl("rect", { x: x0 + i * cw, y: y0, width: cw, height: ch, class: "ax thin", "stroke-opacity": 0.35 }, cell);
        text(cell, x0 + i * cw + cw / 2, y0 + ch / 2 + 4.5, String(b), "t tc", { "font-size": cw < 20 ? 11 : 13 });
        cell.addEventListener("click", function () {
          flip(i);
        });
      });
      text(svg, Wd / 2, y0 + ch + 16, "click a bit to flip it", "ts tc");
      // decode the fields in words
      var r = fields(bits, f),
        Emask = Math.pow(2, f.e) - 1,
        Fn = Math.pow(2, f.m);
      var ebin = bits.slice(1, 1 + f.e).join(""),
        mbin = bits.slice(1 + f.e).join("");
      if (mbin.length > 12) mbin = mbin.replace(/0+$/, "") || "0";
      if (mbin.length > 12) mbin = mbin.slice(0, 12) + "…";
      var y = y0 + ch + 44,
        lines = [];
      lines.push(tr("sign s = ") + r.s + " → " + (r.s ? tr("negative") : tr("positive")));
      var special = r.E === Emask && (!f.fn || r.F === Fn - 1);
      var scale, lead;
      if (special) {
        lines.push(tr("exponent E = ") + ebin + tr("₂ = all ones → special value"));
        lines.push(f.fn ? tr("E4M3 uses only S.1111.111 for nan and has no inf") : "mantissa " + (r.F === 0 ? "= 0 → ±inf" : tr("≠ 0 → nan (not a number)")));
      } else if (r.E === 0) {
        lines.push(tr("exponent E = ") + ebin + tr("₂ = 0 → zero or subnormal: scale 2^(1 − ") + f.bias + ") = 2" + sup(1 - f.bias) + tr(", no hidden 1"));
        lead = r.F / Fn;
        lines.push("mantissa f = " + mbin + "₂ → 0 + f / 2" + sup(f.m) + " = " + fmtV(lead));
        scale = 1 - f.bias;
      } else {
        lines.push(tr("exponent E = ") + ebin + "₂ = " + r.E + " → 2^(" + r.E + " − " + f.bias + ") = 2" + sup(r.E - f.bias));
        lead = 1 + r.F / Fn;
        lines.push("mantissa f = " + mbin + "₂ → 1 + f / 2" + sup(f.m) + " = " + fmtV(lead));
        scale = r.E - f.bias;
      }
      lines.forEach(function (L) {
        text(svg, 14, y, L, "t");
        y += 20;
      });
      var valStr = special ? fmtV(stored) + (stored !== stored ? tr(" (not a number)") : "") : (r.s ? "−" : "") + fmtV(lead) + " × 2" + sup(scale) + " = " + fmtV(stored);
      text(svg, 14, y + 4, tr("value = ") + valStr, "tb");
      // readout
      var msg;
      if (edited) msg = tr("Bits edited directly: the stored value is ") + fmtV(stored) + ". ";
      else if (typed !== typed) msg = tr("nan (not a number) is stored with the exponent all ones and a nonzero mantissa. ");
      else if (info.overflow) msg = fmtV(typed) + tr(" is beyond the largest ") + f.name + " (" + fmtS(f.max, 5) + tr("): it overflows to ") + fmtV(stored) + (f.fn ? tr(" (E4M3 has no inf; saturating converters clamp to ±448 instead)") : "") + ". ";
      else if (info.underflow) msg = fmtV(typed) + tr(" is below half the smallest subnormal (") + fmtS(f.minSub) + tr("): it underflows to 0. ");
      else {
        var err = stored - typed,
          rel = typed !== 0 ? Math.abs(err / typed) : 0;
        msg =
          tr("typed ") +
          fmtV(typed) +
          tr(" → stored ") +
          fmtV(stored) +
          tr(" · rounding error ") +
          (err === 0 ? tr("0 (exactly representable)") : fmtS(err) + tr(" (relative ") + fmtS(rel, 2) + (Math.abs(stored) >= f.minNormal ? tr(", at most ε/2 = ") + fmtS(f.eps / 2, 2) : tr(", subnormal: fewer significant bits")) + ")") +
          tr(" · gap to the next float: ") +
          fmtS(ulpAt(Math.abs(stored), f)) +
          ". ";
      }
      out.textContent = msg + formatSummary(f) + ".";
    }
    update();
  });

  // ---------- number-line: representable values near a magnitude ----------
  window.NBWidgets.register("number-line", function (root, c) {
    var keys = (c.formats || ["bf16", "fp16"]).map(fmtKey).filter(Boolean);
    if (keys.length < 2) keys = ["bf16", "fp16"];
    var fa = FMT[keys[0]],
      fb = FMT[keys[1]];
    var t = Math.log(c.around > 0 ? c.around : 256) / Math.LN2;
    var box = H.controls(root);
    select(box, "format A", FMT_OPTIONS, fa.key, function (k) {
      fa = FMT[k];
      setRange();
      draw();
    });
    select(box, "format B", FMT_OPTIONS, fb.key, function (k) {
      fb = FMT[k];
      setRange();
      draw();
    });
    var sl = H.slider(box, {
      label: "around",
      min: -30,
      max: 17,
      step: 0.05,
      value: t,
      fmt: function (v) {
        return fmtS(Math.pow(2, v), 4);
      },
      oninput: function (v) {
        t = v;
        draw();
      },
    });
    function setRange() {
      var lo = Math.max(-40, Math.floor(Math.log(Math.min(fa.minSub, fb.minSub)) / Math.LN2));
      var hi = Math.min(40, Math.log(Math.max(fa.max, fb.max)) / Math.LN2 - 0.05);
      sl.min = lo;
      sl.max = Math.round(hi * 20) / 20;
      t = Math.max(lo, Math.min(sl.max, t));
      setSlider(sl, t, fmtS(Math.pow(2, t), 4));
    }
    var Wd = 540,
      Hd = 262,
      x0 = 80,
      x1 = 525;
    var svg = H.makeSvg(root, Wd, Hd, "representable floating-point values near a magnitude");
    var out = H.readout(root);
    // index of a representable positive value in bit order (monotonic in the value)
    function idx(v, f) {
      if (v < f.minNormal) return Math.round(v / f.minSub);
      var k = exp2floor(v);
      return (k + f.bias) * Math.pow(2, f.m) + Math.round(v / Math.pow(2, k - f.m)) - Math.pow(2, f.m);
    }
    function upFrom(x, f) {
      // smallest representable value >= x (x >= 0)
      if (x <= 0) return 0;
      var r = roundTo(x, f).v;
      if (!isFinite(r) || r !== r) return Infinity;
      return r < x ? r + ulpAt(r, f) : r;
    }
    function downFrom(x, f) {
      if (x >= f.max) return f.max;
      var r = roundTo(x, f).v;
      if (r > x) {
        var below = r - (r > f.minNormal && Math.pow(2, exp2floor(r)) === r ? ulpAt(r, f) / 2 : ulpAt(r, f));
        r = below;
      }
      return r;
    }
    function draw() {
      clear(svg);
      var M = Math.pow(2, t);
      // --- overview: each format's range on a log2 axis ---
      var Lmin = Math.floor(Math.log(Math.min(fa.minSub, fb.minSub)) / Math.LN2),
        Lmax = Math.ceil(Math.log(Math.max(fa.max, fb.max)) / Math.LN2) + 1;
      function LX(l) {
        return x0 + ((l - Lmin) / (Lmax - Lmin)) * (x1 - x0);
      }
      text(svg, x0, 14, "range of each format (log₂ scale, light = subnormal)", "ts");
      [fa, fb].forEach(function (f, r) {
        var y = 22 + r * 18;
        text(svg, x0 - 6, y + 10, f.name, "ts", { "text-anchor": "end" });
        var ls = Math.log(f.minSub) / Math.LN2,
          ln = Math.log(f.minNormal) / Math.LN2,
          lm = Math.log(f.max) / Math.LN2;
        svgEl("rect", { x: LX(ls), y: y, width: LX(ln) - LX(ls), height: 12, class: r ? "f2" : "f1", "fill-opacity": 0.25 }, svg);
        svgEl("rect", { x: LX(ln), y: y, width: LX(lm) - LX(ln), height: 12, class: r ? "f2" : "f1", "fill-opacity": 0.6 }, svg);
      });
      var step = Lmax - Lmin > 120 ? 64 : Lmax - Lmin > 50 ? 16 : 8;
      for (var l = Math.ceil(Lmin / step) * step; l <= Lmax; l += step) {
        svgEl("line", { class: "grid", x1: LX(l), y1: 20, x2: LX(l), y2: 60 }, svg);
        text(svg, LX(l), 72, "2" + sup(l), "ts tc");
      }
      svgEl("line", { class: "c3 thick", x1: LX(t), y1: 16, x2: LX(t), y2: 62 }, svg);
      // --- zoomed linear window around M ---
      var gaps = [fa, fb]
        .filter(function (f) {
          return M <= f.max;
        })
        .map(function (f) {
          return ulpAt(M, f);
        });
      var Wn = 5 * Math.max.apply(null, gaps);
      var lo = Math.max(0, M - Wn),
        hi = M + Wn;
      function X(v) {
        return x0 + ((v - lo) / (hi - lo)) * (x1 - x0);
      }
      var yA = 120,
        yB = 180,
        yAx = 222;
      text(svg, x0, 98, "zoomed in, linear scale: every tick is a representable number", "ts");
      // powers of two inside the window
      var pmin = Math.max(lo, (hi - lo) * 0.04),
        lastLab = -100;
      for (var k = exp2floor(pmin); Math.pow(2, k) <= hi; k++) {
        var p = Math.pow(2, k);
        if (p < pmin) continue;
        svgEl("line", { class: "cm dash", x1: X(p), y1: 104, x2: X(p), y2: yAx }, svg);
        if (X(p) - lastLab > 42) {
          text(svg, X(p) + 3, 112, "2" + sup(k), "ts");
          lastLab = X(p);
        }
      }
      var notes = [];
      [fa, fb].forEach(function (f, r) {
        var y = r ? yB : yA;
        text(svg, x0 - 6, y + 4, f.name, "t", { "text-anchor": "end", "font-size": 12 });
        svgEl("line", { class: "ax thin", x1: x0, y1: y, x2: x1, y2: y }, svg);
        var top = Math.min(hi, f.max);
        if (f.max < hi) {
          var xs = X(Math.max(lo, f.max));
          svgEl("rect", { x: xs, y: y - 16, width: x1 - xs, height: 32, class: "fm" }, svg);
          text(svg, (xs + x1) / 2, y + 4, "> max: overflow", "ts tc");
        }
        if (top < lo) {
          notes.push(f.name + tr(" cannot reach this magnitude (max ") + fmtS(f.max, 5) + ")");
          return;
        }
        var a = upFrom(lo, f),
          b = downFrom(top, f);
        if (!(a <= b)) return;
        var count = idx(b, f) - idx(a, f) + 1;
        var cls = r ? "c2" : "c1";
        if (count > 200) {
          svgEl("rect", { x: X(a), y: y - 10, width: Math.max(1, X(b) - X(a)), height: 20, class: r ? "f2" : "f1", "fill-opacity": 0.35 }, svg);
          text(svg, (X(a) + X(b)) / 2, y + 26, H.fmtNum(count) + tr(" values here: too dense to draw one by one"), "ts tc");
        } else {
          var v = a,
            guard = 0;
          while (v <= b && guard++ < 400) {
            svgEl("line", { class: cls + (count > 60 ? " thin" : ""), x1: X(v), y1: y - 10, x2: X(v), y2: y + 10 }, svg);
            v += ulpAt(v, f);
          }
          text(svg, x1, y + 26, count + tr(" values"), "ts", { "text-anchor": "end" });
        }
        var g = ulpAt(Math.min(M, f.max), f);
        notes.push(
          f.name +
            tr(" gap ") +
            fmtS(g) +
            (M < f.minNormal ? tr(" (subnormal: the gap stops shrinking, relative precision drops)") : tr(" (gap / value ≈ 2") + sup(-f.m) + "…2" + sup(-f.m - 1) + ")")
        );
      });
      svgEl("line", { class: "ax", x1: x0, y1: yAx, x2: x1, y2: yAx }, svg);
      [lo, M, hi].forEach(function (v, i) {
        svgEl("line", { class: "ax", x1: X(v), y1: yAx, x2: X(v), y2: yAx + 5 }, svg);
        text(svg, X(v), yAx + 18, fmtS(v, 5), "ts", { "text-anchor": ["start", "middle", "end"][i] });
      });
      svgEl("line", { class: "c3 thick", x1: X(M), y1: 104, x2: X(M), y2: yAx }, svg);
      text(svg, Wd / 2, yAx + 36, tr("window: ") + fmtS(M, 4) + " ± " + fmtS(Wn, 3), "ts tc");
      out.textContent =
        tr("Near ") +
        fmtS(M, 4) +
        ": " +
        notes.join(" · ") +
        tr(". Each power of two (dashed) starts a new block with the same number of values, so the absolute gap doubles there while the relative gap stays about the same; slide across one to see it.");
    }
    setRange();
    draw();
  });

  // ---------- loss-scaling: gradient histogram against the fp16 range ----------
  window.NBWidgets.register("loss-scaling", function (root, c) {
    var k = c.scale > 0 ? Math.max(0, Math.min(24, Math.round(Math.log(c.scale) / Math.LN2))) : 0;
    var useBf16 = !!c.bf16;
    // seeded log2 magnitudes: most activation gradients are tiny, a few percent are large
    var r = H.rng(5),
      samples = [];
    function gauss() {
      var u1 = Math.max(1e-9, r()),
        u2 = r();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }
    for (var i = 0; i < 6000; i++) samples.push(r() < 0.04 ? -7 + 3 * gauss() : -26 + 5 * gauss());
    var box = H.controls(root);
    H.slider(box, {
      label: "loss scale S = 2^",
      min: 0,
      max: 24,
      step: 1,
      value: k,
      fmt: function (v) {
        return v + " = " + commas(Math.pow(2, v));
      },
      oninput: function (v) {
        k = v;
        draw();
      },
    });
    H.toggle(box, "use bf16 instead of fp16", useBf16, function (v) {
      useBf16 = v;
      draw();
    });
    var Wd = 540,
      Hd = 250,
      x0 = 30,
      x1 = 525,
      L0 = -48,
      L1 = 24,
      yb = 190,
      yt = 40;
    var svg = H.makeSvg(root, Wd, Hd, "histogram of gradient magnitudes against the fp16 range");
    var out = H.readout(root);
    function X(l) {
      return x0 + ((l - L0) / (L1 - L0)) * (x1 - x0);
    }
    function draw() {
      clear(svg);
      var f = useBf16 ? FMT.bf16 : FMT.fp16;
      // a magnitude g rounds to 0 below half the smallest subnormal and to inf at or above max + half a gap
      var lz = Math.log(f.minSub) / Math.LN2 - 1,
        ln = Math.log(f.minNormal) / Math.LN2,
        lo = Math.log(f.max + ulpAt(f.max, f) / 2) / Math.LN2;
      var bands = [
        { a: L0, b: lz, cls: "f2", op: 0.12, name: "→ 0" },
        { a: lz, b: ln, cls: "f1", op: 0.08, name: "subnormal" },
        { a: ln, b: lo, cls: "f1", op: 0.16, name: tr("normal ") + f.name },
        { a: lo, b: L1, cls: "f2", op: 0.12, name: "→ inf" },
      ];
      bands.forEach(function (bd) {
        var a = Math.max(L0, bd.a),
          b = Math.min(L1, bd.b);
        if (b <= a) return;
        svgEl("rect", { x: X(a), y: yt - 14, width: X(b) - X(a), height: yb - yt + 14, class: bd.cls, "fill-opacity": bd.op }, svg);
        if (X(b) - X(a) > 40) text(svg, (X(a) + X(b)) / 2, yt - 2, bd.name, "ts tc");
      });
      // histogram, 1 bin per power of two, shifted by k
      var counts = {},
        under = 0,
        sub = 0,
        over = 0,
        maxC = 1;
      samples.forEach(function (l) {
        var s = l + k;
        if (s < lz) under++;
        else if (s >= lo) over++;
        else if (s < ln) sub++;
        var bin = Math.floor(s);
        counts[bin] = (counts[bin] || 0) + 1;
        if (counts[bin] > maxC) maxC = counts[bin];
      });
      maxC = Math.max(maxC, 700);
      for (var b = L0; b < L1; b++) {
        var n = counts[b] || 0;
        if (!n) continue;
        var h = ((yb - yt) * n) / maxC;
        var cls = b + 1 <= lz ? "f2" : b >= lo ? "f2" : "f1";
        svgEl("rect", { x: X(b) + 0.5, y: yb - h, width: X(b + 1) - X(b) - 1, height: h, class: cls, "fill-opacity": b < ln && cls === "f1" ? 0.5 : 0.85 }, svg);
      }
      svgEl("line", { class: "ax", x1: x0, y1: yb, x2: x1, y2: yb }, svg);
      for (var t = -48; t <= 24; t += 8) {
        svgEl("line", { class: "ax", x1: X(t), y1: yb, x2: X(t), y2: yb + 4 }, svg);
        text(svg, X(t), yb + 17, "2" + sup(t), "ts tc");
      }
      text(svg, (x0 + x1) / 2, yb + 38, "|gradient × S| on a log₂ scale (one bar per power of two)", "t tc");
      var N = samples.length;
      out.textContent =
        "S = 2" +
        sup(k) +
        tr(" shifts every bar ") +
        k +
        tr(" powers of two to the right · ") +
        f.name +
        ": " +
        H.pct(under / N) +
        tr(" underflow to zero, ") +
        H.pct(sub / N) +
        tr(" land in the subnormal range (fewer significant bits), ") +
        H.pct(over / N) +
        tr(" overflow to inf") +
        (over > 0 ? tr(" (any overflow makes the step’s gradients inf/nan: dynamic loss scaling skips the step and halves S)") : "") +
        (useBf16 ? tr(" · bf16 has fp32’s exponent range, so nothing here is lost at any scale: no loss scaling needed") : "") +
        tr(". Gradients are unscaled (÷ S) in fp32 before the update.");
    }
    draw();
  });

  // ---------- roofline ----------
  var GPUS = {
    a5000: { name: "RTX A5000", peak: 111e12, bw: 0.768e12, fp32: 27.8e12, mem: "GDDR6" },
    a6000: { name: "RTX A6000", peak: 155e12, bw: 0.768e12, fp32: 38.7e12, mem: "GDDR6" },
    a100: { name: "A100 80GB SXM", peak: 312e12, bw: 2.0e12, fp32: 19.5e12, mem: "HBM2e" },
    h100: { name: "H100 SXM", peak: 989e12, bw: 3.35e12, fp32: 67e12, mem: "HBM3" },
    b200: { name: "B200 SXM", peak: 2250e12, bw: 8.0e12, fp32: 75e12, mem: "HBM3e" },
    rtx4090: { name: "RTX 4090", peak: 165e12, bw: 1.0e12, fp32: 82.6e12, mem: "GDDR6X" },
  };
  var OPS = {
    add: {
      name: "elementwise add  c = a + b",
      kmin: 10,
      kmax: 30,
      k: 26,
      unit: "elements",
      cost: function (n) {
        return { F: n, B: 6 * n, note: "1 FLOP per element; read a and b, write c (2 bytes each)" };
      },
    },
    layernorm: {
      name: "LayerNorm",
      kmin: 10,
      kmax: 30,
      k: 24,
      unit: "elements (tokens × d)",
      cost: function (n) {
        return { F: 7 * n, B: 4 * n, note: "≈ 7 FLOPs per element (mean, variance, normalise, scale, shift); read x, write y" };
      },
    },
    matvec: {
      name: "matrix × vector (batch-1 decoding)",
      kmin: 6,
      kmax: 15,
      k: 12,
      unit: "n (n × n weight)",
      cost: function (n) {
        return { F: 2 * n * n, B: 2 * (n * n + 2 * n), note: "2n² FLOPs; the n × n weight is read once" };
      },
    },
    matmul: {
      name: "matmul",
      kmin: 4,
      kmax: 15,
      k: 12,
      unit: "m = n = k",
      cost: function (n) {
        return { F: 2 * n * n * n, B: 6 * n * n, note: "2n³ FLOPs; each of A, B, C crosses HBM once (I = n/3)" };
      },
    },
    attention: {
      name: "attention, naive (one head, d = 128)",
      kmin: 7,
      kmax: 17,
      k: 12,
      unit: "sequence length s",
      cost: function (s) {
        var d = 128;
        return { F: 4 * s * s * d + 5 * s * s, B: 8 * s * d + 8 * s * s, note: "QKᵀ, softmax and PV as three kernels: the s × s scores are written and read back (≈ 8s² bytes)" };
      },
    },
    flash: {
      name: "attention, FlashAttention (d = 128)",
      kmin: 7,
      kmax: 17,
      k: 12,
      unit: "sequence length s",
      cost: function (s) {
        var d = 128;
        return { F: 4 * s * s * d + 5 * s * s, B: 8 * s * d, note: "same FLOPs, but the s × s scores never leave the chip: read Q, K, V and write O once (re-reads of K/V tiles assumed to hit the L2 cache)" };
      },
    },
  };
  window.NBWidgets.register("roofline", function (root, c) {
    var gk = GPUS[c.gpu] ? c.gpu : "a100",
      ok = OPS[c.op] ? c.op : "matmul";
    var kk = c.size > 0 ? Math.round(Math.log(c.size) / Math.LN2) : OPS[ok].k;
    var box = H.controls(root);
    select(
      box,
      "GPU (approx. dense bf16/fp16 peak)",
      Object.keys(GPUS).map(function (k) {
        return [k, GPUS[k].name];
      }),
      gk,
      function (v) {
        gk = v;
        draw();
      }
    );
    select(
      box,
      "operation",
      Object.keys(OPS).map(function (k) {
        return [k, OPS[k].name];
      }),
      ok,
      function (v) {
        ok = v;
        kk = OPS[ok].k;
        makeSize();
        draw();
      }
    );
    var sizeBox = htmlEl("div", { class: "nbw-ctl", style: "flex:1 1 100%" }, box);
    function makeSize() {
      clear(sizeBox);
      var op = OPS[ok];
      kk = Math.max(op.kmin, Math.min(op.kmax, kk));
      H.slider(sizeBox, {
        label: tr("size: ") + tr(op.unit) + " =",
        min: op.kmin,
        max: op.kmax,
        step: 1,
        value: kk,
        fmt: function (v) {
          return "2" + sup(v) + " = " + commas(Math.pow(2, v));
        },
        oninput: function (v) {
          kk = v;
          draw();
        },
      });
    }
    makeSize();
    var Wd = 540,
      Hd = 300,
      x0 = 62,
      x1 = 525,
      y0 = 20,
      y1 = 250,
      lx0 = -2,
      lx1 = 5,
      ly0 = -1,
      ly1 = 3.5;
    var svg = H.makeSvg(root, Wd, Hd, "log-log roofline plot");
    var out = H.readout(root);
    function X(I) {
      return x0 + ((Math.log(I) / Math.LN10 - lx0) / (lx1 - lx0)) * (x1 - x0);
    }
    function Y(tf) {
      var l = Math.max(ly0, Math.min(ly1, Math.log(tf) / Math.LN10));
      return y1 - ((l - ly0) / (ly1 - ly0)) * (y1 - y0);
    }
    function roof(g, peak) {
      var ridge = peak / g.bw,
        a = Math.pow(10, lx0),
        b = Math.pow(10, lx1);
      var aIa = Math.max(a, Math.pow(10, ly0) / (g.bw / 1e12));
      return "M" + X(aIa).toFixed(1) + "," + Y((g.bw * aIa) / 1e12).toFixed(1) + " L" + X(ridge).toFixed(1) + "," + Y(peak / 1e12).toFixed(1) + " L" + X(b).toFixed(1) + "," + Y(peak / 1e12).toFixed(1);
    }
    function fmtT(s) {
      if (s < 1e-6) return (s * 1e9).toPrecision(3) + " ns";
      if (s < 1e-3) return (s * 1e6).toPrecision(3) + " µs";
      if (s < 1) return (s * 1e3).toPrecision(3) + " ms";
      return s.toPrecision(3) + " s";
    }
    function draw() {
      clear(svg);
      var g = GPUS[gk];
      var labs = ["0.01", "0.1", "1", "10", "100", "1k", "10k", "100k"];
      for (var e = lx0; e <= lx1; e++) {
        var x = X(Math.pow(10, e));
        svgEl("line", { class: "grid", x1: x, y1: y0, x2: x, y2: y1 }, svg);
        text(svg, x, y1 + 15, labs[e - lx0], "ts tc");
      }
      for (var ey = ly0; ey <= ly1; ey++) {
        var y = Y(Math.pow(10, ey));
        svgEl("line", { class: "grid", x1: x0, y1: y, x2: x1, y2: y }, svg);
        text(svg, x0 - 6, y + 4, ["0.1", "1", "10", "100", "1000"][ey - ly0], "ts", { "text-anchor": "end" });
      }
      svgEl("line", { class: "ax", x1: x0, y1: y1, x2: x1, y2: y1 }, svg);
      svgEl("line", { class: "ax", x1: x0, y1: y0, x2: x0, y2: y1 }, svg);
      text(svg, (x0 + x1) / 2, y1 + 34, "arithmetic intensity I (FLOPs per byte of memory traffic)", "t tc");
      text(svg, 8, 12, "attainable TFLOP/s", "ts");
      // other GPUs faintly, this GPU bold, plus its FP32 (no Tensor Core) roof
      Object.keys(GPUS).forEach(function (k) {
        if (k !== gk) svgEl("path", { d: roof(GPUS[k], GPUS[k].peak), class: "cm thin" }, svg);
      });
      svgEl("path", { d: roof(g, g.fp32), class: "cm dash" }, svg);
      svgEl("path", { d: roof(g, g.peak), class: "c1 thick" }, svg);
      var ridge = g.peak / g.bw;
      svgEl("line", { class: "cm dash", x1: X(ridge), y1: Y(g.peak / 1e12), x2: X(ridge), y2: y1 }, svg);
      text(svg, X(ridge) + 4, y1 - 6, tr("ridge ") + Math.round(ridge), "ts");
      text(svg, X(ridge) - 6, Y(g.peak / 1e12) - 8, g.name + " ≈ " + Math.round(g.peak / 1e12) + " (bf16)", "ts", { "text-anchor": "end" });
      text(svg, x1 - 2, Y(g.fp32 / 1e12) + 14, tr("FP32 cores ≈ ") + g.fp32 / 1e12, "ts", { "text-anchor": "end" });
      // the operation
      var op = OPS[ok],
        n = Math.pow(2, kk),
        q = op.cost(n);
      var I = q.F / q.B,
        tC = q.F / g.peak,
        tM = q.B / g.bw,
        T = Math.max(tC, tM),
        att = q.F / T;
      var px = X(Math.max(Math.pow(10, lx0), Math.min(Math.pow(10, lx1), I))),
        py = Y(att / 1e12);
      svgEl("circle", { cx: px, cy: py, r: 6, class: tM > tC ? "f2" : "f3" }, svg);
      var right = px < (x0 + x1) / 2;
      text(svg, px + (right ? 10 : -10), py + 20, op.name.split(" (")[0], "tb", { "font-size": 12, "text-anchor": right ? "start" : "end" });
      var memBound = tM > tC;
      out.textContent =
        g.name +
        tr(" (approx.: ") +
        Math.round(g.peak / 1e12) +
        tr(" TFLOP/s dense bf16, ") +
        g.bw / 1e12 +
        " TB/s " +
        g.mem +
        tr("; ridge π/β ≈ ") +
        Math.round(ridge) +
        tr(" FLOPs/byte) · ") +
        tr(op.name) +
        tr(" with ") +
        tr(op.unit) +
        " = " +
        commas(n) +
        ": " +
        fmtS(q.F) +
        tr(" FLOPs, ") +
        fmtB(q.B) +
        tr(" moved (") +
        tr(q.note) +
        "), I ≈ " +
        fmtS(I) +
        " · " +
        (memBound ? tr("memory-bound") : tr("compute-bound")) +
        tr(": attainable min(π, β·I) ≈ ") +
        fmtS(att / 1e12) +
        tr(" TFLOP/s (") +
        H.pct(att / g.peak) +
        tr(" of peak) · time ≈ max(F/π, B/β) = ") +
        fmtT(T) +
        (T < 1e-5 ? tr(" (at this size the few µs of kernel-launch overhead dominate, which the roofline ignores)") : "") +
        tr(". Real kernels reach roughly 50–80% of the roof. Dashed: the FP32 roof without Tensor Cores; thin grey: the other GPUs.");
    }
    draw();
  });

  // ---------- parallelism: memory per GPU ----------
  var STRATS = [
    ["ddp", "data parallel (DDP)"],
    ["zero1", "ZeRO-1 (shard optimizer)"],
    ["zero2", "ZeRO-2 (+ gradients)"],
    ["zero3", "ZeRO-3 / FSDP (+ weights)"],
    ["tp", "tensor parallel"],
    ["pp", "pipeline parallel"],
  ];
  function pfmt(v) {
    return v >= 100 ? commas(v) : stripE(v.toPrecision(3));
  }
  window.NBWidgets.register("parallelism", function (root, c) {
    var lp = Math.log((c.params_b > 0 ? c.params_b : 7) * 1e9) / Math.LN10;
    var lg = Math.round(Math.log(c.gpus > 0 ? c.gpus : 8) / Math.LN2);
    var strat = "zero3",
      ckpt = !!c.checkpointing;
    STRATS.forEach(function (s) {
      if (s[0] === c.strategy) strat = c.strategy;
    });
    var box = H.controls(root);
    H.slider(box, {
      label: "model size",
      min: 8,
      max: 12,
      step: 0.01,
      value: Math.max(8, Math.min(12, lp)),
      fmt: function (v) {
        return pfmt(Math.pow(10, v - 9)) + tr("B params");
      },
      oninput: function (v) {
        lp = v;
        draw();
      },
    });
    H.slider(box, {
      label: "GPUs",
      min: 0,
      max: 10,
      step: 1,
      value: Math.max(0, Math.min(10, lg)),
      fmt: function (v) {
        return String(Math.pow(2, v));
      },
      oninput: function (v) {
        lg = v;
        draw();
      },
    });
    select(box, "strategy", STRATS, strat, function (v) {
      strat = v;
      draw();
    });
    H.toggle(box, "activation checkpointing (store only each layer’s input, recompute the rest)", ckpt, function (v) {
      ckpt = v;
      draw();
    });
    var Wd = 540,
      Hd = 200,
      x0 = 150,
      x1 = 525,
      GPU = 80e9,
      seq = 4096;
    var svg = H.makeSvg(root, Wd, Hd, "memory per GPU by parallelism strategy");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var N = Math.pow(10, lp),
        p = Math.pow(2, lg);
      // shape: N ≈ 12·L·d² with d ≈ 128·L
      var L = Math.max(1, Math.round(Math.pow(N / (12 * 128 * 128), 1 / 3))),
        d = Math.sqrt(N / (12 * L));
      var layer = 34 * seq * d; // bytes per layer for one 4096-token micro-batch, 16-bit, no recomputation
      var act = ckpt ? 2 * seq * d * L + layer : layer * L;
      var Wt = 2 * N,
        Gr = 2 * N,
        Op = 12 * N;
      var w = Wt,
        g = Gr,
        o = Op,
        a = act,
        formula,
        comm;
      if (strat === "ddp") {
        formula = tr("weights 2N + grads 2N + optimizer 12N (every GPU holds everything)");
        comm = tr("one all-reduce of the 2N bytes of bf16 gradients per step");
      } else if (strat === "zero1") {
        o = Op / p;
        formula = "2N + 2N + 12N/p";
        comm = tr("same traffic as DDP (reduce-scatter + all-gather = all-reduce)");
      } else if (strat === "zero2") {
        g = Gr / p;
        o = Op / p;
        formula = "2N + 2N/p + 12N/p";
        comm = tr("same traffic as DDP");
      } else if (strat === "zero3") {
        w = Wt / p;
        g = Gr / p;
        o = Op / p;
        formula = "(2N + 2N + 12N)/p";
        comm = tr("plus an all-gather of the weights in forward and backward: about 1.5× DDP traffic");
      } else if (strat === "tp") {
        w = Wt / p;
        g = Gr / p;
        o = Op / p;
        a = ckpt ? 2 * seq * d * L + (layer * (10 + 24 / p)) / 34 : (layer * L * (10 + 24 / p)) / 34;
        formula = tr("(2N + 2N + 12N)/p; activations ≈ s·d·L·(10 + 24/p) bytes (Megatron, no sequence parallelism)");
        comm = tr("all-reduces of activations inside every layer, so it needs NVLink and usually stays within one 8-GPU node") + (p > 8 ? tr(" (here it would cross nodes: slow)") : "");
      } else {
        w = Wt / p;
        g = Gr / p;
        o = Op / p;
        formula = tr("(2N + 2N + 12N)/p; with the 1F1B schedule the first stage keeps p micro-batches of L/p layers, so activations ≈ one full micro-batch");
        comm = tr("only activations pass between neighbouring stages, but GPUs idle in the pipeline bubble (p − 1)/(m + p − 1) for m micro-batches") + (p > L ? tr(" (more stages than the ") + L + tr(" layers: not possible)") : "");
      }
      var rows = [
        { name: "one GPU, no split", v: [Wt, Gr, Op, act] },
        { name: tr("per GPU, ") + p + (p > 1 ? tr(" GPUs") : " GPU"), v: [w, g, o, a] },
      ];
      var tot = rows.map(function (r) {
        return r.v[0] + r.v[1] + r.v[2] + r.v[3];
      });
      var xmax = Math.max(GPU * 1.25, tot[1] * 1.22);
      function X(b) {
        return x0 + (Math.min(b, xmax) / xmax) * (x1 - x0);
      }
      var parts = [
        { name: "weights", cls: "f1", op: 0.75 },
        { name: "grads", cls: "f1", op: 0.35 },
        { name: "optimizer", cls: "f3", op: 0.55 },
        { name: "activations", cls: "f2", op: 0.55 },
      ];
      rows.forEach(function (r, i) {
        var y = 34 + i * 56,
          acc = 0;
        text(svg, x0 - 8, y + 19, r.name, "t", { "text-anchor": "end", "font-size": 12 });
        r.v.forEach(function (b, j) {
          var xa = X(acc),
            xb = X(acc + b);
          if (xb > xa) svgEl("rect", { x: xa, y: y, width: xb - xa, height: 28, class: parts[j].cls, "fill-opacity": parts[j].op }, svg);
          acc += b;
        });
        var clipped = tot[i] > xmax;
        text(svg, clipped ? x1 - 4 : X(tot[i]) + 6, y + (clipped ? 44 : 19), (clipped ? "→ " : "") + fmtB(tot[i]), "tb", { "font-size": 12, "text-anchor": clipped ? "end" : "start" });
      });
      svgEl("line", { class: "c2 thick dash", x1: X(GPU), y1: 22, x2: X(GPU), y2: 150 }, svg);
      text(svg, X(GPU), 16, "80 GB GPU", "ts tc");
      var lx = 20;
      parts.forEach(function (pt) {
        svgEl("rect", { x: lx, y: 170, width: 12, height: 12, class: pt.cls, "fill-opacity": pt.op }, svg);
        text(svg, lx + 16, 180, pt.name, "ts");
        lx += 30 + tr(pt.name).length * 6.5;
      });
      out.textContent =
        "N = " +
        pfmt(N / 1e9) +
        tr("B parameters, mixed-precision Adam: 16 bytes per parameter (bf16 weights and grads, fp32 master copy + m + v = 12N). Per GPU: ") +
        formula +
        tr(" → weights ") +
        fmtB(w) +
        tr(", grads ") +
        fmtB(g) +
        tr(", optimizer ") +
        fmtB(o) +
        tr(", activations ") +
        fmtB(a) +
        " = " +
        fmtB(tot[1]) +
        (tot[1] <= GPU ? tr(" (fits in 80 GB)") : tr(" (does not fit in 80 GB)")) +
        tr(". Activations: one micro-batch of 4096 tokens, ≈ 34·s·d bytes per layer") +
        (ckpt ? tr(" for one layer plus 2·s·d per stored layer input") : "") +
        tr(", assuming L ≈ ") +
        L +
        tr(" layers of width d ≈ ") +
        commas(d) +
        tr(" (approximate). Communication: ") +
        comm +
        ".";
    }
    draw();
  });

  // ---------- flash-tiling: attention tile by tile ----------
  window.NBWidgets.register("flash-tiling", function (root, c) {
    var N = c.n > 0 ? c.n : 1024,
      d = c.d > 0 ? c.d : 64;
    var kb = Math.round(Math.log(c.block > 0 ? c.block : 128) / Math.LN2);
    kb = Math.max(4, Math.min(Math.log(N) / Math.LN2 - 1, kb));
    var t = 0,
      SRAM = 192 * 1024;
    var box = H.controls(root);
    H.slider(box, {
      label: "block size B =",
      min: 4,
      max: Math.min(9, Math.log(N) / Math.LN2 - 1),
      step: 1,
      value: kb,
      fmt: function (v) {
        return Math.pow(2, v) + tr(" rows");
      },
      oninput: function (v) {
        kb = v;
        t = 0;
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Step", function () {
      t = Math.min(total(), t + 1);
      draw();
    });
    H.button(btns, "Finish row", function () {
      var nb = N / Math.pow(2, kb);
      t = Math.min(total(), (Math.floor(t / nb) + 1) * nb);
      draw();
    });
    H.button(btns, "Run all", function () {
      t = total();
      draw();
    });
    H.button(btns, "Reset", function () {
      t = 0;
      draw();
    });
    function total() {
      var nb = N / Math.pow(2, kb);
      return nb * nb;
    }
    var Wd = 540,
      Hd = 340,
      gx = 44,
      gy = 52,
      G = 270,
      px = 335;
    var svg = H.makeSvg(root, Wd, Hd, "attention computed tile by tile");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var B = Math.pow(2, kb),
        nb = N / B,
        T = nb * nb,
        cs = G / nb;
      var cur = t - 1,
        ci = cur >= 0 ? Math.floor(cur / nb) : -1,
        cj = cur >= 0 ? cur % nb : -1;
      text(svg, gx + G / 2, 14, tr("keys / values: ") + nb + tr(" blocks of ") + B, "ts tc");
      text(svg, 8, gy - 8, "Q", "tb");
      // K/V strip on top, Q strip on the left
      for (var j = 0; j < nb; j++) svgEl("rect", { x: gx + j * cs, y: 22, width: cs, height: 14, class: j === cj ? "f1" : "fm", "fill-opacity": j === cj ? 0.8 : 1 }, svg);
      for (var i = 0; i < nb; i++) svgEl("rect", { x: 10, y: gy + i * cs, width: 22, height: cs, class: i === ci ? "f2" : "fm", "fill-opacity": i === ci ? 0.8 : 1 }, svg);
      svgEl("rect", { x: gx, y: gy, width: G, height: G, class: "fm" }, svg);
      // finished rows as one rect each, the current row tile by tile
      var rowsDone = Math.floor(t / nb);
      if (rowsDone > 0) svgEl("rect", { x: gx, y: gy, width: G, height: rowsDone * cs, class: "f1", "fill-opacity": 0.3 }, svg);
      var inRow = t - rowsDone * nb;
      if (inRow > 0) svgEl("rect", { x: gx, y: gy + rowsDone * cs, width: inRow * cs, height: cs, class: "f1", "fill-opacity": 0.3 }, svg);
      if (cur >= 0) {
        svgEl("rect", { x: gx + cj * cs, y: gy + ci * cs, width: cs, height: cs, class: "f2", "fill-opacity": 0.85 }, svg);
        svgEl("rect", { x: gx, y: gy + ci * cs, width: G, height: cs, class: "c2" }, svg);
      }
      if (cs >= 6)
        for (var k = 1; k < nb; k++) {
          svgEl("line", { class: "grid", x1: gx + k * cs, y1: gy, x2: gx + k * cs, y2: gy + G }, svg);
          svgEl("line", { class: "grid", x1: gx, y1: gy + k * cs, x2: gx + G, y2: gy + k * cs }, svg);
        }
      svgEl("rect", { x: gx, y: gy, width: G, height: G, class: "ax" }, svg);
      text(svg, gx + G / 2, gy + G + 18, tr("N × N scores, N = ") + commas(N) + tr(" (never stored in HBM)"), "ts tc");
      // SRAM panel
      var need = 3 * B * d * 2 + B * B * 4 + B * d * 4;
      text(svg, px, 22, "on-chip SRAM (one SM)", "tb", { "font-size": 12 });
      var lines = [tr("Q block ") + (ci >= 0 ? ci + 1 : "–") + ": " + B + " × " + d + " (bf16)", tr("K, V block ") + (cj >= 0 ? cj + 1 : "–") + ": 2 × " + B + " × " + d, tr("score tile ") + B + " × " + B + " (fp32)", "O accumulator + m, ℓ per row"];
      lines.forEach(function (L, r) {
        text(svg, px, 42 + r * 16, L, "ts");
      });
      var bw = 190,
        frac = need / SRAM;
      svgEl("rect", { x: px, y: 104, width: bw, height: 12, class: "fm" }, svg);
      svgEl("rect", { x: px, y: 104, width: bw * Math.min(1, frac), height: 12, class: frac > 1 ? "f2" : "f3", "fill-opacity": 0.7 }, svg);
      text(svg, px, 132, fmtB(need) + tr(" of ~192 KB") + (frac > 1 ? tr(": too big, spills") : ""), "ts");
      // HBM traffic
      var naive = 8 * N * d + 8 * N * N,
        tiledTot = 4 * N * d + (4 * N * N * d) / B;
      var started = Math.ceil(t / nb),
        tiledNow = started * 2 * B * d + rowsDone * 2 * B * d + t * 4 * B * d;
      var mx = Math.max(naive, tiledTot);
      text(svg, px, 164, "HBM traffic (one head)", "tb", { "font-size": 12 });
      text(svg, px, 184, tr("naive: ") + fmtB(naive), "ts");
      svgEl("rect", { x: px, y: 190, width: (bw * naive) / mx, height: 12, class: "f2", "fill-opacity": 0.6 }, svg);
      text(svg, px, 222, tr("tiled so far: ") + fmtB(tiledNow) + tr(" of ") + fmtB(tiledTot), "ts");
      svgEl("rect", { x: px, y: 228, width: (bw * tiledTot) / mx, height: 12, class: "c1 thin dash" }, svg);
      svgEl("rect", { x: px, y: 228, width: (bw * tiledNow) / mx, height: 12, class: "f1", "fill-opacity": 0.6 }, svg);
      text(svg, px, 262, "score memory in HBM:", "ts");
      text(svg, px, 278, tr("naive ") + fmtB(2 * N * N) + tr(" · tiled 0"), "ts");
      text(svg, px, 300, tr("step ") + t + tr(" of ") + T, "t");
      var msg;
      if (t === 0) msg = tr("Press Step: each step loads one K/V block into SRAM and computes one B × B tile of scores for the current Q block. ");
      else if (t === T) msg = tr("Done: every tile was computed once, the output O was written once, and no N × N matrix ever went to HBM. ");
      else
        msg =
          tr("Q block ") +
          (ci + 1) +
          tr(" × K/V block ") +
          (cj + 1) +
          tr(": scores S = QKᵀ/√dₖ for this tile, then online softmax: each row’s running max m and sum ℓ now cover keys 1…") +
          commas((cj + 1) * B) +
          tr(", the partial output is rescaled by e^(m_old − m_new) and P·V is added. ") +
          (cj === nb - 1 ? tr("Row finished: O for these ") + B + tr(" queries is divided by ℓ and written to HBM. ") : "");
      out.textContent =
        msg +
        tr("Traffic: naive ≈ 8Nd + 8N² bytes (S and P are written to HBM and read back); tiled ≈ 4Nd + 4N²d/B (Q read and O written once, K and V re-read once per Q block, an upper bound since the L2 cache absorbs some re-reads). Bigger blocks mean less traffic, until the tiles no longer fit in SRAM.");
    }
    draw();
  });
  // ---------- shared: times and links ----------
  function fmtTime(s) {
    if (s < 1e-6) return stripE((s * 1e9).toPrecision(3)) + " ns";
    if (s < 1e-3) return stripE((s * 1e6).toPrecision(3)) + " µs";
    if (s < 1) return stripE((s * 1e3).toPrecision(3)) + " ms";
    if (s < 120) return stripE(s.toPrecision(3)) + " s";
    if (s < 7200) return stripE((s / 60).toPrecision(3)) + tr(" min");
    return stripE((s / 3600).toPrecision(3)) + tr(" h");
  }
  function popcount(m) {
    var n = 0;
    while (m) {
      n += m & 1;
      m >>>= 1;
    }
    return n;
  }
  // per-direction link bandwidths (approximate peaks)
  var LINKS = [
    ["nvlink3", "NVLink, A100 (≈ 300 GB/s per direction)", 300e9],
    ["nvlink4", "NVLink, H100 (≈ 450 GB/s per direction)", 450e9],
    ["pcie4", "PCIe 4.0 x16 (≈ 32 GB/s per direction)", 32e9],
    ["ib200", "InfiniBand 200 Gb/s (≈ 25 GB/s)", 25e9],
  ];
  // gradient sizes N in GB, with the model they belong to (bf16, 2 bytes per parameter)
  var RING_N = [
    [0.25, "125M params"],
    [2, "1B params"],
    [6, "3B params"],
    [14, "7B params"],
    [26, "13B params"],
    [140, "70B params"],
  ];

  // ---------- ring-allreduce: reduce-scatter then all-gather, step by step ----------
  // config: gpus (2–8), gb (one of the RING_N sizes), link (a LINKS key)
  window.NBWidgets.register("ring-allreduce", function (root, c) {
    var p = c.gpus >= 2 && c.gpus <= 8 ? Math.round(c.gpus) : 4;
    var ni = 3;
    RING_N.forEach(function (r, i) {
      if (r[0] === c.gb) ni = i;
    });
    var lk = c.link || "nvlink3",
      t = 0;
    var box = H.controls(root);
    H.slider(box, {
      label: "GPUs in the ring",
      min: 2,
      max: 8,
      step: 1,
      value: p,
      oninput: function (v) {
        p = v;
        t = 0;
        draw();
      },
    });
    H.slider(box, {
      label: "gradient size N =",
      min: 0,
      max: RING_N.length - 1,
      step: 1,
      value: ni,
      fmt: function (v) {
        return RING_N[v][0] + " GB (" + tr(RING_N[v][1]) + ", bf16)";
      },
      oninput: function (v) {
        ni = v;
        draw();
      },
    });
    select(
      box,
      "link between neighbours",
      LINKS.map(function (l) {
        return [l[0], l[1]];
      }),
      lk,
      function (v) {
        lk = v;
        draw();
      }
    );
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Step", function () {
      t = Math.min(2 * (p - 1), t + 1);
      draw();
    });
    H.button(btns, "Back", function () {
      t = Math.max(0, t - 1);
      draw();
    });
    H.button(btns, "Run all", function () {
      t = 2 * (p - 1);
      draw();
    });
    H.button(btns, "Reset", function () {
      t = 0;
      draw();
    });
    var Wd = 540;
    var svg = H.makeSvg(root, Wd, 330, "ring all-reduce on a few GPUs, chunk by chunk");
    var out = H.readout(root);
    var LET = "abcdefgh";
    // the chunk GPU i sends at step s (0-based): reduce-scatter for s < p − 1, then all-gather
    function sendChunk(i, s) {
      var k = s < p - 1 ? i - s : i + 1 - (s - (p - 1));
      return ((k % p) + p) % p;
    }
    // mask[i][ch]: bit k is set when GPU k's values are summed into GPU i's copy of chunk ch
    function state(steps) {
      var mask = [],
        i,
        ch;
      for (i = 0; i < p; i++) {
        mask.push([]);
        for (ch = 0; ch < p; ch++) mask[i].push(1 << i);
      }
      for (var s = 0; s < steps; s++) {
        var prev = mask.map(function (r) {
          return r.slice();
        });
        for (i = 0; i < p; i++) {
          var j = (i + 1) % p;
          ch = sendChunk(i, s);
          mask[j][ch] = s < p - 1 ? prev[j][ch] | prev[i][ch] : prev[i][ch];
        }
      }
      return mask;
    }
    function draw() {
      clear(svg);
      var S = 2 * (p - 1),
        full = (1 << p) - 1,
        mask = state(t);
      var N = RING_N[ni][0] * 1e9,
        beta = LINKS[0][2];
      LINKS.forEach(function (l) {
        if (l[0] === lk) beta = l[2];
      });
      var cw = 34,
        rh = 26,
        gx = 64,
        gy = 50;
      var yL = gy + p * rh + 16,
        yB = yL + 34,
        Hd = yB + 70;
      svg.setAttribute("viewBox", "0 0 " + Wd + " " + Hd);
      var phase;
      if (t === 0) phase = tr("start: each GPU holds only its own gradient");
      else if (t < p - 1) phase = tr("reduce-scatter, step ") + t + tr(" of ") + (p - 1);
      else if (t === p - 1) phase = tr("reduce-scatter done: each GPU owns one complete chunk");
      else if (t < S) phase = tr("all-gather, step ") + (t - p + 1) + tr(" of ") + (p - 1);
      else phase = tr("all-reduce done: every GPU has the full sum");
      text(svg, 10, 18, phase, "tb", { "font-size": 13 });
      for (var ch = 0; ch < p; ch++) text(svg, gx + ch * cw + cw / 2, gy - 8, LET[ch], "ts tc");
      for (var i = 0; i < p; i++) {
        var y = gy + i * rh;
        text(svg, 10, y + rh / 2 + 3, "GPU " + i, "ts");
        for (ch = 0; ch < p; ch++) {
          var m = mask[i][ch],
            k = popcount(m),
            done = m === full;
          var op = done ? 0.85 : p > 2 ? 0.2 + (0.55 * (k - 1)) / (p - 2) : 0.2;
          svgEl("rect", { x: gx + ch * cw, y: y, width: cw - 2, height: rh - 2, class: done ? "f3" : "f1", "fill-opacity": op.toFixed(2) }, svg);
          text(svg, gx + ch * cw + cw / 2 - 1, y + rh / 2 + 3, String(k), "ts tc");
        }
        if (t < S) {
          var sc = sendChunk(i, t);
          svgEl("rect", { x: gx + sc * cw, y: y, width: cw - 2, height: rh - 2, class: "c2 thick" }, svg);
          text(
            svg,
            gx + p * cw + 8,
            y + rh / 2 + 3,
            tr("sends ") + LET[sc] + " → GPU " + ((i + 1) % p) + (t < p - 1 ? tr(", which adds it") : tr(", which copies it")),
            "ts"
          );
        }
      }
      text(svg, 10, yL, "number = how many GPUs’ values are summed in that copy · green = the complete sum", "ts");
      text(svg, 10, yL + 14, "orange outline = the chunk each GPU sends in the next step", "ts");
      // bytes and time: ring against the naive gather-to-GPU-0
      var ringBytes = (S * N) / p,
        ringT = ringBytes / beta,
        naiveT = (2 * (p - 1) * N) / beta;
      var bx = 150,
        bw = 200,
        sc2 = bw / naiveT;
      text(svg, 10, yB + 12, "ring, every GPU", "t");
      svgEl("rect", { x: bx, y: yB, width: Math.max(1, ringT * sc2), height: 16, class: "c3 thin dash" }, svg);
      if (t > 0) svgEl("rect", { x: bx, y: yB, width: Math.max(1, (t / S) * ringT * sc2), height: 16, class: "f3", "fill-opacity": 0.7 }, svg);
      text(svg, bx + ringT * sc2 + 6, yB + 12, fmtTime(ringT) + " (" + fmtB(ringBytes) + tr(" out, the same in") + ")", "ts");
      text(svg, 10, yB + 42, "naive, via GPU 0", "t");
      svgEl("rect", { x: bx, y: yB + 30, width: bw, height: 16, class: "f2", "fill-opacity": 0.6 }, svg);
      text(svg, bx + bw + 6, yB + 42, fmtTime(naiveT) + " (" + fmtB((p - 1) * N) + tr(" in, then out") + ")", "ts");
      var msg;
      if (t === 0)
        msg =
          tr("Each GPU’s gradient is cut into ") +
          p +
          tr(" chunks of N/p. Press Step: every GPU sends one chunk to its right-hand neighbour, all at the same time. ");
      else if (t < p - 1)
        msg = tr(
          "Reduce-scatter: each GPU added the chunk it received into its own copy, so a chunk travelling around the ring picks up one more GPU at every hop. "
        );
      else if (t === p - 1)
        msg = tr(
          "After p − 1 steps each GPU holds the complete sum of one chunk (green). The all-gather now passes the finished chunks around the ring, copying instead of adding. "
        );
      else if (t < S) msg = tr("All-gather: the received chunks are complete sums, so they are copied, not added. ");
      else msg = tr("Done in 2(p − 1) steps: every GPU holds the sum of all gradients. ");
      out.textContent =
        msg +
        tr("Every step each GPU sends N/p = ") +
        fmtB(N / p) +
        tr(" and receives the same, all links busy at once. Per GPU so far: ") +
        fmtB((t * N) / p) +
        tr(" of 2(p − 1)/p · N = ") +
        fmtB(ringBytes) +
        tr(", which takes ≈ ") +
        fmtTime(ringT) +
        tr(" at ") +
        fmtB(beta) +
        tr("/s. The naive way, everyone sends to GPU 0 and it sends the sum back, pushes (p − 1)·N = ") +
        fmtB((p - 1) * N) +
        tr(" into GPU 0 and the same out again: ≈ ") +
        fmtTime(naiveT) +
        tr(", p times slower, and worse with every GPU added. Bandwidth only: the per-message latency is ignored.");
    }
    draw();
  });

  // ---------- dp-step: one data-parallel step, compute against the gradient all-reduce ----------
  // config: params_b (one of DP_MODELS), gpus, micro (sequences per GPU), accum, gpu ("a100" | "h100"), net (GB/s per GPU), overlap
  var DP_MODELS = [0.125, 0.35, 1, 3, 7, 13, 34, 70, 175];
  var DP_GPUS = [
    ["a100", "A100 (312 TFLOP/s bf16, NVLink 300 GB/s)", 312e12, 300e9],
    ["h100", "H100 SXM (989 TFLOP/s bf16, NVLink 450 GB/s)", 989e12, 450e9],
  ];
  var DP_NETS = [
    ["12.5", "100 Gb/s per GPU (12.5 GB/s)"],
    ["25", "200 Gb/s per GPU (25 GB/s)"],
    ["50", "400 Gb/s per GPU (50 GB/s)"],
  ];
  window.NBWidgets.register("dp-step", function (root, c) {
    var mi = 4;
    DP_MODELS.forEach(function (v, i) {
      if (v === c.params_b) mi = i;
    });
    var lg = Math.max(0, Math.min(10, Math.round(Math.log(c.gpus > 0 ? c.gpus : 8) / Math.LN2)));
    var mb = c.micro >= 1 ? Math.min(32, Math.round(c.micro)) : 4,
      acc = c.accum >= 1 ? Math.min(16, Math.round(c.accum)) : 1;
    var gk = c.gpu === "h100" ? "h100" : "a100",
      net = c.net ? String(c.net) : "25",
      overlap = !!c.overlap;
    var SEQ = 4096,
      MFU = 0.4;
    var box = H.controls(root);
    H.slider(box, {
      label: "model size",
      min: 0,
      max: DP_MODELS.length - 1,
      step: 1,
      value: mi,
      fmt: function (v) {
        return DP_MODELS[v] + tr("B params");
      },
      oninput: function (v) {
        mi = v;
        draw();
      },
    });
    H.slider(box, {
      label: "GPUs",
      min: 0,
      max: 10,
      step: 1,
      value: lg,
      fmt: function (v) {
        return commas(Math.pow(2, v));
      },
      oninput: function (v) {
        lg = v;
        draw();
      },
    });
    H.slider(box, {
      label: "sequences per GPU (4,096 tokens each)",
      min: 1,
      max: 32,
      step: 1,
      value: mb,
      oninput: function (v) {
        mb = v;
        draw();
      },
    });
    H.slider(box, {
      label: "gradient accumulation steps",
      min: 1,
      max: 16,
      step: 1,
      value: acc,
      oninput: function (v) {
        acc = v;
        draw();
      },
    });
    select(
      box,
      "GPU",
      DP_GPUS.map(function (g) {
        return [g[0], g[1]];
      }),
      gk,
      function (v) {
        gk = v;
        draw();
      }
    );
    select(box, "network between servers", DP_NETS, net, function (v) {
      net = v;
      draw();
    });
    H.toggle(box, "overlap the all-reduce with the last backward pass", overlap, function (v) {
      overlap = v;
      draw();
    });
    var Wd = 540,
      Hd = 150,
      x0 = 100,
      x1 = 470;
    var svg = H.makeSvg(root, Wd, Hd, "timeline of one data-parallel training step");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var g = DP_GPUS[gk === "h100" ? 1 : 0],
        N = DP_MODELS[mi] * 1e9,
        p = Math.pow(2, lg),
        bnet = parseFloat(net) * 1e9;
      var tok = mb * acc * SEQ,
        F = 6 * N * tok,
        C = F / (MFU * g[2]),
        Cmb = C / acc,
        G = 2 * N;
      var A = 0,
        inNode = 0,
        across = 0,
        nodes = p / 8;
      if (p > 1 && p <= 8) A = (2 * (p - 1) * G) / p / g[3];
      else if (p > 8) {
        inNode = (2 * (7 / 8) * G) / g[3];
        across = (2 * (nodes - 1) * (G / 8)) / nodes / bnet;
        A = inNode + across;
      }
      var start = overlap ? C - (2 / 3) * Cmb : C,
        step = Math.max(C, start + A);
      var sc = (x1 - x0) / step;
      text(svg, 10, 16, tr("one optimizer step: ") + fmtTime(step), "tb", { "font-size": 13 });
      text(svg, 10, 46, "compute", "t");
      text(svg, 10, 82, "all-reduce", "t");
      for (var k = 0; k < acc; k++) {
        var a = x0 + k * Cmb * sc;
        svgEl("rect", { x: a, y: 32, width: (Cmb / 3) * sc, height: 20, class: "f1", "fill-opacity": 0.8 }, svg);
        svgEl("rect", { x: a + (Cmb / 3) * sc, y: 32, width: ((2 * Cmb) / 3) * sc, height: 20, class: "f1", "fill-opacity": 0.4 }, svg);
      }
      if (A > 0) {
        svgEl("rect", { x: x0 + start * sc, y: 68, width: Math.max(1.5, A * sc), height: 20, class: "f2", "fill-opacity": 0.75 }, svg);
        text(svg, Math.min(x0 + (start + A) * sc + 5, x1 + 4), 82, fmtTime(A), "ts");
      } else text(svg, x0, 82, "none: a single GPU has nothing to exchange", "ts");
      text(svg, x0 + C * sc + 5, 46, fmtTime(C), "ts");
      svgEl("line", { class: "ax", x1: x0, y1: 100, x2: x1, y2: 100 }, svg);
      text(svg, x0, 114, "0", "ts tc");
      text(svg, x1, 114, fmtTime(step), "ts tc");
      var lx = 10;
      [
        ["forward", "f1", 0.8],
        ["backward", "f1", 0.4],
        ["gradient all-reduce", "f2", 0.75],
      ].forEach(function (it) {
        svgEl("rect", { x: lx, y: 130, width: 12, height: 12, class: it[1], "fill-opacity": it[2] }, svg);
        text(svg, lx + 16, 140, it[0], "ts");
        lx += 30 + tr(it[0]).length * 6;
      });
      var commShare = (step - C) / step,
        seqs = p * mb * acc;
      var how;
      if (p === 1) how = tr("none with one GPU");
      else if (p <= 8) how = tr("a ring inside one server over NVLink, 2(p − 1)/p × 2N / β ≈ ") + fmtTime(A);
      else
        how =
          tr("hierarchical: reduce-scatter and all-gather inside each 8-GPU server over NVLink (") +
          fmtTime(inNode) +
          tr("), and an all-reduce of the 1/8-size chunks across the ") +
          commas(nodes) +
          tr(" servers over the network (") +
          fmtTime(across) +
          tr("), ≈ ") +
          fmtTime(A) +
          tr(" in total");
      out.textContent =
        tr("Compute per GPU: 6 × N × tokens = 6 × ") +
        DP_MODELS[mi] +
        "B × " +
        commas(tok) +
        " = " +
        fmtS(F) +
        tr(" FLOPs, ≈ ") +
        fmtTime(C) +
        tr(" at 40% of the GPU’s peak. Gradient all-reduce of 2N = ") +
        fmtB(G) +
        tr(" of bf16 gradients: ") +
        how +
        tr(". Exposed communication: ") +
        H.pct(commShare) +
        tr(" of the step") +
        (overlap && A > 0 ? tr(" (only the part not hidden under the last backward pass)") : "") +
        tr(". Global batch = GPUs × sequences per GPU × accumulation steps = ") +
        commas(p) +
        " × " +
        mb +
        " × " +
        acc +
        " = " +
        commas(seqs) +
        tr(" sequences = ") +
        commas(seqs * SEQ) +
        tr(" tokens") +
        (seqs * SEQ >= 4e6 ? tr(" (very large: past the critical batch size, bigger batches stop saving steps)") : "") +
        tr("; throughput ≈ ") +
        commas((p * tok) / step) +
        tr(" tokens/s.") +
        (16 * N > 80e9
          ? tr(" Memory is not checked here: plain DDP would need 16N = ") +
            fmtB(16 * N) +
            tr(" per GPU, more than 80 GB, so this model needs ZeRO/FSDP.")
          : "");
    }
    draw();
  });

  // ---------- batching: static against continuous batching of decode requests ----------
  // config: slots, lengths (decode steps per request), gap (mean steps between arrivals, 0 = all waiting at the start)
  window.NBWidgets.register("batching", function (root, c) {
    var B = c.slots >= 1 && c.slots <= 8 ? Math.round(c.slots) : 4;
    var lens = (c.lengths && c.lengths.length ? c.lengths : [6, 3, 8, 4, 5, 3, 4, 2]).slice(0, 24).map(function (v) {
      return Math.max(1, Math.min(40, Math.round(v)));
    });
    var nReq = lens.length,
      maxLen = Math.max(2, Math.max.apply(null, lens)),
      gap = c.gap > 0 ? Math.min(8, c.gap) : 0,
      seed = 1,
      arrivals = [];
    var LET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    function regen() {
      var r = H.rng(seed * 7919 + nReq * 31 + maxLen);
      lens = [];
      for (var i = 0; i < nReq; i++) lens.push(1 + Math.floor(r() * maxLen));
    }
    function arrive() {
      var r = H.rng(seed * 104729 + 17),
        tt = 0;
      arrivals = [];
      for (var i = 0; i < nReq; i++) {
        arrivals.push(Math.floor(tt));
        tt += gap > 0 ? -Math.log(1 - r()) * gap : 0;
      }
    }
    arrive();
    var box = H.controls(root);
    H.slider(box, {
      label: "batch slots",
      min: 1,
      max: 8,
      step: 1,
      value: B,
      oninput: function (v) {
        B = v;
        draw();
      },
    });
    H.slider(box, {
      label: "requests",
      min: 4,
      max: 24,
      step: 1,
      value: nReq,
      oninput: function (v) {
        nReq = v;
        regen();
        arrive();
        draw();
      },
    });
    H.slider(box, {
      label: "longest output (decode steps)",
      min: 2,
      max: 40,
      step: 1,
      value: maxLen,
      oninput: function (v) {
        maxLen = v;
        regen();
        draw();
      },
    });
    H.slider(box, {
      label: "mean gap between arrivals (steps)",
      min: 0,
      max: 8,
      step: 0.5,
      value: gap,
      fmt: function (v) {
        return v === 0 ? tr("0: all waiting at the start") : String(v);
      },
      oninput: function (v) {
        gap = v;
        arrive();
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "New random requests", function () {
      seed++;
      regen();
      arrive();
      draw();
    });
    var Wd = 540;
    var svg = H.makeSvg(root, Wd, 300, "static and continuous batching of requests on batch slots");
    var out = H.readout(root);
    function runStatic() {
      var res = [],
        t = 0,
        next = 0;
      while (next < nReq) {
        if (arrivals[next] > t) t = arrivals[next];
        var m = 0,
          k = 0;
        while (next < nReq && k < B && arrivals[next] <= t) {
          res[next] = { slot: k, start: t, end: t + lens[next] };
          m = Math.max(m, lens[next]);
          next++;
          k++;
        }
        t += m;
      }
      return res;
    }
    function runCont() {
      var res = [],
        free = [],
        next = 0,
        t = 0,
        k;
      for (k = 0; k < B; k++) free.push(0);
      while (next < nReq) {
        for (k = 0; k < B && next < nReq; k++) {
          if (free[k] <= t && arrivals[next] <= t) {
            res[next] = { slot: k, start: t, end: t + lens[next] };
            free[k] = t + lens[next];
            next++;
          }
        }
        t++;
      }
      return res;
    }
    function stats(res) {
      var end = 0,
        wait = 0,
        busy = 0;
      res.forEach(function (r, i) {
        end = Math.max(end, r.end);
        wait += r.start - arrivals[i];
        busy += lens[i];
      });
      return { end: end, wait: wait / nReq, busy: busy, util: busy / (B * end) };
    }
    function draw() {
      clear(svg);
      var rs = runStatic(),
        rc = runCont(),
        ss = stats(rs),
        sc = stats(rc);
      var rh = Math.max(11, Math.min(20, Math.floor(110 / B))),
        gx = 56,
        gw = 410,
        px = gw / Math.max(ss.end, sc.end);
      var y1 = 30,
        y2 = y1 + B * rh + 34,
        Hd = y2 + B * rh + 26;
      svg.setAttribute("viewBox", "0 0 " + Wd + " " + Hd);
      function panel(res, st, y0, title) {
        text(svg, 10, y0 - 9, title, "tb", { "font-size": 12 });
        for (var k = 0; k < B; k++) {
          svgEl("rect", { x: gx, y: y0 + k * rh, width: st.end * px, height: rh - 2, class: "fm" }, svg);
          if (rh >= 14) text(svg, 10, y0 + k * rh + rh / 2 + 3, tr("slot ") + (k + 1), "ts");
        }
        res.forEach(function (r, i) {
          var w = lens[i] * px - 1;
          svgEl(
            "rect",
            {
              x: gx + r.start * px + 0.5,
              y: y0 + r.slot * rh,
              width: Math.max(0.5, w),
              height: rh - 2,
              class: i % 2 ? "f3" : "f1",
              "fill-opacity": 0.55,
            },
            svg
          );
          if (w >= 9 && rh >= 12) text(svg, gx + r.start * px + w / 2 + 0.5, y0 + r.slot * rh + rh / 2 + 3, LET[i], "ts tc");
        });
        text(svg, gx + st.end * px + 6, y0 + (B * rh) / 2 + 4, st.end + tr(" steps"), "ts");
      }
      panel(rs, ss, y1, "Static batching: a batch runs until its longest request ends");
      panel(rc, sc, y2, "Continuous batching: a finished request leaves, a waiting one joins");
      text(svg, gx, Hd - 6, "grey = an idle slot · each step = one decode forward pass of the whole batch", "ts");
      var tot = 0;
      lens.forEach(function (l) {
        tot += l;
      });
      var lmin = Math.min.apply(null, lens),
        lmax = Math.max.apply(null, lens);
      out.textContent =
        nReq +
        tr(" requests needing ") +
        tot +
        tr(" decode steps in all (lengths ") +
        lmin +
        tr(" to ") +
        lmax +
        ")" +
        (gap > 0 ? tr(", one arriving every ") + gap + tr(" steps on average") : tr(", all waiting at the start")) +
        tr(". Static: ") +
        ss.end +
        tr(" steps, ") +
        H.pct(ss.util) +
        tr(" of slot-steps busy, a request waits ") +
        ss.wait.toFixed(1) +
        tr(" steps on average before it starts. Continuous: ") +
        sc.end +
        tr(" steps, ") +
        H.pct(sc.util) +
        tr(" busy, average wait ") +
        sc.wait.toFixed(1) +
        tr(
          " steps. A decode step costs about the same however many slots are busy (it is memory-bound), so every grey cell is throughput thrown away."
        ) +
        (gap > 0 ? tr(" Here a static batch starts with whatever has arrived; a server that waits to fill the batch would do worse.") : "");
    }
    draw();
  });

  // ---------- logsumexp: naive against max-shifted softmax in a chosen float format ----------
  // config: format (fp64 | fp32 | bf16 | fp16), max (largest logit, one of LSE_M), gap (spacing, one of LSE_D), k (2–5 logits)
  var LSE_M = [
    -1000, -746, -744, -500, -104, -103, -93, -92, -50, -18, -17, -10, -5, -2, -1, 0, 1, 2, 5, 8, 10, 11, 12, 20, 50, 88, 89, 100, 200, 500, 709, 710,
    1002,
  ];
  var LSE_D = [0, 0.5, 1, 2, 5, 10, 20, 50, 100];
  var FP64 = { key: "fp64", name: "fp64", max: Number.MAX_VALUE, minSub: 5e-324 };
  window.NBWidgets.register("logsumexp", function (root, c) {
    var fk = c.format === "fp64" ? "fp64" : fmtKey(c.format) || "fp32";
    if (fk === "e4m3" || fk === "e5m2") fk = "fp16";
    var mi = LSE_M.indexOf(c.max),
      di = LSE_D.indexOf(c.gap === undefined ? 1 : c.gap),
      K = c.k >= 2 && c.k <= 5 ? Math.round(c.k) : 3;
    if (mi < 0) mi = LSE_M.indexOf(12);
    if (di < 0) di = 2;
    var box = H.controls(root);
    select(
      box,
      "format",
      [
        ["fp64", "fp64 (float64)"],
        ["fp32", "fp32 (float32)"],
        ["bf16", "bf16"],
        ["fp16", "fp16 (float16)"],
      ],
      fk,
      function (v) {
        fk = v;
        draw();
      }
    );
    H.slider(box, {
      label: "largest logit m =",
      min: 0,
      max: LSE_M.length - 1,
      step: 1,
      value: mi,
      fmt: function (v) {
        return String(LSE_M[v]).replace("-", "−");
      },
      oninput: function (v) {
        mi = v;
        draw();
      },
    });
    H.slider(box, {
      label: "spacing between logits",
      min: 0,
      max: LSE_D.length - 1,
      step: 1,
      value: di,
      fmt: function (v) {
        return String(LSE_D[v]);
      },
      oninput: function (v) {
        di = v;
        draw();
      },
    });
    var Wd = 540;
    var svg = H.makeSvg(root, Wd, 44 + K * 22 + 78, "softmax computed naively and with the max shift");
    var out = H.readout(root);
    function fmtOf() {
      return fk === "fp64" ? FP64 : FMT[fk];
    }
    function R(x) {
      return fk === "fp64" ? x : roundTo(x, FMT[fk]).v;
    }
    function bad(v) {
      return v !== v || !isFinite(v);
    }
    function draw() {
      clear(svg);
      var f = fmtOf(),
        m = LSE_M[mi],
        d = LSE_D[di];
      var exact = [],
        z = [],
        i;
      for (i = 0; i < K; i++) exact.push(m - d * (K - 1 - i));
      z = exact.map(R);
      // naive: exp, sum, divide, all rounded to the format
      var e = z.map(function (v) {
        return R(Math.exp(v));
      });
      var S = 0;
      e.forEach(function (v) {
        S = R(S + v);
      });
      var p = e.map(function (v) {
        return R(v / S);
      });
      var lseN = R(Math.log(S)),
        ceN = R(-Math.log(p[0]));
      // shifted
      var mx = Math.max.apply(null, z);
      var sh = z.map(function (v) {
        return R(v - mx);
      });
      var e2 = sh.map(function (v) {
        return R(Math.exp(v));
      });
      var S2 = 0;
      e2.forEach(function (v) {
        S2 = R(S2 + v);
      });
      var p2 = e2.map(function (v) {
        return R(v / S2);
      });
      var lseS = R(mx + R(Math.log(S2))),
        ceS = R(lseS - z[0]);
      // exact, in double precision from the unrounded logits
      var S3 = 0;
      exact.forEach(function (v) {
        S3 += Math.exp(v - m);
      });
      var p3 = exact.map(function (v) {
        return Math.exp(v - m) / S3;
      });
      var lseX = m + Math.log(S3),
        ceX = lseX - exact[0];
      var cols = [
        { x: 90, h: "z", v: z },
        { x: 158, h: "eᶻ", v: e, s: S },
        { x: 226, h: "p", v: p, ok: true },
        { x: 304, h: "z − m", v: sh },
        { x: 372, h: "e^(z − m)", v: e2, s: S2 },
        { x: 440, h: "p", v: p2, ok: true },
        { x: 506, h: "p", v: p3 },
      ];
      var H0 = 44 + K * 22 + 78;
      svg.setAttribute("viewBox", "0 0 " + Wd + " " + H0);
      text(svg, 192, 16, "naive", "tb tc", { "font-size": 12 });
      text(svg, 372, 16, "max-shifted", "tb tc", { "font-size": 12 });
      text(svg, 506, 16, "exact", "tb tc", { "font-size": 12 });
      svgEl("line", { class: "grid", x1: 265, y1: 6, x2: 265, y2: 64 + (K + 1) * 22 }, svg);
      svgEl("line", { class: "grid", x1: 474, y1: 6, x2: 474, y2: 64 + (K + 1) * 22 }, svg);
      cols.forEach(function (col) {
        text(svg, col.x, 36, col.h, "ts tc");
      });
      var cw = 62,
        y0 = 44;
      for (i = 0; i < K; i++) {
        var y = y0 + i * 22;
        text(svg, 10, y + 15, "z" + "₁₂₃₄₅"[i], "ts");
        cols.forEach(function (col, ci) {
          var v = col.v[i],
            w = ci === 6 ? 56 : cw;
          var isBad = bad(v);
          svgEl("rect", { x: col.x - w / 2, y: y, width: w, height: 20, class: isBad ? "c2 thick" : col.ok && !bad(v) ? "c3" : "cm thin" }, svg);
          text(svg, col.x, y + 14, fmtS(v, ci === 6 ? 3 : 4), "t tc", { "font-size": 11 });
        });
      }
      var ys = y0 + K * 22;
      text(svg, 10, ys + 15, "sum", "ts");
      [cols[1], cols[4]].forEach(function (col) {
        svgEl("rect", { x: col.x - cw / 2, y: ys, width: cw, height: 20, class: bad(col.s) ? "c2 thick" : "cm thin" }, svg);
        text(svg, col.x, ys + 14, fmtS(col.s, 4), "t tc", { "font-size": 11 });
      });
      var yt = ys + 48;
      text(
        svg,
        10,
        yt,
        tr("LSE(z): naive log Σeᶻ = ") + fmtS(lseN, 6) + tr(" · shifted m + log Σe^(z − m) = ") + fmtS(lseS, 6) + tr(" · exact ") + fmtS(lseX, 6),
        "ts"
      );
      text(
        svg,
        10,
        yt + 18,
        tr("loss, true class z₁: naive −log p₁ = ") + fmtS(ceN, 5) + tr(" · shifted LSE − z₁ = ") + fmtS(ceS, 5) + tr(" · exact ") + fmtS(ceX, 5),
        "ts"
      );
      // explanation
      var over = Math.log(f.max),
        under = Math.log(f.minSub) - Math.LN2;
      var why;
      var anyInf = e.some(function (v) {
        return v === Infinity;
      });
      var allZero = e.every(function (v) {
        return v === 0;
      });
      if (anyInf) why = tr("Naive: eᶻ overflows to inf, and inf / inf = nan. ");
      else if (S === Infinity)
        why = tr("Naive: every eᶻ fits, but their sum overflows to inf, so the probabilities become 0 (or nan) and the loss −log 0 = inf. ");
      else if (allZero) why = tr("Naive: every eᶻ underflows to 0, and 0 / 0 = nan. ");
      else if (bad(ceN))
        why = tr("Naive: p₁ underflows to 0, so −log p₁ = inf, while the shifted LSE − z₁ stays finite. Never form p and then take its log. ");
      else why = tr("Here both ways work. ");
      var rounded = z.some(function (v, j) {
        return v !== exact[j];
      });
      out.textContent =
        why +
        tr("The shifted version never fails: its largest exponent is e⁰ = 1, so nothing overflows and the sum is at least 1. In ") +
        f.name +
        tr(", eˣ overflows above x ≈ ") +
        fmtS(over, 4) +
        tr(" and rounds to 0 below x ≈ ") +
        fmtS(under, 4) +
        "." +
        (rounded
          ? tr(" The logits themselves are rounded in ") +
            f.name +
            " (" +
            exact
              .map(function (v) {
                return fmtS(v, 6);
              })
              .join(", ") +
            " → " +
            z
              .map(function (v) {
                return fmtS(v, 6);
              })
              .join(", ") +
            tr("), so even the exact softmax of the stored values differs from the last column.")
          : "") +
        tr(" Every intermediate result is rounded to the format, as if the whole computation ran in it.");
    }
    draw();
  });

  // ---------- data-movement: time to move a payload through each level of the memory hierarchy ----------
  // config: bytes (payload size), latency (include the fixed latency, default true)
  // A100 80GB SXM, approximate. Latencies are assumed round numbers.
  var LEVELS = [
    {
      name: "registers",
      bw: 117e12,
      lat: 0.7e-9,
      cap: 27e6,
      note: "≈ 117 TB/s, counting only the operands of the FP32 units: 108 SMs × 64 FMAs × 3 × 4 B per clock at 1.41 GHz",
    },
    { name: "shared memory / L1", bw: 19.5e12, lat: 21e-9, cap: 20e6 },
    { name: "HBM", bw: 2.0e12, lat: 425e-9, cap: 80e9 },
    { name: "another GPU (NVLink)", bw: 300e9, lat: 3e-6, cap: 80e9 },
    { name: "host memory (PCIe 4.0)", bw: 32e9, lat: 5e-6, cap: 1e12 },
    { name: "another server (network)", bw: 25e9, lat: 10e-6, cap: 0 },
  ];
  var PAYLOADS = [
    ["32768", "a 128 × 128 bf16 tile (32,768 bytes)"],
    ["25000000", "a 25 MB DDP gradient bucket"],
    ["2147483648", "KV cache of a 4,096-token sequence, 7B model (2.15 GB)"],
    ["3500000000", "7B weights in int4 (3.5 GB)"],
    ["14000000000", "7B weights in bf16 (14 GB)"],
    ["112000000000", "7B training state, mixed-precision Adam (112 GB)"],
    ["custom", "(set by the slider)"],
  ];
  window.NBWidgets.register("data-movement", function (root, c) {
    var bytes = c.bytes > 0 ? c.bytes : 14e9,
      useLat = c.latency === undefined ? true : !!c.latency;
    var preset = "custom";
    PAYLOADS.forEach(function (pl) {
      if (Number(pl[0]) === bytes) preset = pl[0];
    });
    var box = H.controls(root);
    var sel = select(box, "payload", PAYLOADS, preset, function (v) {
      if (v === "custom") return;
      bytes = Number(v);
      setSlider(sl, Math.log(bytes) / Math.LN10, fmtB(bytes));
      draw();
    });
    var sl = H.slider(box, {
      label: "bytes moved",
      min: 2,
      max: 11.5,
      step: 0.05,
      value: Math.log(bytes) / Math.LN10,
      fmt: function (v) {
        return fmtB(Math.pow(10, v));
      },
      oninput: function (v) {
        bytes = Math.pow(10, v);
        sel.value = "custom";
        draw();
      },
    });
    setSlider(sl, Math.log(bytes) / Math.LN10, fmtB(bytes));
    H.toggle(box, "include the fixed latency of each transfer", useLat, function (v) {
      useLat = v;
      draw();
    });
    var Wd = 540,
      x0 = 176,
      x1 = 470,
      lt0 = -9,
      lt1 = 2,
      rh = 30,
      y0 = 30;
    var Hd = y0 + LEVELS.length * rh + 40;
    var svg = H.makeSvg(root, Wd, Hd, "time to move the same bytes at each level of the memory hierarchy");
    var out = H.readout(root);
    function X(s) {
      var l = Math.log(s) / Math.LN10;
      return x0 + ((Math.max(lt0, Math.min(lt1, l)) - lt0) / (lt1 - lt0)) * (x1 - x0);
    }
    function draw() {
      clear(svg);
      var labs = ["1 ns", "10 ns", "100 ns", "1 µs", "10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s", "10 s", "100 s"];
      for (var e = lt0; e <= lt1; e++) {
        var x = X(Math.pow(10, e));
        svgEl("line", { class: "grid", x1: x, y1: y0 - 6, x2: x, y2: y0 + LEVELS.length * rh }, svg);
        if ((e - lt0) % 2 === 0 || e === lt1) text(svg, x, y0 + LEVELS.length * rh + 14, labs[e - lt0], "ts tc");
      }
      text(svg, 10, 16, tr("moving ") + fmtB(bytes) + tr(" (log time axis)"), "tb", { "font-size": 13 });
      var times = LEVELS.map(function (L) {
        return (useLat ? L.lat : 0) + bytes / L.bw;
      });
      LEVELS.forEach(function (L, i) {
        var y = y0 + i * rh,
          tm = times[i],
          fits = !L.cap || bytes <= L.cap;
        text(svg, 10, y + 11, L.name, "t", { "font-size": 12 });
        text(svg, 10, y + 24, fmtB(L.bw) + "/s", "ts");
        var latDom = useLat && L.lat > bytes / L.bw;
        svgEl(
          "rect",
          {
            x: x0,
            y: y + 3,
            width: Math.max(1, X(tm) - x0),
            height: rh - 10,
            class: i < 2 ? "f3" : i === 2 ? "f1" : "f2",
            "fill-opacity": fits ? 0.6 : 0.2,
          },
          svg
        );
        if (!fits) svgEl("rect", { x: x0, y: y + 3, width: Math.max(1, X(tm) - x0), height: rh - 10, class: "c2 thin dash" }, svg);
        text(svg, X(tm) + 5, y + 18, fmtTime(tm) + (latDom ? tr(" (mostly latency)") : "") + (fits ? "" : tr(" (more than it holds)")), "ts");
      });
      var hbm = times[2];
      var slow = LEVELS.map(function (L, i) {
        return tr(L.name) + " " + fmtTime(times[i]);
      });
      out.textContent =
        tr("Time = ") +
        (useLat ? tr("latency + ") : "") +
        tr("bytes / bandwidth, with approximate A100 80GB figures: ") +
        slow.join(" · ") +
        tr(". From HBM to the host the same bytes take ") +
        fmtS(times[4] / hbm, 3) +
        tr("× longer, across the network ") +
        fmtS(times[5] / hbm, 3) +
        tr("×. In the HBM time the Tensor Cores (312 TFLOP/s) could do ") +
        fmtS(hbm * 312e12, 3) +
        tr(" FLOPs, about 156 per byte, so a kernel that reads a byte from HBM and does less work than that waits on memory.") +
        (useLat
          ? tr(
              " Latencies are assumed round numbers: 1 clock for registers, 30 for shared memory, 600 (425 ns) for HBM, 3 µs over NVLink, 5 µs over PCIe, 10 µs over the network; small transfers are dominated by them."
            )
          : "") +
        tr(" Registers: ") +
        tr(LEVELS[0].note) +
        tr("; faded bars hold more than the level’s total capacity, so those bytes could only stream through it in pieces.");
    }
    draw();
  });
})();
