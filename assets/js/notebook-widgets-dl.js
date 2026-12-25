// Interactive figures: dl widgets (Part II, chapters 5–10). Registered with the core in notebook-widgets.js.
// Widgets: activations, backprop, neural-net, positional, convolution, diffusion, rnn-unroll.
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var svgEl = H.svgEl,
    htmlEl = H.htmlEl,
    text = H.text,
    clear = H.clear;
  var tr = H.T;

  // ---------- small local helpers ----------
  // number -> short string with a real minus sign
  function fm(v, d) {
    d = d === undefined ? 2 : d;
    if (!isFinite(v)) return "—";
    if (Math.abs(v) < 0.5 * Math.pow(10, -d)) v = 0;
    return v.toFixed(d).replace("-", "−");
  }
  // very small or very large numbers in scientific form
  function sci(v) {
    if (v === 0) return "0";
    var a = Math.abs(v);
    if (a >= 0.01 && a < 1e4) return fm(v, a < 1 ? 3 : 2);
    var e = Math.floor(Math.log10(a));
    var m = v / Math.pow(10, e);
    return fm(m, 1) + "×10" + sup(e);
  }
  function sup(n) {
    var map = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
    return String(n)
      .split("")
      .map(function (ch) {
        return map[ch] || ch;
      })
      .join("");
  }
  function clamp(v, a, b) {
    return Math.max(a, Math.min(b, v));
  }
  // A labelled <select>. options: [[value, label], ...]
  function select(box, label, options, value, onchange) {
    var wrap = htmlEl("label", { class: "nbw-ctl" }, box);
    htmlEl("span", { class: "nbw-label" }, wrap, tr(label));
    var s = htmlEl("select", { style: "font-size: 0.82rem; max-width: 100%;" }, wrap);
    options.forEach(function (o) {
      var op = htmlEl("option", { value: o[0] }, s, tr(o[1]));
      if (o[0] === value) op.selected = true;
    });
    s.addEventListener("change", function () {
      onchange(s.value);
    });
    return s;
  }
  // pointer position in viewBox coordinates (mouse or touch)
  function svgPoint(svg, e, W, Hh) {
    var r = svg.getBoundingClientRect();
    var p = e.touches && e.touches.length ? e.touches[0] : e.changedTouches && e.changedTouches.length ? e.changedTouches[0] : e;
    if (!r.width || !r.height) return null;
    return [((p.clientX - r.left) / r.width) * W, ((p.clientY - r.top) / r.height) * Hh];
  }
  function onHover(svg, W, Hh, fn) {
    ["mousemove", "click", "touchstart", "touchmove"].forEach(function (t) {
      svg.addEventListener(
        t,
        function (e) {
          var pt = svgPoint(svg, e, W, Hh);
          if (pt) fn(pt[0], pt[1], e);
          if (t === "touchmove" && e.cancelable) e.preventDefault();
        },
        t === "touchmove" ? { passive: false } : false
      );
    });
  }
  function sigm(x) {
    return 1 / (1 + Math.exp(-x));
  }
  function erf(x) {
    // Abramowitz & Stegun 7.1.26, |error| < 1.5e-7
    var s = x < 0 ? -1 : 1;
    x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  function Phi(x) {
    return 0.5 * (1 + erf(x / Math.SQRT2));
  }
  function phi(x) {
    return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  }
  function gauss(r) {
    var u = Math.max(r(), 1e-12),
      v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function linePath(pts) {
    return pts
      .map(function (p, i) {
        return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1);
      })
      .join(" ");
  }
  function arrowHead(g, x1, y1, x2, y2, cls) {
    var a = Math.atan2(y2 - y1, x2 - x1),
      L = 8,
      w = 4;
    var p1 = [x2 - L * Math.cos(a) + w * Math.sin(a), y2 - L * Math.sin(a) - w * Math.cos(a)];
    var p2 = [x2 - L * Math.cos(a) - w * Math.sin(a), y2 - L * Math.sin(a) + w * Math.cos(a)];
    svgEl("polygon", { points: x2.toFixed(1) + "," + y2.toFixed(1) + " " + p1[0].toFixed(1) + "," + p1[1].toFixed(1) + " " + p2[0].toFixed(1) + "," + p2[1].toFixed(1), class: cls || "ax fm" }, g);
  }
  // a small rounded label box with centred text
  // align: "c" (x = centre, default), "l" (x = left edge) or "r" (x = right edge)
  function tag(g, x, y, str, boxCls, align) {
    var w = Math.max(22, tr(str).length * 6.2 + 8);
    var cx = align === "l" ? x + w / 2 : align === "r" ? x - w / 2 : x;
    svgEl("rect", { x: (cx - w / 2).toFixed(1), y: y - 13, width: w.toFixed(1), height: 18, rx: 4, class: boxCls + " fb" }, g);
    text(g, cx, y, str, "ts tc");
  }
  function animate(fn) {
    return (window.requestAnimationFrame || function (f) {
      return setTimeout(f, 16);
    })(fn);
  }

  // =====================================================================
  // activations: f(x) and f'(x) of common activation functions
  // =====================================================================
  var ACT = {
    relu: {
      name: "ReLU",
      f: function (x) {
        return Math.max(0, x);
      },
      d: function (x) {
        return x > 0 ? 1 : 0;
      },
      note: "ReLU max(0, x): slope exactly 1 for x > 0, so gradients pass through unchanged and nothing saturates on that side; slope 0 for x < 0, so a unit whose input stays negative gets no gradient and never recovers (a dead unit). Not zero-centred: outputs are ≥ 0.",
    },
    leaky: {
      name: "Leaky ReLU",
      f: function (x) {
        return x > 0 ? x : 0.1 * x;
      },
      d: function (x) {
        return x > 0 ? 1 : 0.1;
      },
      note: "Leaky ReLU (slope 0.1 for x < 0 here; 0.01 is also common): the gradient is never exactly 0, so a unit cannot die.",
    },
    sigmoid: {
      name: "sigmoid",
      f: sigm,
      d: function (x) {
        var s = sigm(x);
        return s * (1 - s);
      },
      note: "Sigmoid 1/(1 + e⁻ˣ): output in (0, 1), not zero-centred. It saturates: f′ is at most 0.25 (at x = 0) and below 0.02 for |x| > 4, so a stack of sigmoid layers shrinks gradients (vanishing gradients).",
    },
    tanh: {
      name: "tanh",
      f: Math.tanh,
      d: function (x) {
        var t = Math.tanh(x);
        return 1 - t * t;
      },
      note: "tanh = 2σ(2x) − 1: zero-centred, output in (−1, 1), slope 1 at x = 0, but it saturates like the sigmoid (f′ < 0.03 for |x| > 2.5).",
    },
    gelu: {
      name: "GELU",
      f: function (x) {
        return x * Phi(x);
      },
      d: function (x) {
        return Phi(x) + x * phi(x);
      },
      note: "GELU x·Φ(x) (Φ = Gaussian CDF): a smooth ReLU with a small dip (minimum ≈ −0.17 at x ≈ −0.75), so small negative inputs still get some gradient. Used in BERT, GPT-2 and ViT.",
    },
    silu: {
      name: "SiLU / Swish",
      f: function (x) {
        return x * sigm(x);
      },
      d: function (x) {
        var s = sigm(x);
        return s * (1 + x * (1 - s));
      },
      note: "SiLU / Swish x·σ(x): smooth and non-monotone (minimum ≈ −0.28 at x ≈ −1.28); its gated form SwiGLU is the MLP of Llama-style models.",
    },
  };

  window.NBWidgets.register("activations", function (root, c) {
    var fns = (c.fns || ["relu", "leaky", "sigmoid", "tanh", "gelu", "silu"]).filter(function (k) {
      return ACT[k];
    });
    if (!fns.length) fns = ["relu"];
    var cur = c.fn && fns.indexOf(c.fn) >= 0 ? c.fn : fns[0];
    var showD = c.derivative === undefined ? true : !!c.derivative;
    var hx = typeof c.x === "number" ? c.x : 1;
    var box = H.controls(root);
    var sel = select(
      box,
      "function",
      fns.map(function (k) {
        return [k, ACT[k].name];
      }),
      cur,
      function (v) {
        cur = v;
        draw();
      }
    );
    H.toggle(box, "show the derivative f′(x)", showD, function (v) {
      showD = v;
      draw();
    });
    var Wd = 520,
      X0 = 44,
      X1 = 505,
      R = 4;
    var top = { y0: 34, y1: 214, lo: -1.5, hi: 4 },
      bot = { y0: 250, y1: 360, lo: -0.25, hi: 1.25 };
    var svg = H.makeSvg(root, Wd, 240, "activation function and its derivative");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    function X(x) {
      return X0 + ((x + R) / (2 * R)) * (X1 - X0);
    }
    function Y(p, v) {
      return p.y1 - ((v - p.lo) / (p.hi - p.lo)) * (p.y1 - p.y0);
    }
    function curve(fn, p) {
      var pts = [];
      for (var i = 0; i <= 320; i++) {
        var x = -R + (2 * R * i) / 320;
        pts.push([X(x), Y(p, clamp(fn(x), p.lo - 0.05, p.hi + 0.05))]);
      }
      return linePath(pts);
    }
    function panel(p, label, ticks) {
      ticks.forEach(function (t) {
        svgEl("line", { class: "grid", x1: X0, y1: Y(p, t), x2: X1, y2: Y(p, t) }, svg);
        text(svg, X0 - 6, Y(p, t) + 4, fm(t, t % 1 ? 1 : 0), "ts", { "text-anchor": "end" });
      });
      svgEl("line", { class: "ax", x1: X0, y1: Y(p, 0), x2: X1, y2: Y(p, 0) }, svg);
      svgEl("line", { class: "ax", x1: X(0), y1: p.y0, x2: X(0), y2: p.y1 }, svg);
      text(svg, X1, p.y0 - 6, label, "ts", { "text-anchor": "end" });
    }
    onHover(svg, Wd, showD ? 380 : 240, function (px, py, e) {
      var x = Math.round((((px - X0) / (X1 - X0)) * 2 * R - R) * 10) / 10;
      if (x < -R || x > R) return;
      if (x !== hx) {
        hx = x;
        draw();
      }
    });
    function draw() {
      var Hd = showD ? 380 : 240;
      svg.setAttribute("viewBox", "0 0 " + Wd + " " + Hd);
      clear(svg);
      // legend: click a name to select it
      var lx = X0;
      fns.forEach(function (k) {
        var t = text(svg, lx, 16, ACT[k].name, k === cur ? "tb" : "ts", { "font-size": 12 });
        t.setAttribute("class", (k === cur ? "tb" : "ts") + " nbw-cell");
        t.addEventListener("click", function () {
          cur = k;
          sel.value = k;
          draw();
        });
        lx += ACT[k].name.length * 7 + 16;
      });
      panel(top, "f(x)", [-1, 0, 1, 2, 3, 4]);
      fns.forEach(function (k) {
        if (k !== cur) svgEl("path", { d: curve(ACT[k].f, top), class: "cm thin", "stroke-opacity": 0.5 }, svg);
      });
      svgEl("path", { d: curve(ACT[cur].f, top), class: "c1 thick" }, svg);
      for (var t = -R; t <= R; t += 2) text(svg, X(t), (showD ? bot.y1 : top.y1) + 16, fm(t, 0), "ts tc");
      var a = ACT[cur],
        fx = a.f(hx),
        dx = a.d(hx);
      svgEl("line", { class: "cm dash", x1: X(hx), y1: top.y0, x2: X(hx), y2: showD ? bot.y1 : top.y1 }, svg);
      svgEl("circle", { cx: X(hx), cy: Y(top, fx), r: 4.5, class: "f1" }, svg);
      if (showD) {
        panel(bot, "f′(x)", [0, 0.5, 1]);
        fns.forEach(function (k) {
          if (k !== cur) svgEl("path", { d: curve(ACT[k].d, bot), class: "cm thin", "stroke-opacity": 0.5 }, svg);
        });
        svgEl("path", { d: curve(a.d, bot), class: "c2 thick" }, svg);
        svgEl("circle", { cx: X(hx), cy: Y(bot, dx), r: 4.5, class: "f2" }, svg);
        // tangent line in the top panel
        var x1 = hx - 0.8,
          x2 = hx + 0.8;
        svgEl("line", { class: "c2 dash", x1: X(x1), y1: Y(top, fx - 0.8 * dx), x2: X(x2), y2: Y(top, fx + 0.8 * dx) }, svg);
      }
      var lab = "x = " + fm(hx, 1) + ": f = " + fm(fx, 3) + (showD ? ", f′ = " + fm(dx, 3) : "");
      text(svg, X0 + 8, top.y0 + 10, lab, "t", { "font-size": 12 });
      var g10 = Math.pow(Math.abs(dx), 10);
      out.textContent =
        tr(a.note) +
        tr(" At x = ") +
        fm(hx, 1) +
        tr(" the slope is ") +
        fm(dx, 3) +
        tr(": ten layers with this slope would multiply the gradient by f′¹⁰ = ") +
        sci(g10) +
        tr(". Hover the plot to move x.");
    }
    draw();
  });

  // =====================================================================
  // backprop: forward values and gradients on a small computation graph
  // L = ½(w2·ReLU(w1·x + b1) − y)²
  // =====================================================================
  window.NBWidgets.register("backprop", function (root, c) {
    var S = {
      x: c.x !== undefined ? c.x : 2,
      w1: c.w1 !== undefined ? c.w1 : 1.5,
      b1: c.b1 !== undefined ? c.b1 : 0,
      w2: c.w2 !== undefined ? c.w2 : 0.5,
      y: c.y !== undefined ? c.y : 2.5,
    };
    var back = !!c.backward;
    var selE = "w1";
    var box = H.controls(root);
    [
      ["x", "input x"],
      ["w1", "weight w₁"],
      ["b1", "bias b₁"],
      ["w2", "weight w₂"],
      ["y", "target y"],
    ].forEach(function (s) {
      H.slider(box, {
        label: s[1],
        min: -3,
        max: 3,
        step: 0.1,
        value: S[s[0]],
        fmt: function (v) {
          return fm(v, 1);
        },
        oninput: function (v) {
          S[s[0]] = v;
          draw();
        },
      });
    });
    H.toggle(box, "show the backward pass (gradients ∂L/∂·)", back, function (v) {
      back = v;
      draw();
    });
    var Wd = 560,
      Hd = 262;
    var svg = H.makeSvg(root, Wd, Hd, "computation graph with forward values and gradients");
    var out = H.readout(root);
    function forward(s) {
      var u = s.w1 * s.x,
        z = u + s.b1,
        h = Math.max(0, z),
        yh = s.w2 * h,
        L = 0.5 * (yh - s.y) * (yh - s.y);
      return { u: u, z: z, h: h, yh: yh, L: L };
    }
    var N = {
      x: [62, 12],
      w1: [62, 212],
      mul1: [62, 100],
      b1: [172, 212],
      add: [172, 100],
      relu: [282, 100],
      w2: [392, 212],
      mul2: [392, 100],
      y: [500, 212],
      loss: [500, 100],
      L: [500, 26],
    };
    var R = { mul1: [20, 20], add: [20, 20], relu: [26, 20], mul2: [20, 20], loss: [36, 20] };
    function edgeEnds(a, b) {
      var p = N[a],
        q = N[b];
      var dx = q[0] - p[0],
        dy = q[1] - p[1],
        len = Math.sqrt(dx * dx + dy * dy);
      var ux = dx / len,
        uy = dy / len;
      function off(n, sx, sy) {
        if (!R[n]) return 12;
        var r = R[n];
        return 1 / Math.sqrt((sx * sx) / (r[0] * r[0]) + (sy * sy) / (r[1] * r[1]));
      }
      var o1 = off(a, ux, uy),
        o2 = off(b, ux, uy) + 2;
      return [p[0] + ux * o1, p[1] + uy * o1, q[0] - ux * o2, q[1] - uy * o2];
    }
    function draw() {
      var f = forward(S);
      var on = f.z > 0;
      var dyh = f.yh - S.y,
        dh = dyh * S.w2,
        dw2 = dyh * f.h,
        dz = on ? dh : 0,
        du = dz,
        db1 = dz,
        dw1 = du * S.x,
        dx = du * S.w1,
        dy = -dyh;
      // edges: from, to, value symbol, value, gradient, local derivative (symbol, value), upstream symbol and value
      var E = [
        { id: "x", a: "x", b: "mul1", s: "x", v: S.x, g: dx, ls: "w₁", lv: S.w1, us: "u", ug: du, vert: true },
        { id: "w1", a: "w1", b: "mul1", s: "w₁", v: S.w1, g: dw1, ls: "x", lv: S.x, us: "u", ug: du, vert: true },
        { id: "u", a: "mul1", b: "add", s: "u", v: f.u, g: du, ls: "1", lv: 1, us: "z", ug: dz },
        { id: "b1", a: "b1", b: "add", s: "b₁", v: S.b1, g: db1, ls: "1", lv: 1, us: "z", ug: dz, vert: true },
        { id: "z", a: "add", b: "relu", s: "z", v: f.z, g: dz, ls: on ? "1 (z > 0)" : "0 (z ≤ 0)", lv: on ? 1 : 0, us: "h", ug: dh },
        { id: "h", a: "relu", b: "mul2", s: "h", v: f.h, g: dh, ls: "w₂", lv: S.w2, us: "ŷ", ug: dyh },
        { id: "w2", a: "w2", b: "mul2", s: "w₂", v: S.w2, g: dw2, ls: "h", lv: f.h, us: "ŷ", ug: dyh, vert: true },
        { id: "yh", a: "mul2", b: "loss", s: "ŷ", v: f.yh, g: dyh, ls: "ŷ − y", lv: dyh, us: "L", ug: 1 },
        { id: "y", a: "y", b: "loss", s: "y", v: S.y, g: dy, ls: "−(ŷ − y)", lv: dy, us: "L", ug: 1, vert: true },
      ];
      clear(svg);
      E.forEach(function (e) {
        var p = edgeEnds(e.a, e.b);
        var g = svgEl("g", { class: "nbw-cell" }, svg);
        var hot = e.id === selE;
        svgEl("line", { x1: p[0], y1: p[1], x2: p[2], y2: p[3], stroke: "transparent", "stroke-width": 16 }, g);
        svgEl("line", { x1: p[0].toFixed(1), y1: p[1].toFixed(1), x2: p[2].toFixed(1), y2: p[3].toFixed(1), class: hot && back ? "c2 thick" : "ax" }, g);
        arrowHead(g, p[0], p[1], p[2], p[3]);
        var mx = (p[0] + p[2]) / 2,
          my = (p[1] + p[3]) / 2;
        if (e.vert) {
          tag(g, mx - 5, my + 4, e.s + "=" + fm(e.v), "c3", "r");
          if (back) tag(g, mx + 5, my + 4, fm(e.g), "c2", "l");
        } else {
          tag(g, mx, my - 8, e.s + "=" + fm(e.v), "c3");
          if (back) tag(g, mx, my + 20, fm(e.g), "c2");
        }
        g.addEventListener("click", function () {
          selE = e.id;
          draw();
        });
      });
      // output edge
      var gL = svgEl("g", {}, svg);
      svgEl("line", { class: "ax", x1: N.loss[0], y1: N.loss[1] - 20, x2: N.L[0], y2: N.L[1] + 10 }, gL);
      arrowHead(gL, N.loss[0], N.loss[1] - 20, N.L[0], N.L[1] + 10);
      tag(gL, N.L[0] - 5, N.L[1] + 2, "L=" + fm(f.L, 3), "c3", "r");
      if (back) tag(gL, N.L[0] + 5, N.L[1] + 2, "1", "c2", "l");
      // nodes
      [
        ["mul1", "×"],
        ["add", "+"],
        ["relu", "ReLU"],
        ["mul2", "×"],
        ["loss", "½(ŷ−y)²"],
      ].forEach(function (n) {
        var p = N[n[0]],
          r = R[n[0]];
        svgEl("ellipse", { cx: p[0], cy: p[1], rx: r[0], ry: r[1], class: "fm" }, svg);
        svgEl("ellipse", { cx: p[0], cy: p[1], rx: r[0], ry: r[1], class: n[0] === "relu" && !on ? "c2 dash" : "ax" }, svg);
        text(svg, p[0], p[1] + 5, n[1], "t tc", n[0] === "loss" ? { "font-size": 11 } : {});
      });
      [
        ["x", "x"],
        ["w1", "w₁"],
        ["b1", "b₁"],
        ["w2", "w₂"],
        ["y", "y"],
      ].forEach(function (n) {
        text(svg, N[n[0]][0], N[n[0]][1] + (n[0] === "x" ? 5 : 17), n[1], "tb tc");
      });
      svgEl("rect", { x: 12, y: 238, width: 20, height: 13, rx: 3, class: "c3 fb" }, svg);
      text(svg, 38, 249, "forward value", "ts");
      if (back) {
        svgEl("rect", { x: 140, y: 238, width: 20, height: 13, rx: 3, class: "c2 fb" }, svg);
        text(svg, 166, 249, "∂L/∂(that value), right to left; click an edge", "ts");
      }
      // finite-difference check on w1
      var eps = 1e-4;
      var sp = Object.assign({}, S, { w1: S.w1 + eps }),
        sm = Object.assign({}, S, { w1: S.w1 - eps });
      var fd = (forward(sp).L - forward(sm).L) / (2 * eps);
      var e = E.filter(function (q) {
        return q.id === selE;
      })[0];
      var msg = tr("Forward: z = w₁x + b₁ = ") + fm(f.z) + ", h = ReLU(z) = " + fm(f.h) + ", ŷ = w₂h = " + fm(f.yh) + ", L = ½(ŷ − y)² = " + fm(f.L, 3) + ". ";
      if (back) {
        msg +=
          tr("Backward (") +
          e.s +
          "): ∂L/∂" +
          e.s +
          " = ∂L/∂" +
          e.us +
          " · ∂" +
          e.us +
          "/∂" +
          e.s +
          " = " +
          fm(e.ug) +
          " × " +
          e.ls +
          (e.ls === fm(e.lv) || /\(/.test(e.ls) ? "" : " (" + fm(e.lv) + ")") +
          " = " +
          fm(e.g) +
          ". ";
      }
      msg +=
        tr("Gradients: ∂L/∂w₁ = ") +
        fm(dw1, 3) +
        ", ∂L/∂b₁ = " +
        fm(db1, 3) +
        ", ∂L/∂w₂ = " +
        fm(dw2, 3) +
        tr(". Finite-difference check (L(w₁+ε) − L(w₁−ε))/2ε = ") +
        fm(fd, 3) +
        (Math.abs(fd - dw1) < 1e-3 ? " ✓" : tr(" (differs: z sits on the ReLU kink)")) +
        ".";
      if (!on) msg += tr(" The ReLU is off (z ≤ 0), so it blocks the gradient: w₁, b₁ and x get 0, whatever the loss.");
      out.textContent = msg;
    }
    draw();
  });

  // =====================================================================
  // neural-net: a 2 → m → 1 MLP trained live on a 2-D toy dataset
  // =====================================================================
  function toyData(kind, seed) {
    var r = H.rng(seed),
      pts = [];
    var i, t, u, rad;
    if (kind === "circles") {
      for (i = 0; i < 100; i++) {
        t = 2 * Math.PI * r();
        u = r();
        rad = i < 50 ? 0.45 * Math.sqrt(u) : 0.72 + 0.26 * u;
        pts.push([rad * Math.cos(t), rad * Math.sin(t), i < 50 ? 1 : 0]);
      }
    } else if (kind === "moons") {
      for (i = 0; i < 100; i++) {
        t = Math.PI * r();
        var a = i < 50;
        var x = a ? Math.cos(t) : 1 - Math.cos(t),
          y = a ? Math.sin(t) : 0.5 - Math.sin(t);
        pts.push([(x - 0.5) / 1.25 + 0.08 * gauss(r), (y - 0.25) / 1.25 + 0.08 * gauss(r), a ? 1 : 0]);
      }
    } else {
      while (pts.length < 100) {
        var px = 2 * r() - 1,
          py = 2 * r() - 1;
        if (Math.abs(px) < 0.1 || Math.abs(py) < 0.1) continue;
        pts.push([px * 1.2, py * 1.2, px * py > 0 ? 1 : 0]);
      }
    }
    return pts;
  }
  var NNACT = {
    tanh: [
      Math.tanh,
      function (a, h) {
        return 1 - h * h;
      },
    ],
    relu: [
      function (a) {
        return a > 0 ? a : 0;
      },
      function (a) {
        return a > 0 ? 1 : 0;
      },
    ],
    sigmoid: [
      sigm,
      function (a, h) {
        return h * (1 - h);
      },
    ],
  };
  window.NBWidgets.register("neural-net", function (root, c) {
    var kind = c.data || "circles",
      m = c.hidden || 4,
      act = NNACT[c.activation] ? c.activation : "tanh",
      lr = c.lr || 0.5;
    var data, net, epoch, hist, running = false;
    var box = H.controls(root);
    select(
      box,
      "dataset",
      [
        ["xor", "XOR"],
        ["circles", "circles"],
        ["moons", "moons"],
      ],
      kind,
      function (v) {
        kind = v;
        reset();
      }
    );
    select(
      box,
      "activation",
      [
        ["tanh", "tanh"],
        ["relu", "ReLU"],
        ["sigmoid", "sigmoid"],
      ],
      act,
      function (v) {
        act = v;
        reset();
      }
    );
    H.slider(box, {
      label: "hidden units m",
      min: 2,
      max: 16,
      step: 1,
      value: m,
      oninput: function (v) {
        m = v;
        reset();
      },
    });
    H.slider(box, {
      label: "learning rate η",
      min: -2,
      max: 0.5,
      step: 0.05,
      value: Math.log10(lr),
      fmt: function (v) {
        var x = Math.pow(10, v);
        return x < 0.1 ? x.toFixed(3) : x.toFixed(2);
      },
      oninput: function (v) {
        lr = Math.pow(10, v);
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Step ×10", function () {
      stop();
      for (var i = 0; i < 10; i++) step();
      draw();
    });
    var trainBtn = H.button(btns, "Train", function () {
      if (running) stop();
      else {
        running = true;
        trainBtn.textContent = tr("Pause");
        loop();
      }
    });
    H.button(btns, "Reset", function () {
      reset();
    });
    var Wd = 540,
      Hd = 320,
      S = 300,
      P0 = 10,
      G = 30,
      D = 1.5;
    var svg = H.makeSvg(root, Wd, Hd, "decision regions of a small neural network");
    var out = H.readout(root);
    var cells = [],
      dots,
      lossPath,
      info;
    function PX(v) {
      return P0 + ((v + D) / (2 * D)) * S;
    }
    function PY(v) {
      return P0 + S - ((v + D) / (2 * D)) * S;
    }
    function init() {
      var r = H.rng(11 + m);
      net = { W1: [], b1: [], W2: [], b2: 0, m: m };
      for (var j = 0; j < m; j++) {
        net.W1.push([1.2 * gauss(r), 1.2 * gauss(r)]);
        net.b1.push(0.5 * (2 * r() - 1));
        net.W2.push(gauss(r) / Math.sqrt(m));
      }
    }
    function fwd(x, y, hs, as) {
      var o = net.b2,
        f = NNACT[act][0];
      for (var j = 0; j < net.m; j++) {
        var a = net.W1[j][0] * x + net.W1[j][1] * y + net.b1[j];
        var h = f(a);
        if (hs) {
          hs[j] = h;
          as[j] = a;
        }
        o += net.W2[j] * h;
      }
      return o;
    }
    function softplus(z) {
      return Math.max(z, 0) + Math.log(1 + Math.exp(-Math.abs(z)));
    }
    function evalAll() {
      var L = 0,
        ok = 0;
      data.forEach(function (p) {
        var o = fwd(p[0], p[1]);
        L += p[2] ? softplus(-o) : softplus(o);
        if (o > 0 === (p[2] === 1)) ok++;
      });
      return [L / data.length, ok / data.length];
    }
    function step() {
      var n = data.length,
        j,
        dfn = NNACT[act][1];
      var gW1 = [],
        gb1 = [],
        gW2 = [],
        gb2 = 0,
        hs = [],
        as = [];
      for (j = 0; j < m; j++) {
        gW1.push([0, 0]);
        gb1.push(0);
        gW2.push(0);
      }
      data.forEach(function (p) {
        var o = fwd(p[0], p[1], hs, as);
        var d = sigm(o) - p[2];
        gb2 += d;
        for (var k = 0; k < m; k++) {
          gW2[k] += d * hs[k];
          var da = d * net.W2[k] * dfn(as[k], hs[k]);
          gW1[k][0] += da * p[0];
          gW1[k][1] += da * p[1];
          gb1[k] += da;
        }
      });
      for (j = 0; j < m; j++) {
        net.W1[j][0] -= (lr * gW1[j][0]) / n;
        net.W1[j][1] -= (lr * gW1[j][1]) / n;
        net.b1[j] -= (lr * gb1[j]) / n;
        net.W2[j] -= (lr * gW2[j]) / n;
      }
      net.b2 -= (lr * gb2) / n;
      epoch++;
      hist.push(evalAll()[0]);
    }
    function stop() {
      running = false;
      trainBtn.textContent = tr("Train");
    }
    function loop() {
      if (!running) return;
      for (var i = 0; i < 5; i++) step();
      draw();
      if (epoch >= 5000 || !root.isConnected) {
        stop();
        return;
      }
      animate(loop);
    }
    function build() {
      clear(svg);
      cells = [];
      var cs = S / G;
      for (var i = 0; i < G; i++)
        for (var j = 0; j < G; j++) {
          cells.push(svgEl("rect", { x: (P0 + j * cs).toFixed(1), y: (P0 + i * cs).toFixed(1), width: (cs + 0.3).toFixed(1), height: (cs + 0.3).toFixed(1), class: "fm" }, svg));
        }
      svgEl("rect", { x: P0, y: P0, width: S, height: S, class: "ax" }, svg);
      svgEl("line", { class: "grid", x1: PX(0), y1: P0, x2: PX(0), y2: P0 + S }, svg);
      svgEl("line", { class: "grid", x1: P0, y1: PY(0), x2: P0 + S, y2: PY(0) }, svg);
      dots = svgEl("g", {}, svg);
      data.forEach(function (p) {
        svgEl("circle", { cx: PX(p[0]).toFixed(1), cy: PY(p[1]).toFixed(1), r: 4, class: (p[2] ? "f1" : "f2") + " ax" }, dots);
      });
      // loss plot
      var L0 = 345,
        L1 = 530;
      text(svg, L0, 22, "training loss (cross-entropy)", "ts");
      svgEl("line", { class: "ax", x1: L0, y1: 190, x2: L1, y2: 190 }, svg);
      svgEl("line", { class: "ax", x1: L0, y1: 30, x2: L0, y2: 190 }, svg);
      [0, 0.5, 1].forEach(function (v) {
        svgEl("line", { class: "grid", x1: L0, y1: 190 - v * 150, x2: L1, y2: 190 - v * 150 }, svg);
        text(svg, L0 - 4, 194 - v * 150, fm(v, 1), "ts", { "text-anchor": "end" });
      });
      text(svg, L1, 206, "epochs", "ts", { "text-anchor": "end" });
      lossPath = svgEl("path", { d: "M" + L0 + ",190", class: "c2 thick" }, svg);
      info = svgEl("g", {}, svg);
    }
    function draw() {
      var cs = S / G;
      for (var i = 0; i < G; i++)
        for (var j = 0; j < G; j++) {
          var x = -D + ((j + 0.5) * 2 * D) / G,
            y = D - ((i + 0.5) * 2 * D) / G;
          var p = sigm(fwd(x, y));
          var r = cells[i * G + j];
          r.setAttribute("class", p > 0.5 ? "f1" : "f2");
          r.setAttribute("fill-opacity", (0.06 + 0.4 * Math.abs(2 * p - 1)).toFixed(2));
        }
      var L0 = 345,
        L1 = 530,
        n = hist.length,
        span = Math.max(100, n);
      var pts = [];
      var stride = Math.max(1, Math.floor(n / 200));
      for (var k = 0; k < n; k += stride) pts.push([L0 + (k / span) * (L1 - L0), 190 - Math.min(1.05, hist[k]) * 150]);
      if (n) pts.push([L0 + ((n - 1) / span) * (L1 - L0), 190 - Math.min(1.05, hist[n - 1]) * 150]);
      lossPath.setAttribute("d", pts.length ? linePath(pts) : "M" + L0 + ",190");
      var ev = evalAll();
      clear(info);
      text(info, L0, 236, tr("epoch ") + epoch, "t");
      text(info, L0, 256, "loss " + fm(ev[0], 3), "t");
      text(info, L0, 276, tr("accuracy ") + Math.round(ev[1] * 100) + "%", "t");
      text(info, L0, 300, (3 * m + m + 1) + tr(" parameters (2→") + m + "→1)", "ts");
      var hint = {
        xor: "XOR needs at least 2 hidden units: each one draws a line, and the output combines them. With exactly 2, gradient descent can get stuck in a poor solution; a few more units make it easy.",
        circles: "To enclose the inner class the network needs at least 3 hidden units (3 lines make a triangle); try m = 2, then 3.",
        moons: "The moons need a bent boundary; more hidden units give more bends.",
      }[kind];
      out.textContent =
        tr("Blue/orange regions: where the network predicts each class (stronger colour = more confident). Full-batch gradient descent on the cross-entropy loss, ") +
        (act === "relu" ? tr("ReLU units make the boundary piecewise linear. ") : act === "tanh" ? tr("tanh units make it smooth. ") : tr("sigmoid units are slower to train (their slope is at most 0.25). ")) +
        tr(hint) +
        (lr > 2 ? tr(" A learning rate this large can make the loss jump around.") : "");
    }
    function reset() {
      stop();
      data = toyData(kind, 5);
      init();
      epoch = 0;
      hist = [evalAll()[0]];
      build();
      draw();
    }
    reset();
  });

  // =====================================================================
  // positional: sinusoidal positional encoding heatmap and similarities
  // =====================================================================
  window.NBWidgets.register("positional", function (root, c) {
    var d = c.d || 32,
      n = c.n || 50,
      sel = Math.min(c.pos !== undefined ? c.pos : 10, n - 1);
    if (d % 2) d += 1;
    var box = H.controls(root);
    H.slider(box, {
      label: "model width d",
      min: 4,
      max: 128,
      step: 4,
      value: d,
      oninput: function (v) {
        d = v;
        drawMap();
      },
    });
    H.slider(box, {
      label: "positions n",
      min: 10,
      max: 100,
      step: 1,
      value: n,
      oninput: function (v) {
        n = v;
        sel = Math.min(sel, n - 1);
        drawMap();
      },
    });
    var Wd = 540,
      Hd = 336,
      X0 = 48,
      Y0 = 34,
      MW = 290,
      MH = 270,
      SX0 = 368,
      SX1 = 528;
    var svg = H.makeSvg(root, Wd, Hd, "sinusoidal positional encoding heatmap");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    var base = svgEl("g", {}, svg),
      over = svgEl("g", {}, svg);
    function pe(p) {
      var v = [];
      for (var i = 0; i < d / 2; i++) {
        var w = 1 / Math.pow(10000, (2 * i) / d);
        v.push(Math.sin(w * p), Math.cos(w * p));
      }
      return v;
    }
    onHover(svg, Wd, Hd, function (px, py) {
      var p = Math.floor(((py - Y0) / MH) * n);
      if (p >= 0 && p < n && p !== sel) {
        sel = p;
        drawOver();
      }
    });
    function drawMap() {
      clear(base);
      var cw = MW / d,
        ch = MH / n,
        LV = 6;
      var paths = {};
      for (var p = 0; p < n; p++) {
        var v = pe(p);
        for (var j = 0; j < d; j++) {
          var k = Math.round(Math.abs(v[j]) * LV);
          if (!k) continue;
          var key = (v[j] > 0 ? "f1" : "f2") + "|" + k;
          paths[key] = (paths[key] || "") + "M" + (X0 + j * cw).toFixed(2) + "," + (Y0 + p * ch).toFixed(2) + "h" + (cw + 0.05).toFixed(2) + "v" + (ch + 0.05).toFixed(2) + "h" + (-(cw + 0.05)).toFixed(2) + "z";
        }
      }
      Object.keys(paths).forEach(function (key) {
        var s = key.split("|");
        svgEl("path", { d: paths[key], class: s[0], "fill-opacity": ((0.9 * s[1]) / LV).toFixed(2) }, base);
      });
      svgEl("rect", { x: X0, y: Y0, width: MW, height: MH, class: "ax" }, base);
      text(base, X0, Y0 - 8, tr("dimension 0 … ") + (d - 1) + tr(" (sin, cos pairs; slower to the right) →"), "ts");
      text(base, X0 - 8, Y0 - 8, "pos", "ts", { "text-anchor": "end" });
      var stepP = n > 50 ? 20 : 10;
      for (var q = 0; q < n; q += stepP) text(base, X0 - 6, Y0 + (q + 0.5) * ch + 4, String(q), "ts", { "text-anchor": "end" });
      text(base, SX0, Y0 - 8, "PE(p)·PE(q), q = each row", "ts");
      var mid = (SX0 + SX1) / 2;
      svgEl("line", { class: "ax", x1: mid, y1: Y0, x2: mid, y2: Y0 + MH }, base);
      svgEl("line", { class: "grid", x1: SX0, y1: Y0, x2: SX0, y2: Y0 + MH }, base);
      svgEl("line", { class: "grid", x1: SX1, y1: Y0, x2: SX1, y2: Y0 + MH }, base);
      text(base, SX0, Y0 + MH + 14, "−" + d / 2, "ts tc");
      text(base, mid, Y0 + MH + 14, "0", "ts tc");
      text(base, SX1, Y0 + MH + 14, String(d / 2), "ts tc");
      text(base, X0 + MW / 2, Y0 + MH + 26, "blue = positive, orange = negative", "ts tc");
      drawOver();
    }
    function drawOver() {
      clear(over);
      var ch = MH / n,
        mid = (SX0 + SX1) / 2,
        half = (SX1 - SX0) / 2;
      var v = pe(sel),
        pts = [];
      for (var q = 0; q < n; q++) {
        var u = pe(q),
          s = 0;
        for (var j = 0; j < d; j++) s += v[j] * u[j];
        pts.push([mid + (s / (d / 2)) * half, Y0 + (q + 0.5) * ch]);
      }
      svgEl("rect", { x: X0 - 1, y: (Y0 + sel * ch - 1).toFixed(1), width: MW + 2, height: (ch + 2).toFixed(1), class: "c2 thick" }, over);
      svgEl("line", { class: "cm dash", x1: X0 + MW, y1: Y0 + (sel + 0.5) * ch, x2: SX1, y2: Y0 + (sel + 0.5) * ch }, over);
      svgEl("path", { d: linePath(pts), class: "c1 thick" }, over);
      svgEl("circle", { cx: pts[sel][0].toFixed(1), cy: pts[sel][1].toFixed(1), r: 4, class: "f2" }, over);
      var w0 = 2 * Math.PI,
        wl = 2 * Math.PI * Math.pow(10000, (d - 2) / d);
      var near = sel + 1 < n ? sel + 1 : sel - 1;
      var sNear = 0;
      for (var i = 0; i < d / 2; i++) sNear += Math.cos(1 / Math.pow(10000, (2 * i) / d));
      out.textContent =
        tr("Position ") +
        sel +
        ": PE = [" +
        v
          .slice(0, 4)
          .map(function (x) {
            return fm(x, 2);
          })
          .join(", ") +
        tr(", …]. Its dot product with every other position (right) is Σᵢ cos(ωᵢ(p − q)), a function of the distance p − q only: hover another row and the same curve just slides. Peak d/2 = ") +
        d / 2 +
        tr(" at q = p, ") +
        fm(sNear, 2) +
        tr(" for a neighbour (q = ") +
        near +
        tr("). Wavelengths run from 2π ≈ 6.3 to ") +
        H.fmtNum(Math.round(wl)) +
        tr(" positions.");
    }
    drawMap();
  });


  // =====================================================================
  // convolution: a 3×3 kernel sliding over an 8×8 image
  // =====================================================================
  var KERNELS = {
    identity: { k: [0, 0, 0, 0, 1, 0, 0, 0, 0], s: 1, label: "identity" },
    blur: { k: [1, 1, 1, 1, 1, 1, 1, 1, 1], s: 1 / 9, label: "blur (box)" },
    "edge-x": { k: [-1, 0, 1, -2, 0, 2, -1, 0, 1], s: 1, label: "edge-x (Sobel)" },
    "edge-y": { k: [-1, -2, -1, 0, 0, 0, 1, 2, 1], s: 1, label: "edge-y (Sobel)" },
    sharpen: { k: [0, -1, 0, -1, 5, -1, 0, -1, 0], s: 1, label: "sharpen" },
  };
  window.NBWidgets.register("convolution", function (root, c) {
    var IMG = [
      "........",
      ".######.",
      ".#......",
      ".#####..",
      "......#.",
      "......#.",
      ".#####..",
      "........",
    ].map(function (row) {
      return row.split("").map(function (ch) {
        return ch === "#" ? 1 : 0;
      });
    });
    var N = 8;
    var kern, scale, preset;
    function setPreset(name) {
      preset = name;
      kern = KERNELS[name].k.slice();
      scale = KERNELS[name].s;
    }
    if (Array.isArray(c.kernel) && c.kernel.length === 3) {
      preset = "custom";
      kern = [].concat(c.kernel[0], c.kernel[1], c.kernel[2]).map(Number);
      scale = 1;
    } else setPreset(KERNELS[c.kernel] ? c.kernel : "edge-x");
    var stride = c.stride || 1,
      pad = c.padding || 0,
      pos = 0,
      timer = null;
    var box = H.controls(root);
    var sel = select(
      box,
      "kernel",
      Object.keys(KERNELS).map(function (k) {
        return [k, KERNELS[k].label];
      }).concat([["custom", "custom (edited)"]]),
      preset,
      function (v) {
        if (KERNELS[v]) setPreset(v);
        draw();
      }
    );
    H.slider(box, {
      label: "stride s",
      min: 1,
      max: 3,
      step: 1,
      value: stride,
      oninput: function (v) {
        stride = v;
        pos = 0;
        draw();
      },
    });
    H.slider(box, {
      label: "padding p",
      min: 0,
      max: 2,
      step: 1,
      value: pad,
      oninput: function (v) {
        pad = v;
        pos = 0;
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Step", function () {
      stopPlay();
      pos = (pos + 1) % (osz() * osz());
      draw();
    });
    var playBtn = H.button(btns, "Play", function () {
      if (timer) stopPlay();
      else {
        playBtn.textContent = tr("Pause");
        timer = setInterval(function () {
          if (!root.isConnected) return stopPlay();
          pos = (pos + 1) % (osz() * osz());
          draw();
        }, 450);
      }
    });
    function stopPlay() {
      if (timer) clearInterval(timer);
      timer = null;
      playBtn.textContent = tr("Play");
    }
    var Wd = 560,
      Hd = 292;
    var svg = H.makeSvg(root, Wd, Hd, "convolution of an image with a 3×3 kernel");
    var out = H.readout(root);
    function osz() {
      return Math.floor((N + 2 * pad - 3) / stride) + 1;
    }
    function px(i, j) {
      var a = i - pad,
        b = j - pad;
      return a >= 0 && b >= 0 && a < N && b < N ? IMG[a][b] : 0;
    }
    function conv(r, q) {
      var s = 0;
      for (var a = 0; a < 3; a++) for (var b = 0; b < 3; b++) s += kern[a * 3 + b] * px(r * stride + a, q * stride + b);
      return s * scale;
    }
    function fracStr() {
      return scale === 1 ? "" : "× 1/" + Math.round(1 / scale);
    }
    function draw() {
      clear(svg);
      var P = N + 2 * pad,
        o = osz();
      if (pos >= o * o) pos = 0;
      var r0 = Math.floor(pos / o),
        q0 = pos % o;
      // input
      var cs = Math.min(28, 232 / P),
        IX = 10,
        IY = 34;
      text(svg, IX, 20, tr("input ") + N + "×" + N + (pad ? tr(" + padding ") + pad : "") + tr(" (click a pixel)"), "ts");
      for (var i = 0; i < P; i++)
        for (var j = 0; j < P; j++) {
          var isPad = i < pad || j < pad || i >= N + pad || j >= N + pad;
          var g = svgEl("g", { class: isPad ? "" : "nbw-cell" }, svg);
          svgEl("rect", { x: IX + j * cs, y: IY + i * cs, width: cs - 1, height: cs - 1, class: isPad ? "cm dash thin" : "fm" }, g);
          var v = px(i, j);
          if (v) svgEl("rect", { x: IX + j * cs, y: IY + i * cs, width: cs - 1, height: cs - 1, class: "f1", "fill-opacity": (0.85 * v).toFixed(2) }, g);
          if (!isPad)
            (function (a, b) {
              g.addEventListener("click", function () {
                IMG[a][b] = IMG[a][b] >= 1 ? 0 : IMG[a][b] + 0.5;
                draw();
              });
            })(i - pad, j - pad);
        }
      svgEl("rect", { x: IX + q0 * stride * cs - 1, y: IY + r0 * stride * cs - 1, width: 3 * cs + 1, height: 3 * cs + 1, class: "c2 thick", rx: 2 }, svg);
      // kernel
      var KX = 262,
        KY = 64,
        kc = 30;
      text(svg, KX + 45, 20, "kernel", "ts tc");
      text(svg, KX + 45, 34, "click: top +1, bottom −1", "ts tc", { "font-size": 10 });
      for (var a = 0; a < 3; a++)
        for (var b = 0; b < 3; b++) {
          (function (idx, x, y) {
            var g = svgEl("g", { class: "nbw-cell" }, svg);
            var kv = kern[idx];
            svgEl("rect", { x: x, y: y, width: kc - 2, height: kc - 2, class: "fm", rx: 2 }, g);
            if (kv) svgEl("rect", { x: x, y: y, width: kc - 2, height: kc - 2, class: kv > 0 ? "f1" : "f2", "fill-opacity": Math.min(0.8, 0.15 + 0.12 * Math.abs(kv)).toFixed(2), rx: 2 }, g);
            svgEl("rect", { x: x, y: y, width: kc - 2, height: kc - 2, class: "c2", rx: 2, "stroke-opacity": 0.6 }, g);
            text(g, x + kc / 2 - 1, y + kc / 2 + 4, fm(kv, 0), "t tc", { "font-size": 12 });
            g.addEventListener("click", function (e) {
              var pt = svgPoint(svg, e, Wd, Hd);
              var up = !pt || pt[1] < y + kc / 2;
              kern[idx] = clamp(kern[idx] + (up ? 1 : -1), -9, 9);
              preset = "custom";
              sel.value = "custom";
              draw();
            });
          })(a * 3 + b, KX + b * kc, KY + a * kc);
        }
      text(svg, KX + 45, KY + 3 * kc + 16, fracStr(), "ts tc");
      text(svg, KX + 45, KY + 3 * kc + 44, "out = Σ kernel ⊙ window", "ts tc");
      text(svg, KX + 45, KY + 3 * kc + 70, tr("size = ") + "⌊(" + N + " + " + 2 * pad + " − 3)/" + stride + "⌋ + 1 = " + o, "ts tc");
      // output
      var vals = [],
        mx = 1e-9;
      for (var r = 0; r < o; r++) {
        vals.push([]);
        for (var q = 0; q < o; q++) {
          var cv = conv(r, q);
          vals[r].push(cv);
          mx = Math.max(mx, Math.abs(cv));
        }
      }
      var OX = 384,
        OY = 34,
        oc = Math.min(28, 168 / o);
      text(svg, OX, 20, tr("output ") + o + "×" + o, "ts");
      for (r = 0; r < o; r++)
        for (q = 0; q < o; q++) {
          (function (rr, qq) {
            var g = svgEl("g", { class: "nbw-cell" }, svg);
            var v = vals[rr][qq];
            svgEl("rect", { x: OX + qq * oc, y: OY + rr * oc, width: oc - 1, height: oc - 1, class: "fm" }, g);
            if (Math.abs(v) > 1e-9) svgEl("rect", { x: OX + qq * oc, y: OY + rr * oc, width: oc - 1, height: oc - 1, class: v > 0 ? "f1" : "f2", "fill-opacity": (0.85 * Math.abs(v) / mx).toFixed(2) }, g);
            if (oc >= 26) text(g, OX + qq * oc + oc / 2, OY + rr * oc + oc / 2 + 4, fm(v, Math.abs(v - Math.round(v)) < 1e-9 ? 0 : 1), "ts tc", { "font-size": 10 });
            function pick() {
              if (pos === rr * o + qq) return;
              stopPlay();
              pos = rr * o + qq;
              draw();
            }
            g.addEventListener("click", pick);
            g.addEventListener("mouseenter", pick);
          })(r, q);
        }
      svgEl("rect", { x: OX + q0 * oc - 1, y: OY + r0 * oc - 1, width: oc + 1, height: oc + 1, class: "c2 thick", rx: 2 }, svg);
      text(svg, OX, OY + o * oc + 18, "blue > 0, orange < 0", "ts");
      // the current dot product, term by term (non-zero terms only)
      var terms = [];
      for (a = 0; a < 3; a++)
        for (b = 0; b < 3; b++) {
          var pv = px(r0 * stride + a, q0 * stride + b);
          if (kern[a * 3 + b] && pv) terms.push(fm(kern[a * 3 + b], 0) + "·" + fm(pv, pv % 1 ? 1 : 0));
        }
      var sum = (terms.length ? terms.join(" + ").replace(/\+ −/g, "− ") : "0") + (fracStr() ? ") " + fracStr() : "");
      if (fracStr()) sum = "(" + sum;
      var used = (N + 2 * pad - 3) % stride;
      out.textContent =
        tr("Output size ⌊(n + 2p − k)/s⌋ + 1 = ⌊(") +
        N +
        " + " +
        2 * pad +
        " − 3)/" +
        stride +
        "⌋ + 1 = " +
        o +
        tr(". Window at output (") +
        r0 +
        ", " +
        q0 +
        "): " +
        sum +
        " = " +
        fm(vals[r0][q0], 2) +
        "." +
        (used ? tr(" With this stride the last ") + used + tr(" row(s)/column(s) of the padded input are never covered.") : "") +
        (preset === "edge-x" || preset === "edge-y" ? tr(" An edge filter responds only where brightness changes (blue: dark → bright, orange: bright → dark); flat regions give 0.") : "") +
        tr(" The same 9 weights are used at every position (weight sharing).");
    }
    draw();
  });

  // =====================================================================
  // diffusion: forward noising of a 2-D dataset, x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε
  // =====================================================================
  window.NBWidgets.register("diffusion", function (root, c) {
    var T = 1000;
    var sched = c.schedule === "cosine" ? "cosine" : "linear",
      t = c.t !== undefined ? c.t : 200,
      seed = 3;
    var AB = { linear: [1], cosine: [1] };
    var a = 1,
      s;
    for (s = 1; s <= T; s++) {
      a *= 1 - (1e-4 + ((0.02 - 1e-4) * (s - 1)) / (T - 1));
      AB.linear.push(a);
    }
    function fc(u) {
      var v = Math.cos(((u / T + 0.008) / 1.008) * (Math.PI / 2));
      return v * v;
    }
    a = 1;
    for (s = 1; s <= T; s++) {
      a *= 1 - Math.min(1 - fc(s) / fc(s - 1), 0.999);
      AB.cosine.push(a);
    }
    var r = H.rng(21),
      X0 = [];
    for (var i = 0; i < 240; i++) {
      var th = Math.PI * r(),
        up = i % 2 === 0;
      X0.push([up ? Math.cos(th) - 0.5 : 0.5 - Math.cos(th), up ? Math.sin(th) - 0.25 : 0.25 - Math.sin(th), up]);
      X0[i][0] += 0.06 * gauss(r);
      X0[i][1] += 0.06 * gauss(r);
    }
    var EPS;
    function noise() {
      var rr = H.rng(seed);
      EPS = X0.map(function () {
        return [gauss(rr), gauss(rr)];
      });
    }
    noise();
    var box = H.controls(root);
    select(
      box,
      "noise schedule",
      [
        ["linear", "linear β (DDPM)"],
        ["cosine", "cosine"],
      ],
      sched,
      function (v) {
        sched = v;
        draw();
      }
    );
    H.slider(box, {
      label: "time step t",
      min: 0,
      max: T,
      step: 5,
      value: t,
      oninput: function (v) {
        t = v;
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "New noise ε", function () {
      seed += 1;
      noise();
      draw();
    });
    var Wd = 540,
      Hd = 316,
      S = 290,
      P0 = 10,
      D = 3.2;
    var svg = H.makeSvg(root, Wd, Hd, "noised two-moons samples and the noise schedule");
    var out = H.readout(root);
    function PX(v) {
      return P0 + ((v + D) / (2 * D)) * S;
    }
    function PY(v) {
      return P0 + S - ((v + D) / (2 * D)) * S;
    }
    // static parts, built once
    svgEl("rect", { x: P0, y: P0, width: S, height: S, class: "ax" }, svg);
    svgEl("line", { class: "grid", x1: PX(0), y1: P0, x2: PX(0), y2: P0 + S }, svg);
    svgEl("line", { class: "grid", x1: P0, y1: PY(0), x2: P0 + S, y2: PY(0) }, svg);
    X0.forEach(function (p) {
      svgEl("circle", { cx: PX(p[0]).toFixed(1), cy: PY(p[1]).toFixed(1), r: 1.6, class: "fm" }, svg);
    });
    var dots = X0.map(function (p) {
      return svgEl("circle", { r: 2.6, class: p[2] ? "f1" : "f2", "fill-opacity": 0.85 }, svg);
    });
    var C0 = 352,
      C1 = 530,
      CY0 = 32,
      CY1 = 172;
    function CX(u) {
      return C0 + (u / T) * (C1 - C0);
    }
    function CY(v) {
      return CY1 - v * (CY1 - CY0);
    }
    var curves = svgEl("g", {}, svg),
      dyn = svgEl("g", {}, svg);
    function draw() {
      var ab = AB[sched][t],
        sa = Math.sqrt(ab),
        sn = Math.sqrt(1 - ab);
      X0.forEach(function (p, k) {
        dots[k].setAttribute("cx", PX(clamp(sa * p[0] + sn * EPS[k][0], -D, D)).toFixed(1));
        dots[k].setAttribute("cy", PY(clamp(sa * p[1] + sn * EPS[k][1], -D, D)).toFixed(1));
      });
      clear(curves);
      text(curves, C0, 20, "ᾱ_t: how much signal is left", "ts");
      svgEl("line", { class: "ax", x1: C0, y1: CY1, x2: C1, y2: CY1 }, curves);
      svgEl("line", { class: "ax", x1: C0, y1: CY0, x2: C0, y2: CY1 }, curves);
      [0, 0.5, 1].forEach(function (v) {
        svgEl("line", { class: "grid", x1: C0, y1: CY(v), x2: C1, y2: CY(v) }, curves);
        text(curves, C0 - 4, CY(v) + 4, fm(v, 1), "ts", { "text-anchor": "end" });
      });
      [0, 500, 1000].forEach(function (u) {
        text(curves, CX(u), CY1 + 14, String(u), u === T ? "ts" : "ts tc", u === T ? { "text-anchor": "end" } : {});
      });
      ["linear", "cosine"].forEach(function (k) {
        var pts = [];
        for (var u = 0; u <= T; u += 10) pts.push([CX(u), CY(AB[k][u])]);
        svgEl("path", { d: linePath(pts), class: k === sched ? "c1 thick" : "cm dash" }, curves);
      });
      text(curves, CX(T * 0.42), CY(AB.linear[420]) + 14, "linear", "ts");
      text(curves, CX(T * 0.62), CY(AB.cosine[620]) - 6, "cosine", "ts");
      clear(dyn);
      svgEl("line", { class: "c2 dash", x1: CX(t), y1: CY0, x2: CX(t), y2: CY1 }, dyn);
      svgEl("circle", { cx: CX(t), cy: CY(ab), r: 4, class: "f2" }, dyn);
      text(dyn, C0, 206, "t = " + t + "   ᾱ_t = " + fm(ab, 3), "t");
      [
        ["signal √ᾱ_t", sa, "f1"],
        ["noise √(1−ᾱ_t)", sn, "f2"],
      ].forEach(function (b, k) {
        var y = 226 + k * 34;
        text(dyn, C0, y, tr(b[0]) + " = " + fm(b[1], 2), "ts");
        svgEl("rect", { x: C0, y: y + 5, width: C1 - C0, height: 10, class: "fm", rx: 2 }, dyn);
        svgEl("rect", { x: C0, y: y + 5, width: Math.max(0, (C1 - C0) * b[1]).toFixed(1), height: 10, class: b[2], rx: 2 }, dyn);
      });
      var tl = AB.linear.findIndex(function (v) {
          return v < 0.1;
        }),
        tc = AB.cosine.findIndex(function (v) {
          return v < 0.1;
        });
      var snr = ab / Math.max(1 - ab, 1e-12);
      out.textContent =
        tr("Each point moves as x_t = √ᾱ_t·x₀ + √(1 − ᾱ_t)·ε with its own fixed noise ε (grey: the data x₀). At t = ") +
        t +
        tr(": signal-to-noise ratio ᾱ/(1 − ᾱ) = ") +
        (t === 0 ? "∞" : sci(snr)) +
        tr(". ᾱ_t falls below 0.1 at t = ") +
        tl +
        tr(" with the linear schedule but only at t = ") +
        tc +
        tr(" with the cosine one, which spends fewer steps on pure noise. At t = ") +
        T +
        tr(" the samples are very close to a standard Gaussian: the reverse (denoising) process starts there.");
    }
    draw();
  });

  // =====================================================================
  // rnn-unroll: gradient norm through time vs the recurrent weight's spectral radius
  // =====================================================================
  window.NBWidgets.register("rnn-unroll", function (root, c) {
    var rho = c.rho || 0.9,
      T = c.T || 30,
      useTanh = c.tanh === undefined ? true : !!c.tanh,
      n = 8;
    // a fixed random orthogonal matrix Q (Gram–Schmidt): W = ρQ has every singular value and |eigenvalue| equal to ρ
    var r = H.rng(5),
      Q = [];
    for (var i = 0; i < n; i++) {
      var v = [];
      for (var j = 0; j < n; j++) v.push(gauss(r));
      Q.forEach(function (q) {
        var d = 0;
        for (var k = 0; k < n; k++) d += q[k] * v[k];
        for (k = 0; k < n; k++) v[k] -= d * q[k];
      });
      var nr = Math.sqrt(
        v.reduce(function (s, x) {
          return s + x * x;
        }, 0)
      );
      Q.push(
        v.map(function (x) {
          return x / nr;
        })
      );
    }
    var U = [];
    for (i = 0; i < 60; i++) {
      U.push([]);
      for (j = 0; j < n; j++) U[i].push(0.8 * gauss(r));
    }
    var g0 = [];
    for (j = 0; j < n; j++) g0.push(gauss(r));
    var box = H.controls(root);
    H.slider(box, {
      label: "spectral radius ρ of W",
      min: 0.5,
      max: 1.5,
      step: 0.01,
      value: rho,
      fmt: function (x) {
        return x.toFixed(2);
      },
      oninput: function (x) {
        rho = x;
        draw();
      },
    });
    H.slider(box, {
      label: "sequence length T",
      min: 5,
      max: 60,
      step: 1,
      value: T,
      oninput: function (x) {
        T = x;
        draw();
      },
    });
    H.toggle(box, "tanh nonlinearity (off = linear RNN)", useTanh, function (x) {
      useTanh = x;
      draw();
    });
    var Wd = 540,
      Hd = 300,
      PX0 = 56,
      PX1 = 528,
      PY0 = 92,
      PY1 = 262,
      LG = 12;
    var svg = H.makeSvg(root, Wd, Hd, "gradient norm through time in an unrolled RNN");
    var out = H.readout(root);
    function norms() {
      // forward: h_t = tanh(ρQ h_{t-1} + u_t)
      var h = [],
        prev = [];
      for (j = 0; j < n; j++) prev.push(0);
      for (var t = 0; t < T; t++) {
        var nh = [];
        for (var a = 0; a < n; a++) {
          var s = U[t][a];
          for (var b = 0; b < n; b++) s += rho * Q[a][b] * prev[b];
          nh.push(useTanh ? Math.tanh(s) : s);
        }
        h.push(nh);
        prev = nh;
      }
      // backward: g_{t-1} = Wᵀ diag(1 − h_t²) g_t, starting from a unit vector at t = T
      var nr0 = Math.sqrt(
        g0.reduce(function (s, x) {
          return s + x * x;
        }, 0)
      );
      var g = g0.map(function (x) {
          return x / nr0;
        }),
        res = [];
      res[T - 1] = 1;
      for (t = T - 1; t > 0; t--) {
        var dg = g.map(function (x, k) {
          return useTanh ? x * (1 - h[t][k] * h[t][k]) : x;
        });
        var ng = [];
        for (b = 0; b < n; b++) {
          var s2 = 0;
          for (a = 0; a < n; a++) s2 += rho * Q[a][b] * dg[a];
          ng.push(s2);
        }
        g = ng;
        res[t - 1] = Math.sqrt(
          g.reduce(function (s, x) {
            return s + x * x;
          }, 0)
        );
      }
      return res;
    }
    function Y(lg) {
      return PY0 + ((LG - clamp(lg, -LG, LG)) / (2 * LG)) * (PY1 - PY0);
    }
    function draw() {
      clear(svg);
      var res = norms();
      var X = function (t) {
        return PX0 + (T === 1 ? 0 : (t / (T - 1)) * (PX1 - PX0));
      };
      // the unrolled chain as a strip: brighter = larger gradient
      text(svg, PX0, 18, "unrolled: h₁ → h₂ → … → h_T → loss; the gradient flows right to left", "ts");
      var cw = (PX1 - PX0) / T;
      for (var t = 0; t < T; t++) {
        var lg = Math.log10(Math.max(res[t], 1e-300));
        svgEl("rect", { x: (PX0 + t * cw).toFixed(1), y: 30, width: Math.max(1, cw - 1.5).toFixed(1), height: 24, class: "fm", rx: 2 }, svg);
        svgEl("rect", { x: (PX0 + t * cw).toFixed(1), y: 30, width: Math.max(1, cw - 1.5).toFixed(1), height: 24, class: lg >= 0 ? "f2" : "f1", "fill-opacity": clamp(Math.abs(lg) / 6, 0, 1).toFixed(2), rx: 2 }, svg);
      }
      text(svg, PX0, 70, "h₁", "ts");
      text(svg, PX1, 70, "h_T", "ts", { "text-anchor": "end" });
      text(svg, PX0 + (PX1 - PX0) / 2, 70, "orange: gradient > 1 (exploding), blue: < 1 (vanishing)", "ts tc");
      // the plot
      [-12, -6, 0, 6, 12].forEach(function (e) {
        svgEl("line", { class: e === 0 ? "ax" : "grid", x1: PX0, y1: Y(e), x2: PX1, y2: Y(e) }, svg);
        text(svg, PX0 - 6, Y(e) + 4, e === 0 ? "1" : "10" + sup(e), "ts", { "text-anchor": "end" });
      });
      text(svg, PX0 - 6, PY0 - 8, "‖∂L/∂h_t‖", "ts");
      var ref = [],
        pts = [];
      for (t = 0; t < T; t++) {
        ref.push([X(t), Y((T - 1 - t) * Math.log10(rho))]);
        pts.push([X(t), Y(Math.log10(Math.max(res[t], 1e-300)))]);
      }
      svgEl("path", { d: linePath(ref), class: "cm dash" }, svg);
      svgEl("path", { d: linePath(pts), class: "c1 thick" }, svg);
      text(svg, PX0, PY1 + 18, "t = 1", "ts");
      text(svg, PX1, PY1 + 18, "t = T = " + T, "ts", { "text-anchor": "end" });
      text(svg, PX0 + (PX1 - PX0) / 2, PY1 + 18, "dashed: ρ^(T−t)", "ts tc");
      var g1 = res[0],
        pr = Math.pow(rho, T - 1);
      out.textContent =
        tr("Backpropagation through time multiplies the gradient by Wᵀ·diag(tanh′) once per step. After ") +
        (T - 1) +
        tr(" steps back, ‖∂L/∂h₁‖ = ") +
        sci(g1) +
        " (ρ^" +
        (T - 1) +
        " = " +
        sci(pr) +
        "). " +
        (rho < 0.995 ? tr("ρ < 1: the gradient vanishes geometrically, so early inputs barely affect learning. ") : rho > 1.005 ? tr("ρ > 1: the linear RNN explodes geometrically (gradient clipping is the usual fix). ") : tr("ρ ≈ 1: the norm is preserved, the knife edge that LSTMs and GRUs try to stay on. ")) +
        (useTanh ? tr("tanh′ ≤ 1 can only shrink it further: saturated units vanish even when ρ > 1.") : tr("Without tanh the curve is exactly ρ^(T−t), because W = ρQ with Q orthogonal."));
    }
    draw();
  });
})();
