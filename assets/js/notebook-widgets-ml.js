// Interactive figures: ml widgets (Part II, chapters 1–4). Registered with the core in notebook-widgets.js.
// regression · bias-variance · logistic · knn · kmeans · pca · sgd · threshold · valley · gridworld · bandit · flow · proxy · attempts · superpose · lucky · model-fit · cam
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var T = H.T,
    TS = H.T; // TS: the translator inside the sgd widget, where T is the number of steps
  var svgEl = H.svgEl,
    text = H.text,
    clear = H.clear;
  var UID = 0;

  // ---------- shared helpers ----------
  function gauss(r) {
    var u = r() || 1e-12,
      v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  // Solve A x = b by Gaussian elimination with partial pivoting (A is small and square). Returns null if singular.
  function solve(A, b) {
    var n = b.length,
      M = A.map(function (row, i) {
        return row.slice().concat([b[i]]);
      });
    for (var col = 0; col < n; col++) {
      var piv = col;
      for (var r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
      if (Math.abs(M[piv][col]) < 1e-300) return null;
      var tmp = M[col];
      M[col] = M[piv];
      M[piv] = tmp;
      for (r = col + 1; r < n; r++) {
        var f = M[r][col] / M[col][col];
        if (f === 0) continue;
        for (var k = col; k <= n; k++) M[r][k] -= f * M[col][k];
      }
    }
    var x = new Array(n);
    for (var i = n - 1; i >= 0; i--) {
      var s = M[i][n];
      for (var j = i + 1; j < n; j++) s -= M[i][j] * x[j];
      x[i] = s / M[i][i];
    }
    for (i = 0; i < n; i++) if (!isFinite(x[i])) return null;
    return x;
  }
  // Least-squares polynomial in u (already scaled to about [-1, 1]): minimise (1/n) Σ (p(u) − y)² + λ Σ_{k≥1} a_k².
  function polyfit(us, ys, deg, lam) {
    var n = us.length,
      m = deg + 1,
      A = [],
      b = [],
      i,
      j;
    for (i = 0; i < m; i++) {
      A.push(new Array(m).fill(0));
      b.push(0);
    }
    for (var t = 0; t < n; t++) {
      var phi = [1];
      for (i = 1; i < m; i++) phi.push(phi[i - 1] * us[t]);
      for (i = 0; i < m; i++) {
        b[i] += (phi[i] * ys[t]) / n;
        for (j = 0; j < m; j++) A[i][j] += (phi[i] * phi[j]) / n;
      }
    }
    // a tiny jitter keeps the system solvable when there are more coefficients than points
    var jit = m > n ? 1e-9 : 1e-13;
    for (i = 0; i < m; i++) A[i][i] += (i > 0 ? lam : 0) + jit;
    return solve(A, b) || new Array(m).fill(0);
  }
  function polyval(a, u) {
    var s = 0;
    for (var k = a.length - 1; k >= 0; k--) s = s * u + a[k];
    return s;
  }
  // coefficients in x of p((x − c)/s)
  function rawCoefs(a, c, s) {
    var out = new Array(a.length).fill(0),
      pw = [1]; // coefficients of ((x − c)/s)^k
    for (var k = 0; k < a.length; k++) {
      for (var i = 0; i < pw.length; i++) out[i] += a[k] * pw[i];
      var nx = new Array(pw.length + 1).fill(0);
      for (i = 0; i < pw.length; i++) {
        nx[i + 1] += pw[i] / s;
        nx[i] -= (pw[i] * c) / s;
      }
      pw = nx;
    }
    return out;
  }
  function polyString(a) {
    var s = "ŷ = " + a[0].toFixed(2).replace("-", "−");
    for (var k = 1; k < a.length; k++) {
      var v = a[k];
      s += (v < 0 ? " − " : " + ") + Math.abs(v).toFixed(2) + "x" + (k === 1 ? "" : k === 2 ? "²" : "³");
    }
    return s;
  }
  function ticks(lo, hi, n) {
    var span = hi - lo,
      step = Math.pow(10, Math.floor(Math.log(span / n) / Math.LN10)),
      err = span / n / step;
    if (err >= 7.5) step *= 10;
    else if (err >= 3.5) step *= 5;
    else if (err >= 1.5) step *= 2;
    var out = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v / step) * step);
    return out;
  }
  function fmtTick(v) {
    return String(+v.toFixed(4));
  }
  function fmtErr(v) {
    if (v === 0 || Math.abs(v) < 5e-4) return v < 5e-7 ? "0.000" : v.toExponential(1);
    if (v >= 1000) return v.toExponential(1);
    return v.toFixed(v >= 10 ? 1 : 3);
  }
  // Linear map between a data box and a pixel box.
  function frame(px0, px1, py0, py1, x0, x1, y0, y1) {
    return {
      px0: px0,
      px1: px1,
      py0: py0,
      py1: py1,
      x0: x0,
      x1: x1,
      y0: y0,
      y1: y1,
      X: function (x) {
        return px0 + ((x - x0) / (x1 - x0)) * (px1 - px0);
      },
      Y: function (y) {
        return py1 - ((y - y0) / (y1 - y0)) * (py1 - py0);
      },
      ix: function (p) {
        return x0 + ((p - px0) / (px1 - px0)) * (x1 - x0);
      },
      iy: function (p) {
        return y0 + ((py1 - p) / (py1 - py0)) * (y1 - y0);
      },
      inside: function (p) {
        return p[0] >= px0 && p[0] <= px1 && p[1] >= py0 && p[1] <= py1;
      },
    };
  }
  // Axes with tick labels for a frame.
  function axes(g, F, nx, ny, xlab, ylab) {
    ticks(F.x0, F.x1, nx || 5).forEach(function (v) {
      svgEl("line", { class: "grid", x1: F.X(v), y1: F.py0, x2: F.X(v), y2: F.py1 }, g);
      text(g, F.X(v), F.py1 + 14, fmtTick(v), "ts tc");
    });
    ticks(F.y0, F.y1, ny || 5).forEach(function (v) {
      svgEl("line", { class: "grid", x1: F.px0, y1: F.Y(v), x2: F.px1, y2: F.Y(v) }, g);
      text(g, F.px0 - 5, F.Y(v) + 4, fmtTick(v), "ts", { "text-anchor": "end" });
    });
    svgEl("rect", { x: F.px0, y: F.py0, width: F.px1 - F.px0, height: F.py1 - F.py0, class: "cm thin", "stroke-opacity": 0.25 }, g);
    if (xlab) text(g, F.px1, F.py1 + 28, xlab, "ts", { "text-anchor": "end" });
    if (ylab) text(g, F.px0 + 4, F.py0 + 12, ylab, "ts");
  }
  function clipRect(svg, F, id) {
    var defs = svgEl("defs", {}, svg);
    var cp = svgEl("clipPath", { id: id }, defs);
    svgEl("rect", { x: F.px0, y: F.py0, width: F.px1 - F.px0, height: F.py1 - F.py0 }, cp);
    return "url(#" + id + ")";
  }
  function newId() {
    return "nbw-ml-clip-" + ++UID;
  }
  // A marker shape (0 circle, 1 square, 2 triangle) so classes differ by shape as well as colour.
  function marker(g, shape, x, y, r, cls, extra) {
    var a;
    if (shape === 1) a = svgEl("rect", { x: x - r * 0.88, y: y - r * 0.88, width: r * 1.76, height: r * 1.76, class: cls }, g);
    else if (shape === 2)
      a = svgEl(
        "polygon",
        { points: [x, y - r * 1.15, x + r * 1.05, y + r * 0.7, x - r * 1.05, y + r * 0.7].map(function (v) {
            return v.toFixed(1);
          }).join(" "), class: cls },
        g
      );
    else a = svgEl("circle", { cx: x, cy: y, r: r, class: cls }, g);
    if (extra) for (var k in extra) a.setAttribute(k, extra[k]);
    return a;
  }
  var FILL = ["f1", "f2", "f3"],
    STROKE = ["c1", "c2", "c3"];
  // A labelled <select>; options [[value, label], ...].
  function select(box, label, options, value, onchange) {
    var wrap = H.htmlEl("label", { class: "nbw-ctl" }, box);
    H.htmlEl("span", { class: "nbw-label" }, wrap, T(label));
    var s = H.htmlEl("select", {}, wrap);
    options.forEach(function (o) {
      var op = H.htmlEl("option", { value: o[0] }, s, T(o[1]));
      if (o[0] === value) op.selected = true;
    });
    s.addEventListener("change", function () {
      onchange(s.value);
    });
    return s;
  }
  // Move a slider made by H.slider without firing its oninput.
  function setSlider(input, v, fmt) {
    input.value = v;
    var b = input.parentNode && input.parentNode.querySelector("b");
    if (b) b.textContent = fmt ? fmt(v) : String(v);
  }
  function evPoint(svg, Wd, Hd, e) {
    var r = svg.getBoundingClientRect();
    var t = e.touches && e.touches.length ? e.touches[0] : e.changedTouches && e.changedTouches.length ? e.changedTouches[0] : e;
    var w = r.width || Wd,
      hh = r.height || Hd;
    return [((t.clientX - r.left) / w) * Wd, ((t.clientY - r.top) / hh) * Hd, Wd / w];
  }
  // Mouse + touch handling in viewBox coordinates. h.down(p, ev, isTouch) returns true to start a drag;
  // h.move(p) while dragging; h.up(); h.tap(p) for a touch tap that did not start a drag. p = [x, y, scale].
  function pointer(svg, Wd, Hd, h) {
    var drag = false,
      tStart = null;
    function pt(e) {
      return evPoint(svg, Wd, Hd, e);
    }
    svg.addEventListener("mousedown", function (e) {
      if (h.down && h.down(pt(e), e, false)) {
        drag = true;
        e.preventDefault();
      }
    });
    window.addEventListener("mousemove", function (e) {
      if (drag && h.move) h.move(pt(e));
    });
    window.addEventListener("mouseup", function () {
      if (drag) {
        drag = false;
        if (h.up) h.up();
      }
    });
    svg.addEventListener(
      "touchstart",
      function (e) {
        if (e.touches.length !== 1) return;
        var p = pt(e);
        if (h.down && h.down(p, e, true)) {
          drag = true;
          e.preventDefault();
        } else tStart = [e.touches[0].clientX, e.touches[0].clientY, p];
      },
      { passive: false }
    );
    svg.addEventListener(
      "touchmove",
      function (e) {
        if (drag) {
          e.preventDefault();
          if (h.move) h.move(pt(e));
        } else if (tStart && e.touches.length) {
          var t = e.touches[0];
          if (Math.abs(t.clientX - tStart[0]) + Math.abs(t.clientY - tStart[1]) > 10) tStart = null;
        }
      },
      { passive: false }
    );
    svg.addEventListener("touchend", function () {
      if (drag) {
        drag = false;
        if (h.up) h.up();
      } else if (tStart && h.tap) h.tap(tStart[2]);
      tStart = null;
    });
  }
  function nearestIdx(list, toPx, p, radius) {
    var best = -1,
      bd = radius * radius;
    list.forEach(function (q, i) {
      var s = toPx(q),
        d = (s[0] - p[0]) * (s[0] - p[0]) + (s[1] - p[1]) * (s[1] - p[1]);
      if (d <= bd) {
        bd = d;
        best = i;
      }
    });
    return best;
  }
  function pathOf(xs, f, F) {
    var d = "";
    xs.forEach(function (x, i) {
      var y = f(x);
      if (!isFinite(y)) y = y > 0 ? 1e6 : -1e6;
      var py = Math.max(-5000, Math.min(5000, F.Y(y)));
      d += (i ? " L" : "M") + F.X(x).toFixed(1) + "," + py.toFixed(1);
    });
    return d;
  }
  function linspace(a, b, n) {
    var out = [];
    for (var i = 0; i < n; i++) out.push(a + ((b - a) * i) / (n - 1));
    return out;
  }

  // ---------- regression: polynomial least squares with draggable points ----------
  window.NBWidgets.register("regression", function (root, c) {
    // default: ten noisy samples of sin(2πx), the dataset of Overfitting and Generalization (Figure 1)
    var DEF = [
      [0, -0.17],
      [0.111, 0.742],
      [0.222, 0.889],
      [0.333, 0.593],
      [0.444, 0.52],
      [0.556, -0.428],
      [0.667, -0.853],
      [0.778, -0.804],
      [0.889, -0.009],
      [1, -0.121],
    ];
    var custom = !!(c.points && c.points.length >= 2);
    var pts = (custom ? c.points : DEF).map(function (p) {
      return [+p[0], +p[1]];
    });
    var MAXD = 9,
      MAXP = 40;
    var deg = Math.max(0, Math.min(MAXD, c.degree !== undefined ? c.degree : 1));
    var showTest = !!c.test,
      ridge = !!c.ridge,
      squares = !!c.squares,
      lam = ridge ? c.lambda || 0 : 0;
    var r = H.rng(c.seed || 11),
      i;
    // held-out points: given, or fresh samples from the curve the training points came from
    var tpts = [];
    if (c.test_points) tpts = c.test_points.map(function (p) {
        return [+p[0], +p[1]];
      });
    else if (!custom) {
      for (i = 0; i < 30; i++) {
        var tx = r();
        tpts.push([tx, Math.sin(2 * Math.PI * tx) + 0.25 * gauss(r)]);
      }
    } else {
      // no truth known: use a cubic through the given points plus noise of the size of its residuals
      var mx = Math.min.apply(null, pts.map(function (p) {
          return p[0];
        })),
        Mx = Math.max.apply(null, pts.map(function (p) {
          return p[0];
        }));
      var cc = (mx + Mx) / 2,
        ss = (Mx - mx) / 2 || 1;
      var a3 = polyfit(pts.map(function (p) {
          return (p[0] - cc) / ss;
        }), pts.map(function (p) {
          return p[1];
        }), Math.min(3, pts.length - 1), 0);
      var sd = Math.sqrt(pts.reduce(function (s, p) {
          var e = p[1] - polyval(a3, (p[0] - cc) / ss);
          return s + e * e;
        }, 0) / Math.max(1, pts.length - 4)) || 0.1;
      for (i = 0; i < 30; i++) {
        var u = 2 * r() - 1;
        tpts.push([cc + ss * u, polyval(a3, u) + sd * gauss(r)]);
      }
    }
    // plotting window (fixed, so toggling held-out points does not rescale)
    var all = pts.concat(tpts);
    function range(k, pad) {
      var lo = Math.min.apply(null, all.map(function (p) {
          return p[k];
        })),
        hi = Math.max.apply(null, all.map(function (p) {
          return p[k];
        }));
      var s = hi - lo || 1;
      return [lo - pad * s, hi + pad * s];
    }
    var xl = c.xlim || range(0, 0.06),
      yl = c.ylim || range(1, 0.15);
    var cx = (xl[0] + xl[1]) / 2,
      sx = (xl[1] - xl[0]) / 2;
    function U(x) {
      return (x - cx) / sx;
    }

    var box = H.controls(root);
    H.slider(box, {
      label: "polynomial degree",
      min: 0,
      max: MAXD,
      step: 1,
      value: deg,
      oninput: function (v) {
        deg = v;
        draw();
      },
    });
    if (ridge)
      H.slider(box, {
        label: "ridge λ",
        min: -5,
        max: 1,
        step: 0.25,
        value: lam > 0 ? Math.max(-5, Math.min(1, Math.log(lam) / Math.LN10)) : -5,
        fmt: function (v) {
          if (v <= -5) return T("0 (off)");
          var l = Math.pow(10, v);
          return l < 0.01 ? l.toExponential(1) : String(+l.toPrecision(2));
        },
        oninput: function (v) {
          lam = v <= -5 ? 0 : Math.pow(10, v);
          draw();
        },
      });
    H.toggle(box, "held-out points (fresh data from the same source) and their MSE", showTest, function (v) {
      showTest = v;
      draw();
    });
    H.toggle(box, "draw each squared residual as a square", squares, function (v) {
      squares = v;
      draw();
    });
    var Wd = 540,
      Hd = 300;
    var F = frame(44, 360, 12, 262, xl[0], xl[1], yl[0], yl[1]);
    var svg = H.makeSvg(root, Wd, Hd, "polynomial least-squares fit with residuals, and error against degree");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    var clipId = newId();

    function mse(a, P) {
      if (!P.length) return 0;
      return P.reduce(function (s, p) {
          var e = polyval(a, U(p[0])) - p[1];
          return s + e * e;
        }, 0) / P.length;
    }
    function draw() {
      clear(svg);
      var us = pts.map(function (p) {
          return U(p[0]);
        }),
        ys = pts.map(function (p) {
          return p[1];
        });
      var fits = [],
        tr = [],
        te = [];
      for (var d = 0; d <= MAXD; d++) {
        var fa = polyfit(us, ys, d, lam);
        fits.push(fa);
        tr.push(mse(fa, pts));
        te.push(mse(fa, tpts));
      }
      var a = fits[deg];
      var clip = clipRect(svg, F, clipId);
      axes(svg, F, 6, 5, "x", "y");
      var g = svgEl("g", { "clip-path": clip }, svg);
      // residuals (and their squares)
      pts.forEach(function (p) {
        var yh = polyval(a, U(p[0]));
        var X = F.X(p[0]),
          Y1 = F.Y(p[1]),
          Y2 = F.Y(yh);
        if (squares) {
          var side = Math.abs(Y1 - Y2);
          svgEl("rect", { x: X, y: Math.min(Y1, Y2), width: side, height: side, class: "fm" }, g);
        }
        svgEl("line", { x1: X, y1: Y1, x2: X, y2: Y2, class: "c2 dash" }, g);
      });
      svgEl("path", {
          d: pathOf(linspace(xl[0], xl[1], 241), function (x) {
            return polyval(a, U(x));
          }, F),
          class: "c1 thick",
        }, g);
      if (showTest)
        tpts.forEach(function (p) {
          svgEl("circle", { cx: F.X(p[0]), cy: F.Y(p[1]), r: 3.6, class: "c3" }, g);
        });
      pts.forEach(function (p) {
        svgEl("circle", { cx: F.X(p[0]), cy: F.Y(p[1]), r: 5, class: "f2" }, svg);
      });

      // right panel: MSE against degree (log scale)
      var vals = tr.concat(showTest ? te : []).map(function (v) {
        return Math.log(Math.max(v, 1e-4)) / Math.LN10;
      });
      var lo = Math.floor(Math.min.apply(null, vals)),
        hi = Math.ceil(Math.max.apply(null, vals));
      if (hi - lo < 2) lo = hi - 2;
      var P = frame(410, 530, 34, 226, -0.4, 9.4, lo, hi);
      text(svg, 470, 18, "MSE against degree", "ts tc");
      for (var e = lo; e <= hi; e++) {
        svgEl("line", { class: "grid", x1: P.px0, y1: P.Y(e), x2: P.px1, y2: P.Y(e) }, svg);
        text(svg, P.px0 - 4, P.Y(e) + 4, e >= 0 ? String(Math.pow(10, e)) : "1e" + e, "ts", { "text-anchor": "end" });
      }
      svgEl("line", { class: "ax", x1: P.px0, y1: P.py1, x2: P.px1, y2: P.py1 }, svg);
      [0, 3, 6, 9].forEach(function (d) {
        text(svg, P.X(d), P.py1 + 14, String(d), "ts tc");
      });
      text(svg, 470, P.py1 + 28, "degree", "ts tc");
      svgEl("line", { class: "cm dash", x1: P.X(deg), y1: P.py0, x2: P.X(deg), y2: P.py1 }, svg);
      function curve(arr, cls) {
        var dd = arr
          .map(function (v, k) {
            return (k ? "L" : "M") + P.X(k).toFixed(1) + "," + P.Y(Math.log(Math.max(v, 1e-4)) / Math.LN10).toFixed(1);
          })
          .join(" ");
        svgEl("path", { d: dd, class: cls + " thick" }, svg);
        svgEl("circle", { cx: P.X(deg), cy: P.Y(Math.log(Math.max(arr[deg], 1e-4)) / Math.LN10), r: 3.5, class: cls === "c2" ? "f2" : "f3" }, svg);
      }
      curve(tr, "c2");
      if (showTest) curve(te, "c3");
      svgEl("line", { class: "c2 thick", x1: 412, y1: 278, x2: 428, y2: 278 }, svg);
      text(svg, 432, 282, "train", "ts");
      if (showTest) {
        svgEl("line", { class: "c3 thick", x1: 470, y1: 278, x2: 486, y2: 278 }, svg);
        text(svg, 490, 282, "held-out", "ts");
      }

      // readout
      var s = T("degree ") + deg + " (" + (deg + 1) + T(deg ? " coefficients, " : " coefficient, ") + pts.length + T(" points) · train MSE ") + fmtErr(tr[deg]);
      if (showTest) s += T(" · held-out MSE ") + fmtErr(te[deg]);
      if (ridge) s += " · λ = " + (lam ? +lam.toPrecision(2) : 0);
      if (deg <= 3 && !lam) s += " · " + polyString(rawCoefs(a, cx, sx));
      var best = 0;
      for (d = 1; d <= MAXD; d++) if (te[d] < te[best]) best = d;
      if (showTest && deg > best && te[deg] > 1.3 * te[best])
        s += T(" → overfitting: train error is low but held-out error is ") + (te[deg] / te[best]).toFixed(1) + T("× its minimum (degree ") + best + ")";
      else if (showTest && deg < best && te[deg] > 1.3 * te[best]) s += T(" → underfitting: a higher degree lowers both errors");
      else if (deg + 1 >= pts.length && !lam) s += T(" → with as many coefficients as points the curve can pass through every point");
      if (ridge && lam >= 0.1) s += T(" → a large λ flattens the curve toward a constant (underfitting)");
      else if (ridge && lam > 0 && deg >= 6) s += T(" → the penalty keeps the high-degree coefficients small, so the curve stops wiggling");
      s += T(" · drag points, click empty space to add, double-click or shift-click to remove");
      out.textContent = s;
    }

    function toPx(p) {
      return [F.X(p[0]), F.Y(p[1])];
    }
    function clampPt(p) {
      return [Math.max(xl[0], Math.min(xl[1], F.ix(p[0]))), Math.max(yl[0], Math.min(yl[1], F.iy(p[1])))];
    }
    function remove(k) {
      if (pts.length <= 2) return;
      pts.splice(k, 1);
      draw();
    }
    var dragI = -1,
      lastTap = { t: 0, i: -1 };
    pointer(svg, Wd, Hd, {
      down: function (p, e, touch) {
        var k = nearestIdx(pts, toPx, p, (touch ? 20 : 10) * Math.max(1, p[2]));
        if (k >= 0 && (e.shiftKey || (touch && Date.now() - lastTap.t < 400 && lastTap.i === k))) {
          remove(k);
          return false;
        }
        if (touch && k >= 0) lastTap = { t: Date.now(), i: k };
        if (k >= 0) {
          dragI = k;
          return true;
        }
        if (touch || !F.inside(p) || pts.length >= MAXP) return false;
        pts.push(clampPt(p));
        dragI = pts.length - 1;
        draw();
        return true;
      },
      move: function (p) {
        if (dragI < 0) return;
        pts[dragI] = clampPt(p);
        draw();
      },
      up: function () {
        dragI = -1;
      },
      tap: function (p) {
        if (F.inside(p) && pts.length < MAXP) {
          pts.push(clampPt(p));
          draw();
        }
      },
    });
    svg.addEventListener("dblclick", function (e) {
      var p = evPoint(svg, Wd, Hd, e);
      var k = nearestIdx(pts, toPx, p, 12 * Math.max(1, p[2]));
      if (k >= 0) remove(k);
    });
    draw();
  });

  // ---------- bias-variance: many resampled fits of one degree ----------
  window.NBWidgets.register("bias-variance", function (root, c) {
    var deg = Math.max(0, Math.min(9, c.degree !== undefined ? c.degree : 3)),
      n = c.n || 10,
      sigma = c.noise || 0.25,
      M = c.datasets || 30,
      seed = c.seed || 5;
    var MAXD = 9;
    function f(x) {
      return Math.sin(2 * Math.PI * x);
    }
    var G = linspace(0, 1, 101),
      GU = G.map(function (x) {
        return 2 * x - 1;
      }),
      FG = G.map(f);
    var stats = null; // per degree: {preds: M × 101, mean, bias2, vari}
    var first = null;
    function compute() {
      var r = H.rng(seed * 977 + 13);
      var sets = [];
      for (var m = 0; m < M; m++) {
        var xs = [],
          ys = [];
        for (var i = 0; i < n; i++) {
          var x = i / (n - 1); // the inputs stay fixed; only the noise is resampled
          xs.push(x);
          ys.push(f(x) + sigma * gauss(r));
        }
        sets.push([xs, ys]);
      }
      first = sets[0];
      stats = [];
      for (var d = 0; d <= MAXD; d++) {
        var preds = sets.map(function (s) {
          var a = polyfit(s[0].map(function (x) {
              return 2 * x - 1;
            }), s[1], d, 0);
          return GU.map(function (u) {
            return polyval(a, u);
          });
        });
        var mean = G.map(function (_, g) {
          var s = 0;
          for (var m2 = 0; m2 < M; m2++) s += preds[m2][g];
          return s / M;
        });
        var b2 = 0,
          v = 0;
        G.forEach(function (_, g) {
          b2 += (mean[g] - FG[g]) * (mean[g] - FG[g]);
          var s = 0;
          for (var m2 = 0; m2 < M; m2++) s += (preds[m2][g] - mean[g]) * (preds[m2][g] - mean[g]);
          v += s / M;
        });
        stats.push({ preds: preds, mean: mean, bias2: b2 / G.length, vari: v / G.length });
      }
    }
    var box = H.controls(root);
    H.slider(box, {
      label: "polynomial degree",
      min: 0,
      max: MAXD,
      step: 1,
      value: deg,
      oninput: function (v) {
        deg = v;
        draw();
      },
    });
    H.slider(box, {
      label: "points per dataset n",
      min: 5,
      max: 60,
      step: 1,
      value: n,
      oninput: function (v) {
        n = v;
        compute();
        draw();
      },
    });
    H.slider(box, {
      label: "noise σ",
      min: 0.05,
      max: 0.6,
      step: 0.05,
      value: sigma,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        sigma = v;
        compute();
        draw();
      },
    });
    var btns = H.htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Resample datasets", function () {
      seed++;
      compute();
      draw();
    });
    var Wd = 540,
      Hd = 300;
    var F = frame(44, 360, 12, 252, 0, 1, -2, 2);
    var svg = H.makeSvg(root, Wd, Hd, "many polynomial fits to resampled data, their mean, and bias and variance against degree");
    var out = H.readout(root);
    var clipId = newId();
    function draw() {
      clear(svg);
      var st = stats[deg];
      var clip = clipRect(svg, F, clipId);
      axes(svg, F, 5, 4);
      var g = svgEl("g", { "clip-path": clip }, svg);
      st.preds.forEach(function (pr) {
        var d = pr
          .map(function (v, k) {
            return (k ? "L" : "M") + F.X(G[k]).toFixed(1) + "," + Math.max(-5000, Math.min(5000, F.Y(v))).toFixed(1);
          })
          .join(" ");
        svgEl("path", { d: d, class: "c1 thin", "stroke-opacity": 0.35 }, g);
      });
      svgEl("path", { d: pathOf(G, f, F), class: "c3 thick dash" }, g);
      svgEl("path", {
          d: pathOf(G, function (x) {
            return st.mean[Math.round(x * 100)];
          }, F),
          class: "c2 thick",
        }, g);
      first[0].forEach(function (x, k) {
        svgEl("circle", { cx: F.X(x), cy: F.Y(first[1][k]), r: 2.6, class: "f1", "fill-opacity": 0.8 }, g);
      });
      // legend
      svgEl("line", { class: "c1 thin", x1: 52, y1: 280, x2: 68, y2: 280 }, svg);
      text(svg, 72, 284, M + T(" fits"), "ts");
      svgEl("line", { class: "c2 thick", x1: 128, y1: 280, x2: 144, y2: 280 }, svg);
      text(svg, 148, 284, "mean fit", "ts");
      svgEl("line", { class: "c3 thick dash", x1: 214, y1: 280, x2: 230, y2: 280 }, svg);
      text(svg, 234, 284, "truth sin(2πx)", "ts");

      // right panel: bias², variance and their sum against degree
      var b2 = stats.map(function (s) {
          return s.bias2;
        }),
        va = stats.map(function (s) {
          return s.vari;
        }),
        tot = stats.map(function (s) {
          return s.bias2 + s.vari + sigma * sigma;
        });
      function lg(v) {
        return Math.log(Math.max(1e-4, Math.min(1e4, v))) / Math.LN10;
      }
      var all = b2.concat(va, tot).map(lg);
      var lo = Math.floor(Math.min.apply(null, all)),
        hi = Math.ceil(Math.max.apply(null, all));
      if (hi - lo < 2) lo = hi - 2;
      var P = frame(410, 530, 34, 226, -0.4, 9.4, lo, hi);
      text(svg, 470, 18, "error against degree", "ts tc");
      for (var e = lo; e <= hi; e++) {
        svgEl("line", { class: "grid", x1: P.px0, y1: P.Y(e), x2: P.px1, y2: P.Y(e) }, svg);
        text(svg, P.px0 - 4, P.Y(e) + 4, e >= 0 ? String(Math.pow(10, e)) : "1e" + e, "ts", { "text-anchor": "end" });
      }
      svgEl("line", { class: "ax", x1: P.px0, y1: P.py1, x2: P.px1, y2: P.py1 }, svg);
      [0, 3, 6, 9].forEach(function (d) {
        text(svg, P.X(d), P.py1 + 14, String(d), "ts tc");
      });
      text(svg, 470, P.py1 + 28, "degree", "ts tc");
      svgEl("line", { class: "cm dash", x1: P.X(deg), y1: P.py0, x2: P.X(deg), y2: P.py1 }, svg);
      svgEl("line", { class: "cm thin", x1: P.px0, y1: P.Y(lg(sigma * sigma)), x2: P.px1, y2: P.Y(lg(sigma * sigma)) }, svg);
      text(svg, P.px1 - 2, P.Y(lg(sigma * sigma)) - 4, "noise σ²", "ts", { "text-anchor": "end" });
      [
        [b2, "c2", "f2"],
        [va, "c1", "f1"],
        [tot, "c3", "f3"],
      ].forEach(function (q) {
        var d = q[0]
          .map(function (v, k) {
            return (k ? "L" : "M") + P.X(k).toFixed(1) + "," + P.Y(lg(v)).toFixed(1);
          })
          .join(" ");
        svgEl("path", { d: d, class: q[1] + " thick" }, svg);
        svgEl("circle", { cx: P.X(deg), cy: P.Y(lg(q[0][deg])), r: 3.5, class: q[2] }, svg);
      });
      svgEl("line", { class: "c2 thick", x1: 396, y1: 266, x2: 410, y2: 266 }, svg);
      text(svg, 413, 270, "bias²", "ts");
      svgEl("line", { class: "c1 thick", x1: 452, y1: 266, x2: 466, y2: 266 }, svg);
      text(svg, 469, 270, "variance", "ts");
      svgEl("line", { class: "c3 thick", x1: 396, y1: 286, x2: 410, y2: 286 }, svg);
      text(svg, 413, 290, "sum + σ² (test MSE)", "ts");

      var best = 0;
      tot.forEach(function (v, k) {
        if (v < tot[best]) best = k;
      });
      out.textContent =
        T("degree ") +
        deg +
        ", " +
        M +
        T(" datasets of ") +
        n +
        T(" noisy points: bias² = ") +
        fmtErr(st.bias2) +
        T(", variance = ") +
        fmtErr(st.vari) +
        T(", noise σ² = ") +
        (sigma * sigma).toFixed(3) +
        T(" → expected test MSE ≈ ") +
        fmtErr(st.bias2 + st.vari + sigma * sigma) +
        T(" (averaged over x in [0, 1]) · best degree here: ") +
        best +
        T(" · low degrees miss the wave (bias), high degrees chase each dataset's noise (variance); more points per dataset shrink the variance");
    }
    compute();
    draw();
  });

  // ---------- logistic regression in 1-D or 2-D ----------
  function softplus(t) {
    return t > 0 ? t + Math.log(1 + Math.exp(-t)) : Math.log(1 + Math.exp(t));
  }
  function sigmoid(z) {
    return z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  }
  // where the line w1 x + w2 y + b = k crosses the frame's box
  function clipLine(w1, w2, b, k, F) {
    var P = [],
      eps = 1e-12;
    if (Math.abs(w2) > eps)
      [F.x0, F.x1].forEach(function (x) {
        var y = (k - b - w1 * x) / w2;
        if (y >= F.y0 - 1e-9 && y <= F.y1 + 1e-9) P.push([x, y]);
      });
    if (Math.abs(w1) > eps)
      [F.y0, F.y1].forEach(function (y) {
        var x = (k - b - w2 * y) / w1;
        if (x >= F.x0 - 1e-9 && x <= F.x1 + 1e-9) P.push([x, y]);
      });
    var U = [];
    P.forEach(function (p) {
      if (!U.some(function (q) {
          return Math.abs(q[0] - p[0]) + Math.abs(q[1] - p[1]) < 1e-9;
        }))
        U.push(p);
    });
    return U.length >= 2 ? [U[0], U[1]] : null;
  }
  // the part of the frame's box where sign·(w1 x + w2 y + b) ≥ 0 (Sutherland–Hodgman against one half-plane)
  function halfPlane(w1, w2, b, sign, F) {
    var poly = [
      [F.x0, F.y0],
      [F.x1, F.y0],
      [F.x1, F.y1],
      [F.x0, F.y1],
    ];
    function val(p) {
      return sign * (w1 * p[0] + w2 * p[1] + b);
    }
    var outP = [];
    for (var i = 0; i < poly.length; i++) {
      var A = poly[i],
        B = poly[(i + 1) % poly.length],
        va = val(A),
        vb = val(B);
      if (va >= 0) outP.push(A);
      if ((va >= 0) !== (vb >= 0)) {
        var t = va / (va - vb);
        outP.push([A[0] + t * (B[0] - A[0]), A[1] + t * (B[1] - A[1])]);
      }
    }
    return outP;
  }
  window.NBWidgets.register("logistic", function (root, c) {
    var dim = c.dim === 1 ? 1 : 2;
    var DEF1 = [
      [-3, 0], [-2.4, 0], [-2, 0], [-1.5, 0], [-1.1, 0], [-0.6, 0], [-0.2, 0], [0.6, 0],
      [-0.8, 1], [0.1, 1], [0.5, 1], [0.9, 1], [1.4, 1], [1.9, 1], [2.5, 1], [3.1, 1],
    ];
    var DEF2 = [
      [0.5, 0.8, 0], [1.2, 0.4, 0], [0.8, 1.6, 0], [1.6, 1.1, 0], [0.3, 2.1, 0], [2.0, 0.3, 0], [2.6, 0.9, 0], [1.9, 1.8, 0], [0.6, 0.2, 0],
      [1.0, 1.5, 1], [2.5, 1.6, 1], [3.2, 0.9, 1], [1.8, 2.6, 1], [2.9, 2.4, 1], [3.6, 1.8, 1], [1.1, 3.1, 1], [2.3, 3.4, 1], [3.4, 3.0, 1], [0.9, 2.6, 1],
    ];
    var pts = (c.points || (dim === 1 ? DEF1 : DEF2)).map(function (p) {
      return p.map(Number);
    });
    var w0 = dim === 1 ? [typeof c.w === "number" ? c.w : 1] : Array.isArray(c.w) ? c.w.slice(0, 2) : [1, 1];
    var b0 = typeof c.b === "number" ? c.b : dim === 1 ? 0 : -3;
    var w = w0.slice(),
      b = b0,
      steps = 0;
    var WMAX = 8,
      BMAX = dim === 1 ? 10 : 20;
    function feats(p) {
      return dim === 1 ? [p[0]] : [p[0], p[1]];
    }
    function label(p) {
      return dim === 1 ? p[1] : p[2];
    }
    function score(x) {
      var z = b;
      for (var j = 0; j < dim; j++) z += w[j] * x[j];
      return z;
    }
    // step size 1/L for the mean log-loss, L = λmax(mean x̃x̃ᵀ)/4 (x̃ = features plus a 1)
    var lr = (function () {
      var m = dim + 1,
        S = [];
      for (var i = 0; i < m; i++) S.push(new Array(m).fill(0));
      pts.forEach(function (p) {
        var x = feats(p).concat([1]);
        for (var i2 = 0; i2 < m; i2++) for (var j = 0; j < m; j++) S[i2][j] += (x[i2] * x[j]) / pts.length;
      });
      var v = new Array(m).fill(1),
        lam = 1;
      for (var it = 0; it < 60; it++) {
        var nv = S.map(function (row) {
          return row.reduce(function (s, a, j) {
            return s + a * v[j];
          }, 0);
        });
        lam = Math.sqrt(nv.reduce(function (s, a) {
          return s + a * a;
        }, 0)) || 1;
        v = nv.map(function (a) {
          return a / lam;
        });
      }
      return 4 / lam;
    })();

    var box = H.controls(root);
    var f2 = function (v) {
      return v.toFixed(2);
    };
    var sliders = [];
    for (var j = 0; j < dim; j++)
      (function (j) {
        sliders.push(
          H.slider(box, {
            label: dim === 1 ? "weight w" : T("weight w") + (j === 0 ? "₁" : "₂"),
            min: -WMAX,
            max: WMAX,
            step: 0.05,
            value: w[j],
            fmt: f2,
            oninput: function (v) {
              w[j] = v;
              steps = 0;
              draw();
            },
          })
        );
      })(j);
    var bSlider = H.slider(box, {
      label: "bias b",
      min: -BMAX,
      max: BMAX,
      step: 0.05,
      value: b,
      fmt: f2,
      oninput: function (v) {
        b = v;
        steps = 0;
        draw();
      },
    });
    function syncSliders() {
      sliders.forEach(function (s, j) {
        setSlider(s, w[j], f2);
      });
      setSlider(bSlider, b, f2);
    }
    var btns = H.htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Fit: 50 gradient steps", function () {
      for (var t = 0; t < 50; t++) {
        var gw = new Array(dim).fill(0),
          gb = 0;
        pts.forEach(function (p) {
          var x = feats(p),
            e = sigmoid(score(x)) - label(p);
          for (var k = 0; k < dim; k++) gw[k] += (e * x[k]) / pts.length;
          gb += e / pts.length;
        });
        for (var k = 0; k < dim; k++) w[k] = Math.max(-WMAX, Math.min(WMAX, w[k] - lr * gw[k]));
        b = Math.max(-BMAX, Math.min(BMAX, b - lr * gb));
      }
      steps += 50;
      syncSliders();
      draw();
    });
    H.button(btns, "Reset", function () {
      w = w0.slice();
      b = b0;
      steps = 0;
      syncSliders();
      draw();
    });

    var Wd, Hd, F;
    if (dim === 1) {
      Wd = 520;
      Hd = 250;
      var xs = pts.map(function (p) {
          return p[0];
        }),
        lo = Math.min.apply(null, xs),
        hi = Math.max.apply(null, xs),
        pad = 0.12 * (hi - lo || 1);
      F = frame(44, 500, 14, 210, lo - pad, hi + pad, -0.08, 1.08);
    } else {
      Wd = 460;
      Hd = 340;
      var X0 = Math.min.apply(null, pts.map(function (p) {
          return p[0];
        })),
        X1 = Math.max.apply(null, pts.map(function (p) {
          return p[0];
        })),
        Y0 = Math.min.apply(null, pts.map(function (p) {
          return p[1];
        })),
        Y1 = Math.max.apply(null, pts.map(function (p) {
          return p[1];
        }));
      var pw = 400,
        ph = 300,
        hx = Math.max(((X1 - X0) / 2) * 1.2, ((((Y1 - Y0) / 2) * 1.2) * pw) / ph, 0.5),
        hy = (hx * ph) / pw,
        mxc = (X0 + X1) / 2,
        myc = (Y0 + Y1) / 2;
      F = frame(44, 44 + pw, 10, 10 + ph, mxc - hx, mxc + hx, myc - hy, myc + hy);
    }
    var svg = H.makeSvg(root, Wd, Hd, dim === 1 ? "sigmoid of a linear score fitted to two classes on a line" : "logistic regression decision boundary with probability contours");
    var out = H.readout(root);
    var clipId = newId();
    var Z9 = Math.log(9); // σ(±2.197) = 0.9 / 0.1

    function draw() {
      clear(svg);
      var loss = 0,
        correct = 0;
      pts.forEach(function (p) {
        var z = score(feats(p)),
          y = label(p);
        loss += y === 1 ? softplus(-z) : softplus(z);
        if ((z >= 0 ? 1 : 0) === y) correct++;
      });
      loss /= pts.length;
      var clip = clipRect(svg, F, clipId);
      var g;
      var s;
      if (dim === 1) {
        ticks(F.x0, F.x1, 6).forEach(function (v) {
          svgEl("line", { class: "grid", x1: F.X(v), y1: F.py0, x2: F.X(v), y2: F.py1 }, svg);
          text(svg, F.X(v), F.py1 + 15, fmtTick(v), "ts tc");
        });
        [0, 0.5, 1].forEach(function (v) {
          svgEl("line", { class: "grid", x1: F.px0, y1: F.Y(v), x2: F.px1, y2: F.Y(v) }, svg);
          text(svg, F.px0 - 5, F.Y(v) + 4, String(v), "ts", { "text-anchor": "end" });
        });
        text(svg, F.px1, F.py1 + 30, "x", "ts", { "text-anchor": "end" });
        text(svg, F.px0 + 4, F.py0 - 2, "p(y = 1 | x) = σ(wx + b)", "ts");
        g = svgEl("g", { "clip-path": clip }, svg);
        if (Math.abs(w[0]) > 1e-9) {
          var xt = -b / w[0];
          if (xt > F.x0 && xt < F.x1) {
            svgEl("line", { class: "cm dash", x1: F.X(xt), y1: F.py0, x2: F.X(xt), y2: F.py1 }, g);
            text(svg, F.X(xt) + 4, F.Y(0.14), "p = 0.5", "ts");
          }
        }
        pts.forEach(function (p) {
          var pr = sigmoid(score([p[0]]));
          svgEl("line", { class: "cm thin", x1: F.X(p[0]), y1: F.Y(p[1]), x2: F.X(p[0]), y2: F.Y(pr) }, g);
        });
        svgEl("path", {
            d: pathOf(linspace(F.x0, F.x1, 200), function (x) {
              return sigmoid(w[0] * x + b);
            }, F),
            class: "c3 thick",
          }, g);
        pts.forEach(function (p) {
          marker(svg, p[1] === 1 ? 0 : 1, F.X(p[0]), F.Y(p[1]), 5, p[1] === 1 ? "f1" : "f2"); // class 1: blue circle, class 0: orange square, as in the note's figures
        });
        s = "σ(" + w[0].toFixed(2) + "x " + (b < 0 ? "− " : "+ ") + Math.abs(b).toFixed(2) + ")";
        if (Math.abs(w[0]) > 1e-9) s += T(" · boundary x = −b/w = ") + (-b / w[0]).toFixed(2);
        s += T(" · mean log-loss ") + loss.toFixed(3) + T(" nats · accuracy ") + correct + "/" + pts.length + " (" + H.pct(correct / pts.length) + ")";
        if (steps) s += T(" · after ") + steps + T(" gradient steps");
        s += T(" · w sets the steepness, b shifts the curve; the grey lines show how much probability each point gets wrong");
      } else {
        g = svgEl("g", { "clip-path": clip }, svg);
        if (Math.abs(w[0]) + Math.abs(w[1]) > 1e-9) {
          [
            [1, "f1"],
            [-1, "f2"],
          ].forEach(function (q) {
            var poly = halfPlane(w[0], w[1], b, q[0], F);
            if (poly.length >= 3)
              svgEl("polygon", {
                  points: poly
                    .map(function (p) {
                      return F.X(p[0]).toFixed(1) + "," + F.Y(p[1]).toFixed(1);
                    })
                    .join(" "),
                  class: q[1],
                  "fill-opacity": 0.1,
                }, g);
          });
          [
            [-Z9, "c3 dash", "p = 0.1"],
            [0, "c3 thick", "p = 0.5"],
            [Z9, "c3 dash", "p = 0.9"],
          ].forEach(function (q) {
            var L = clipLine(w[0], w[1], b, q[0], F);
            if (!L) return;
            svgEl("line", { x1: F.X(L[0][0]), y1: F.Y(L[0][1]), x2: F.X(L[1][0]), y2: F.Y(L[1][1]), class: q[1] }, g);
            var e = F.Y(L[0][1]) < F.Y(L[1][1]) ? L[0] : L[1];
            var tx = Math.max(F.px0 + 4, Math.min(F.px1 - 50, F.X(e[0]) + 4)),
              ty = Math.max(F.py0 + 12, Math.min(F.py1 - 4, F.Y(e[1]) + 12));
            text(svg, tx, ty, q[2], "ts");
          });
        }
        axes(svg, F, 6, 5, "x₁");
        text(svg, F.px0 - 30, F.py0 + 8, "x₂", "ts");
        pts.forEach(function (p) {
          var y = p[2],
            ok = (score(p) >= 0 ? 1 : 0) === y;
          if (!ok) svgEl("circle", { cx: F.X(p[0]), cy: F.Y(p[1]), r: 9, class: "cm" }, svg);
          marker(svg, y === 1 ? 0 : 1, F.X(p[0]), F.Y(p[1]), 5, y === 1 ? "f1" : "f2");
        });
        s =
          "z = " + w[0].toFixed(2) + "x₁ " + (w[1] < 0 ? "− " : "+ ") + Math.abs(w[1]).toFixed(2) + "x₂ " + (b < 0 ? "− " : "+ ") + Math.abs(b).toFixed(2) +
          T(" · mean log-loss ") + loss.toFixed(3) + T(" nats · accuracy ") + correct + "/" + pts.length + " (" + H.pct(correct / pts.length) + T("; ringed points are misclassified)");
        if (steps) s += T(" · after ") + steps + T(" gradient steps");
        s += T(" · the line is z = 0; multiplying w and b by the same factor keeps it but squeezes the 0.1–0.9 band (more confident predictions)");
      }
      out.textContent = s;
    }
    draw();
  });

  // ---------- k-nearest neighbours with a choice of distance ----------
  window.NBWidgets.register("knn", function (root, c) {
    var ncls = c.classes === 2 ? 2 : 3;
    var NAMES = c.names || ["blue", "orange", "green"];
    var pts = c.points;
    if (!pts) {
      var r = H.rng(c.seed || 4),
        k,
        i;
      pts = [];
      if (c.layout === "blobs") {
        // overlapping Gaussian blobs: a noisy problem where k matters
        var ctr = [[-1.6, 1.2], [1.6, 1.0], [0, -1.8]];
        for (k = 0; k < ncls; k++)
          for (i = 0; i < 16; i++)
            pts.push([+Math.max(-4.8, Math.min(4.8, ctr[k][0] + 1.3 * gauss(r))).toFixed(2), +Math.max(-4.8, Math.min(4.8, ctr[k][1] + 1.3 * gauss(r))).toFixed(2), k]);
      } else {
        // each class spreads along its own direction from the origin, at many distances
        var dirs = [125, 30, -65];
        for (k = 0; k < ncls; k++)
          for (i = 0; i < 12; i++) {
            var ang = ((dirs[k] + (r() * 2 - 1) * 16) * Math.PI) / 180,
              rad = 0.7 + 3.9 * r();
            pts.push([+(rad * Math.cos(ang)).toFixed(2), +(rad * Math.sin(ang)).toFixed(2), k]);
          }
      }
    }
    var K = Math.max(1, Math.min(pts.length, c.k || 5)),
      metric = c.metric || "euclidean",
      regions = !!c.regions,
      q = (c.query || [1.6, 0.4]).slice();
    var METRICS = [
      ["euclidean", "Euclidean (L2)"],
      ["manhattan", "Manhattan (L1)"],
      ["cosine", "cosine distance 1 − cos"],
    ];
    function dist(a, b2) {
      var dx = a[0] - b2[0],
        dy = a[1] - b2[1];
      if (metric === "manhattan") return Math.abs(dx) + Math.abs(dy);
      if (metric === "cosine") {
        var na = Math.sqrt(a[0] * a[0] + a[1] * a[1]),
          nb = Math.sqrt(b2[0] * b2[0] + b2[1] * b2[1]);
        if (na < 1e-12 || nb < 1e-12) return 1;
        return 1 - (a[0] * b2[0] + a[1] * b2[1]) / (na * nb);
      }
      return Math.sqrt(dx * dx + dy * dy);
    }
    function classify(x) {
      var ds = pts
        .map(function (p, i) {
          return { i: i, d: dist(x, p), c: p[2] };
        })
        .sort(function (a, b2) {
          return a.d - b2.d || a.i - b2.i;
        });
      var nb = ds.slice(0, K),
        votes = [0, 0, 0];
      nb.forEach(function (o) {
        votes[o.c]++;
      });
      var top = Math.max.apply(null, votes),
        pred = -1;
      // tie: the class of the nearest neighbour among the tied classes wins
      for (var t = 0; t < nb.length && pred < 0; t++) if (votes[nb[t].c] === top) pred = nb[t].c;
      return { nb: nb, votes: votes, pred: pred, tie: votes.filter(function (v) {
          return v === top;
        }).length > 1 };
    }
    var box = H.controls(root);
    H.slider(box, {
      label: "k (neighbours)",
      min: 1,
      max: Math.min(25, pts.length),
      step: 1,
      value: K,
      oninput: function (v) {
        K = v;
        draw();
      },
    });
    select(box, "distance", METRICS, metric, function (v) {
      metric = v;
      draw();
    });
    H.toggle(box, "colour the plane by the predicted class (decision regions)", regions, function (v) {
      regions = v;
      draw();
    });
    var Wd = 500,
      Hd = 330;
    var F = frame(40, 340, 10, 310, -5, 5, -5, 5);
    var svg = H.makeSvg(root, Wd, Hd, "k-nearest-neighbour classification of a query point");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    var clipId = newId();
    var cacheKey = "",
      cacheCells = null;
    function draw() {
      clear(svg);
      var clip = clipRect(svg, F, clipId);
      var g = svgEl("g", { "clip-path": clip }, svg);
      if (regions) {
        var key = K + metric;
        if (key !== cacheKey) {
          cacheCells = [];
          for (var gy = 0; gy < 30; gy++)
            for (var gx = 0; gx < 30; gx++) {
              var cxv = -5 + (gx + 0.5) / 3,
                cyv = -5 + (gy + 0.5) / 3;
              cacheCells.push([cxv, cyv, classify([cxv, cyv]).pred]);
            }
          cacheKey = key;
        }
        cacheCells.forEach(function (cell) {
          svgEl("rect", { x: F.X(cell[0] - 1 / 6), y: F.Y(cell[1] + 1 / 6), width: 10, height: 10, class: FILL[cell[2]], "fill-opacity": 0.16, "shape-rendering": "crispEdges" }, g);
        });
      }
      [-4, -2, 0, 2, 4].forEach(function (v) {
        svgEl("line", { class: "grid", x1: F.X(v), y1: F.py0, x2: F.X(v), y2: F.py1 }, svg);
        svgEl("line", { class: "grid", x1: F.px0, y1: F.Y(v), x2: F.px1, y2: F.Y(v) }, svg);
        text(svg, F.X(v), F.py1 + 14, String(v), "ts tc");
        text(svg, F.px0 - 5, F.Y(v) + 4, String(v), "ts", { "text-anchor": "end" });
      });
      svgEl("line", { class: "ax", x1: F.X(0), y1: F.py0, x2: F.X(0), y2: F.py1, "stroke-opacity": 0.35 }, svg);
      svgEl("line", { class: "ax", x1: F.px0, y1: F.Y(0), x2: F.px1, y2: F.Y(0), "stroke-opacity": 0.35 }, svg);
      svgEl("rect", { x: F.px0, y: F.py0, width: 300, height: 300, class: "cm thin", "stroke-opacity": 0.25 }, svg);
      var res = classify(q);
      var dk = res.nb[res.nb.length - 1].d;
      // the region that holds the k nearest: a ball of the chosen distance
      if (metric === "euclidean") svgEl("circle", { cx: F.X(q[0]), cy: F.Y(q[1]), r: dk * 30, class: "cm dash" }, g);
      else if (metric === "manhattan")
        svgEl("polygon", {
            points: [[q[0] + dk, q[1]], [q[0], q[1] + dk], [q[0] - dk, q[1]], [q[0], q[1] - dk]]
              .map(function (p) {
                return F.X(p[0]).toFixed(1) + "," + F.Y(p[1]).toFixed(1);
              })
              .join(" "),
            class: "cm dash",
          }, g);
      else {
        var th = Math.atan2(q[1], q[0]),
          al = Math.acos(Math.max(-1, Math.min(1, 1 - dk)));
        var e1 = [9 * Math.cos(th - al), 9 * Math.sin(th - al)],
          e2 = [9 * Math.cos(th + al), 9 * Math.sin(th + al)];
        svgEl("path", { d: "M" + F.X(e1[0]).toFixed(1) + "," + F.Y(e1[1]).toFixed(1) + " L" + F.X(0) + "," + F.Y(0) + " L" + F.X(e2[0]).toFixed(1) + "," + F.Y(e2[1]).toFixed(1), class: "cm dash" }, g);
        svgEl("line", { x1: F.X(0), y1: F.Y(0), x2: F.X(9 * Math.cos(th)), y2: F.Y(9 * Math.sin(th)), class: "cm thin" }, g);
      }
      res.nb.forEach(function (o) {
        var p = pts[o.i];
        svgEl("line", { x1: F.X(q[0]), y1: F.Y(q[1]), x2: F.X(p[0]), y2: F.Y(p[1]), class: STROKE[o.c] }, g);
      });
      var inNb = {};
      res.nb.forEach(function (o) {
        inNb[o.i] = true;
      });
      pts.forEach(function (p, i) {
        marker(svg, p[2], F.X(p[0]), F.Y(p[1]), inNb[i] ? 5.5 : 4, FILL[p[2]], { "fill-opacity": inNb[i] ? 1 : 0.55 });
      });
      svgEl("circle", { cx: F.X(q[0]), cy: F.Y(q[1]), r: 10, class: "fb" }, svg);
      svgEl("circle", { cx: F.X(q[0]), cy: F.Y(q[1]), r: 10, class: "cm thick" }, svg);
      marker(svg, res.pred, F.X(q[0]), F.Y(q[1]), 5, FILL[res.pred]);
      // side panel: the vote
      text(svg, 360, 30, T("query (") + q[0].toFixed(1) + ", " + q[1].toFixed(1) + ")", "ts");
      text(svg, 360, 52, K + T(" nearest:"), "t");
      for (var cl = 0; cl < ncls; cl++) {
        marker(svg, cl, 368, 74 + cl * 24, 5, FILL[cl]);
        text(svg, 382, 78 + cl * 24, T(NAMES[cl]) + ": " + res.votes[cl], cl === res.pred ? "tb" : "t");
      }
      text(svg, 360, 78 + ncls * 24 + 10, "→ " + T(NAMES[res.pred]), "tb");
      text(svg, 360, 300, "click or drag to move", "ts");
      text(svg, 360, 314, "the query", "ts");
      var note = {
        euclidean: T("the dashed circle holds the k nearest: Euclidean balls are round"),
        manhattan: T("Manhattan balls are diamonds: a point straight along an axis counts as nearer than one at the same straight-line distance on a diagonal"),
        cosine: T("cosine distance only sees the direction from the origin: the dashed wedge holds the k nearest, and every query along the thin ray gets the same answer however far out it is"),
      }[metric];
      out.textContent =
        "k = " + K + T(" · votes ") + res.votes.slice(0, ncls).map(function (v, i2) {
            return v + " " + T(NAMES[i2]);
          }).join(", ") +
        T(" → predict ") + T(NAMES[res.pred]) + (res.tie ? T(" (a tie, broken by the single nearest neighbour)") : "") +
        " · " + note + (regions ? T(" · small k gives jagged, noisy regions (high variance); large k smooths them (high bias)") : "");
    }
    function setQ(p) {
      q = [Math.max(-5, Math.min(5, F.ix(p[0]))), Math.max(-5, Math.min(5, F.iy(p[1])))];
      draw();
    }
    pointer(svg, Wd, Hd, {
      down: function (p, e, touch) {
        if (touch) {
          var d = Math.abs(p[0] - F.X(q[0])) + Math.abs(p[1] - F.Y(q[1]));
          return d < 28 * Math.max(1, p[2]);
        }
        if (!F.inside(p)) return false;
        setQ(p);
        return true;
      },
      move: setQ,
      tap: function (p) {
        if (F.inside(p)) setQ(p);
      },
    });
    draw();
  });

  // ---------- k-means (Lloyd's algorithm), one step at a time ----------
  window.NBWidgets.register("kmeans", function (root, c) {
    var K = Math.max(1, Math.min(6, c.k || 4)),
      seed = c.seed || 1,
      plus = !!c.plusplus;
    var pts = c.points;
    if (!pts) {
      var r = H.rng(c.data_seed || 21),
        centres = [[2, 2], [2.6, 5.1], [6.2, 4.6], [7.8, 1.7]],
        sds = [0.6, 0.7, 0.8, 0.6];
      pts = [];
      centres.forEach(function (m, j) {
        for (var i = 0; i < 20; i++)
          pts.push([Math.max(0.2, Math.min(9.8, m[0] + sds[j] * gauss(r))), Math.max(0.2, Math.min(6.8, m[1] + sds[j] * gauss(r)))]);
      });
    }
    var n = pts.length;
    var cent, assign, iter, converged, trails, best = {};
    function d2(a, b) {
      return (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
    }
    function nearest(p) {
      var bj = 0;
      for (var j = 1; j < cent.length; j++) if (d2(p, cent[j]) < d2(p, cent[bj])) bj = j;
      return bj;
    }
    function objective() {
      return pts.reduce(function (s, p) {
        return s + d2(p, cent[nearest(p)]);
      }, 0);
    }
    function init() {
      var rr = H.rng(seed * 7919 + K * 31 + (plus ? 5 : 0));
      cent = [];
      if (plus) {
        // k-means++: first centre uniform, each next one with probability ∝ squared distance to the nearest chosen centre
        cent.push(pts[Math.floor(rr() * n)].slice());
        while (cent.length < K) {
          var w = pts.map(function (p) {
              return Math.min.apply(null, cent.map(function (m) {
                return d2(p, m);
              }));
            }),
            tot = w.reduce(function (a, b) {
              return a + b;
            }, 0),
            u = rr() * tot,
            i = 0;
          while (i < n - 1 && u > w[i]) u -= w[i++];
          cent.push(pts[i].slice());
        }
      } else {
        // Forgy: K distinct data points chosen at random
        var idx = pts.map(function (_, i2) {
          return i2;
        });
        for (var j = 0; j < K; j++) {
          var t = j + Math.floor(rr() * (n - j)),
            tmp = idx[j];
          idx[j] = idx[t];
          idx[t] = tmp;
          cent.push(pts[idx[j]].slice());
        }
      }
      assign = null;
      iter = 0;
      converged = false;
      trails = cent.map(function (m) {
        return [m.slice()];
      });
    }
    function step() {
      if (converged) return;
      var na = pts.map(nearest);
      var changed = !assign || na.some(function (a, i) {
          return a !== assign[i];
        });
      assign = na;
      cent = cent.map(function (m, j) {
        var sx = 0,
          sy = 0,
          cnt = 0;
        pts.forEach(function (p, i) {
          if (na[i] === j) {
            sx += p[0];
            sy += p[1];
            cnt++;
          }
        });
        return cnt ? [sx / cnt, sy / cnt] : m; // an empty cluster keeps its centre
      });
      cent.forEach(function (m, j) {
        trails[j].push(m.slice());
      });
      iter++;
      if (!changed) converged = true;
      if (converged) {
        var J = objective();
        if (best[K] === undefined || J < best[K]) best[K] = J;
      }
    }
    var box = H.controls(root);
    H.slider(box, {
      label: "number of clusters k",
      min: 1,
      max: 6,
      step: 1,
      value: K,
      oninput: function (v) {
        K = v;
        init();
        draw();
      },
    });
    H.toggle(box, "k-means++ initialisation (spread the first centres out)", plus, function (v) {
      plus = v;
      init();
      draw();
    });
    var btns = H.htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Step", function () {
      step();
      draw();
    });
    H.button(btns, "Run", function () {
      for (var t = 0; t < 100 && !converged; t++) step();
      draw();
    });
    H.button(btns, "Reset", function () {
      init();
      draw();
    });
    H.button(btns, "New random init", function () {
      seed++;
      init();
      draw();
    });
    var Wd = 480,
      Hd = 320;
    var F = frame(20, 460, 10, 318, 0, 10, 0, 7);
    var svg = H.makeSvg(root, Wd, Hd, "k-means clustering: points coloured by cluster and centres moving");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      svgEl("rect", { x: F.px0, y: F.py0, width: F.px1 - F.px0, height: F.py1 - F.py0, class: "cm thin", "stroke-opacity": 0.25 }, svg);
      pts.forEach(function (p, i) {
        if (!assign) svgEl("circle", { cx: F.X(p[0]), cy: F.Y(p[1]), r: 3.5, class: "cm thin" }, svg);
        else {
          var j = assign[i];
          marker(svg, j < 3 ? 0 : 1, F.X(p[0]), F.Y(p[1]), 3.8, FILL[j % 3], { "fill-opacity": 0.85 });
        }
      });
      trails.forEach(function (tr, j) {
        if (tr.length > 1)
          svgEl("path", {
              d: tr
                .map(function (m, k) {
                  return (k ? "L" : "M") + F.X(m[0]).toFixed(1) + "," + F.Y(m[1]).toFixed(1);
                })
                .join(" "),
              class: STROKE[j % 3] + " dash",
            }, svg);
      });
      cent.forEach(function (m, j) {
        var x = F.X(m[0]),
          y = F.Y(m[1]),
          sh = j < 3 ? 0 : 1;
        marker(svg, sh, x, y, 9, "fb");
        marker(svg, sh, x, y, 9, STROKE[j % 3] + " thick");
        svgEl("line", { x1: x - 4, y1: y, x2: x + 4, y2: y, class: STROKE[j % 3] + " thick" }, svg);
        svgEl("line", { x1: x, y1: y - 4, x2: x, y2: y + 4, class: STROKE[j % 3] + " thick" }, svg);
      });
      var J = objective();
      var s = "k = " + K + T(" · iteration ") + iter + T(" · objective J = Σ ‖x − nearest centre‖² = ") + J.toFixed(1);
      if (!assign) s += T(" · press Step: each step assigns every point to its nearest centre, then moves each centre to the mean of its points");
      else if (converged) {
        s += T(" · converged (assignments stopped changing)");
        if (best[K] !== undefined && J > best[K] * 1.01) s += T(" · worse than the best run so far (J = ") + best[K].toFixed(1) + T("): a local optimum from a bad start");
        else s += T(" · try New random init: some starts end in a worse local optimum");
      } else s += T(" · J never increases from one step to the next");
      out.textContent = s;
    }
    init();
    draw();
  });

  // ---------- PCA of a 2-D Gaussian cloud ----------
  window.NBWidgets.register("pca", function (root, c) {
    var rho = typeof c.rho === "number" ? c.rho : 0.8,
      sx = c.sx || 2,
      sy = c.sy || 1,
      n = c.n || 60,
      proj = !!c.project;
    rho = Math.max(-0.95, Math.min(0.95, rho));
    // standard-normal draws, whitened so the sliders set the sample covariance exactly
    var r = H.rng(c.seed || 9),
      Z = [],
      i;
    for (i = 0; i < n; i++) Z.push([gauss(r), gauss(r)]);
    (function whiten() {
      var m0 = 0,
        m1 = 0;
      Z.forEach(function (z) {
        m0 += z[0] / n;
        m1 += z[1] / n;
      });
      Z.forEach(function (z) {
        z[0] -= m0;
        z[1] -= m1;
      });
      var a = 0,
        b = 0,
        d = 0;
      Z.forEach(function (z) {
        a += (z[0] * z[0]) / n;
        b += (z[0] * z[1]) / n;
        d += (z[1] * z[1]) / n;
      });
      // inverse Cholesky factor of [[a, b], [b, d]]
      var l11 = Math.sqrt(a),
        l21 = b / l11,
        l22 = Math.sqrt(d - l21 * l21);
      Z = Z.map(function (z) {
        var u = z[0] / l11;
        return [u, (z[1] - l21 * u) / l22];
      });
    })();
    function point(z) {
      return [sx * z[0], sy * (rho * z[0] + Math.sqrt(1 - rho * rho) * z[1])];
    }
    function toZ(p) {
      var z0 = p[0] / sx;
      return [z0, (p[1] / sy - rho * z0) / Math.sqrt(1 - rho * rho)];
    }
    var box = H.controls(root);
    var f2 = function (v) {
      return v.toFixed(2);
    };
    H.slider(box, {
      label: "correlation ρ",
      min: -0.95,
      max: 0.95,
      step: 0.05,
      value: rho,
      fmt: f2,
      oninput: function (v) {
        rho = v;
        draw();
      },
    });
    H.slider(box, {
      label: "spread σx",
      min: 0.3,
      max: 3,
      step: 0.1,
      value: sx,
      fmt: f2,
      oninput: function (v) {
        sx = v;
        draw();
      },
    });
    H.slider(box, {
      label: "spread σy",
      min: 0.3,
      max: 3,
      step: 0.1,
      value: sy,
      fmt: f2,
      oninput: function (v) {
        sy = v;
        draw();
      },
    });
    H.toggle(box, "project every point onto PC1 (the 1-D compression)", proj, function (v) {
      proj = v;
      draw();
    });
    var Wd = 480,
      Hd = 330;
    var F = frame(40, 440, 10, 310, -6, 6, -4.5, 4.5),
      S = 400 / 12; // pixels per unit, the same on both axes
    var svg = H.makeSvg(root, Wd, Hd, "a 2-D point cloud with its principal axes");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    var clipId = newId();
    var P = [];
    function draw() {
      clear(svg);
      P = Z.map(point);
      var mx = 0,
        my = 0;
      P.forEach(function (p) {
        mx += p[0] / n;
        my += p[1] / n;
      });
      var a = 0,
        b = 0,
        d = 0;
      P.forEach(function (p) {
        a += ((p[0] - mx) * (p[0] - mx)) / n;
        b += ((p[0] - mx) * (p[1] - my)) / n;
        d += ((p[1] - my) * (p[1] - my)) / n;
      });
      var disc = Math.sqrt(Math.max(0, ((a - d) * (a - d)) / 4 + b * b)),
        l1 = (a + d) / 2 + disc,
        l2 = Math.max(0, (a + d) / 2 - disc);
      var v1;
      if (Math.abs(b) > 1e-12) {
        v1 = [b, l1 - a];
        var nv = Math.sqrt(v1[0] * v1[0] + v1[1] * v1[1]);
        v1 = [v1[0] / nv, v1[1] / nv];
      } else v1 = a >= d ? [1, 0] : [0, 1];
      if (v1[0] < 0) v1 = [-v1[0], -v1[1]];
      var v2 = [-v1[1], v1[0]];
      var clip = clipRect(svg, F, clipId);
      axes(svg, F, 6, 5);
      var g = svgEl("g", { "clip-path": clip }, svg);
      var angDeg = (Math.atan2(v1[1], v1[0]) * 180) / Math.PI;
      svgEl("ellipse", { cx: F.X(mx), cy: F.Y(my), rx: 2 * Math.sqrt(l1) * S, ry: 2 * Math.sqrt(l2) * S, transform: "rotate(" + (-angDeg).toFixed(2) + " " + F.X(mx).toFixed(1) + " " + F.Y(my).toFixed(1) + ")", class: "cm dash" }, g);
      if (proj)
        P.forEach(function (p) {
          var t = (p[0] - mx) * v1[0] + (p[1] - my) * v1[1],
            fx = mx + t * v1[0],
            fy = my + t * v1[1];
          svgEl("line", { x1: F.X(p[0]), y1: F.Y(p[1]), x2: F.X(fx), y2: F.Y(fy), class: "cm thin" }, g);
        });
      P.forEach(function (p) {
        svgEl("circle", { cx: F.X(p[0]), cy: F.Y(p[1]), r: 3.4, class: "f1", "fill-opacity": proj ? 0.45 : 0.85 }, g);
      });
      if (proj)
        P.forEach(function (p) {
          var t = (p[0] - mx) * v1[0] + (p[1] - my) * v1[1];
          svgEl("circle", { cx: F.X(mx + t * v1[0]), cy: F.Y(my + t * v1[1]), r: 2.6, class: "f2" }, g);
        });
      [
        [v1, l1, "c2", "f2", "PC1"],
        [v2, l2, "c3", "f3", "PC2"],
      ].forEach(function (q) {
        var L = 2 * Math.sqrt(q[1]);
        var x1 = mx - L * q[0][0],
          y1 = my - L * q[0][1],
          x2 = mx + L * q[0][0],
          y2 = my + L * q[0][1];
        svgEl("line", { x1: F.X(x1), y1: F.Y(y1), x2: F.X(x2), y2: F.Y(y2), class: q[2] + " thick" }, svg);
        svgEl("circle", { cx: F.X(x2), cy: F.Y(y2), r: 3.5, class: q[3] }, svg);
        text(svg, F.X(x2) + 6, F.Y(y2) - 6, q[4], "tb");
      });
      out.textContent =
        T("covariance S = [[") + a.toFixed(2) + ", " + b.toFixed(2) + "], [" + b.toFixed(2) + ", " + d.toFixed(2) + "]]" + T(" · eigenvalues λ₁ = ") + l1.toFixed(2) + ", λ₂ = " + l2.toFixed(2) +
        T(" · PC1 points at ") + angDeg.toFixed(0) + T("° and explains λ₁/(λ₁ + λ₂) = ") + H.pct(l1 / (l1 + l2 || 1)) + T(" of the variance") +
        T(" · keeping only PC1 loses a mean squared distance of λ₂ = ") + l2.toFixed(2) +
        T(" · axes are drawn ±2√λ, the dashed ellipse is the 2-standard-deviation contour · drag a point to see how an outlier swings the axes");
    }
    var dragI = -1;
    function toPx(p) {
      return [F.X(p[0]), F.Y(p[1])];
    }
    pointer(svg, Wd, Hd, {
      down: function (p, e, touch) {
        var k = nearestIdx(P, toPx, p, (touch ? 18 : 9) * Math.max(1, p[2]));
        if (k < 0) return false;
        dragI = k;
        return true;
      },
      move: function (p) {
        if (dragI < 0) return;
        Z[dragI] = toZ([Math.max(-6, Math.min(6, F.ix(p[0]))), Math.max(-4.5, Math.min(4.5, F.iy(p[1])))]);
        draw();
      },
      up: function () {
        dragI = -1;
      },
    });
    draw();
  });

  // ---------- SGD: noisy mini-batch gradients against the full-batch path ----------
  window.NBWidgets.register("sgd", function (root, c) {
    var N = c.n || 40,
      lr = c.lr || 0.15,
      B = Math.max(1, Math.min(N, c.batch || 1)),
      T = c.steps || 60,
      seed = c.seed || 3;
    // data for ŷ = w·x + b: x uniform in [−1, 2], y = 1.5x + 0.5 + noise
    var r = H.rng(17),
      X = [],
      Y = [],
      i;
    for (i = 0; i < N; i++) {
      var x = -1 + 3 * r();
      X.push(x);
      Y.push(1.5 * x + 0.5 + 0.5 * gauss(r));
    }
    var A11 = 0,
      A12 = 0,
      c1 = 0,
      c2 = 0,
      yy = 0;
    for (i = 0; i < N; i++) {
      A11 += (X[i] * X[i]) / N;
      A12 += X[i] / N;
      c1 += (X[i] * Y[i]) / N;
      c2 += Y[i] / N;
      yy += (Y[i] * Y[i]) / N;
    }
    var opt = solve([[A11, A12], [A12, 1]], [c1, c2]);
    function loss(t) {
      var s = 0;
      for (var k = 0; k < N; k++) {
        var e = t[0] * X[k] + t[1] - Y[k];
        s += e * e;
      }
      return s / N;
    }
    var Lstar = loss(opt);
    var start = (c.start || [opt[0] - 2.4, opt[1] + 2.0]).slice();
    // contour geometry: L(θ) − L* = (θ − θ*)ᵀ A (θ − θ*), A = mean of [x, 1][x, 1]ᵀ
    var disc = Math.sqrt(((A11 - 1) * (A11 - 1)) / 4 + A12 * A12),
      e1 = (A11 + 1) / 2 + disc,
      e2 = (A11 + 1) / 2 - disc,
      ang = Math.atan2(e1 - A11, A12); // eigenvector (A12, e1 − A11)
    var box = H.controls(root);
    var mo = c.play
      ? player(box, {
          play: "▶ Take the steps",
          label: "steps",
          min: 1,
          max: 200,
          step: 1,
          value: T,
          ms: 7000,
          path: function (u) {
            return Math.max(1, Math.round(u * (c.steps || 60)));
          },
          show: function (v) {
            T = v;
            draw();
          },
        })
      : null;
    H.slider(box, {
      label: "learning rate η",
      min: 0.01,
      max: 0.5,
      step: 0.01,
      value: lr,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        lr = v;
        draw();
      },
    });
    H.slider(box, {
      label: "batch size",
      min: 1,
      max: N,
      step: 1,
      value: B,
      fmt: function (v) {
        return v === N ? N + TS(" (full batch)") : String(v);
      },
      oninput: function (v) {
        B = v;
        draw();
      },
    });
    if (!mo)
      H.slider(box, {
        label: "steps",
        min: 1,
        max: 200,
        step: 1,
        value: T,
        oninput: function (v) {
          T = v;
          draw();
        },
      });
    var btns = H.htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "New random batches", function () {
      seed++;
      draw();
    });
    var Wd = 540,
      Hd = 300;
    var spanW = 6,
      spanB = (spanW * 260) / 290;
    var F = frame(40, 330, 10, 270, opt[0] - spanW / 2, opt[0] + spanW / 2, opt[1] - spanB / 2, opt[1] + spanB / 2),
      S = 290 / spanW;
    var svg = H.makeSvg(root, Wd, Hd, "full-batch gradient descent and mini-batch SGD on the loss contours of a linear regression");
    svg.classList.add("nbw-clickable");
    var out = H.readout(root);
    var clipId = newId();
    function run(batch) {
      var rr = H.rng(seed * 101 + 7),
        perm = [],
        ptr = N,
        t = start.slice(),
        path = [t.slice()],
        blew = false;
      for (var s = 0; s < T; s++) {
        var g0 = 0,
          g1 = 0;
        for (var j = 0; j < batch; j++) {
          if (ptr >= N) {
            perm = [];
            for (var k = 0; k < N; k++) perm.push(k);
            for (k = N - 1; k > 0; k--) {
              var m = Math.floor(rr() * (k + 1)),
                tmp = perm[k];
              perm[k] = perm[m];
              perm[m] = tmp;
            }
            ptr = 0;
          }
          var q = perm[ptr++],
            e = t[0] * X[q] + t[1] - Y[q];
          g0 += (2 * e * X[q]) / batch;
          g1 += (2 * e) / batch;
        }
        t = [t[0] - lr * g0, t[1] - lr * g1];
        if (!isFinite(t[0]) || Math.abs(t[0]) + Math.abs(t[1]) > 1e6) {
          blew = true;
          break;
        }
        path.push(t.slice());
      }
      return { path: path, blew: blew };
    }
    function draw() {
      clear(svg);
      var clip = clipRect(svg, F, clipId);
      var g = svgEl("g", { "clip-path": clip }, svg);
      [0.02, 0.1, 0.3, 0.7, 1.5, 3, 6, 10, 16].forEach(function (lv) {
        svgEl("ellipse", { cx: F.X(opt[0]), cy: F.Y(opt[1]), rx: Math.sqrt(lv / e1) * S, ry: Math.sqrt(lv / e2) * S, transform: "rotate(" + ((-ang * 180) / Math.PI).toFixed(2) + " " + F.X(opt[0]).toFixed(1) + " " + F.Y(opt[1]).toFixed(1) + ")", class: "grid", "stroke-opacity": 0.3 }, g);
      });
      svgEl("rect", { x: F.px0, y: F.py0, width: F.px1 - F.px0, height: F.py1 - F.py0, class: "cm thin", "stroke-opacity": 0.25 }, svg);
      text(svg, F.px1, F.py1 + 15, "slope w →", "ts", { "text-anchor": "end" });
      text(svg, F.px0 + 4, F.py0 + 13, "↑ intercept b", "ts");
      var full = run(N),
        sg = run(B);
      function line(pth, cls) {
        var d = pth
          .map(function (p, k) {
            return (k ? "L" : "M") + Math.max(-5000, Math.min(5000, F.X(p[0]))).toFixed(1) + "," + Math.max(-5000, Math.min(5000, F.Y(p[1]))).toFixed(1);
          })
          .join(" ");
        svgEl("path", { d: d, class: cls }, g);
      }
      if (B !== N) line(sg.path, "c2");
      line(full.path, "c1 thick");
      if (B !== N) {
        var last = sg.path[sg.path.length - 1];
        svgEl("circle", { cx: F.X(last[0]), cy: F.Y(last[1]), r: 3.5, class: "f2" }, g);
      }
      svgEl("circle", { cx: F.X(start[0]), cy: F.Y(start[1]), r: 5, class: "f1" }, g);
      svgEl("circle", { cx: F.X(opt[0]), cy: F.Y(opt[1]), r: 4, class: "f3" }, g);

      // right panel: L − L* against step, log scale
      function ex(p) {
        return Math.max(1e-6, loss(p) - Lstar);
      }
      var lf = full.path.map(ex),
        ls = sg.path.map(ex);
      function lg(v) {
        return Math.log(Math.min(1e4, v)) / Math.LN10;
      }
      var vals = lf.concat(ls).map(lg),
        lo = Math.floor(Math.min.apply(null, vals)),
        hi = Math.ceil(Math.max.apply(null, vals));
      if (mo) {
        lo = Math.min(lo, -4);
        hi = Math.max(hi, 1);
      }
      if (hi - lo < 2) lo = hi - 2;
      var P = frame(392, 530, 30, 250, 0, mo ? Math.max(c.steps || 60, T) : Math.max(1, T), lo, hi);
      text(svg, 461, 16, "L − L* (log scale)", "ts tc");
      for (var e = lo; e <= hi; e++) {
        svgEl("line", { class: "grid", x1: P.px0, y1: P.Y(e), x2: P.px1, y2: P.Y(e) }, svg);
        if ((e - lo) % (hi - lo > 6 ? 2 : 1) === 0) text(svg, P.px0 - 4, P.Y(e) + 4, e >= 0 ? String(Math.pow(10, e)) : "1e" + e, "ts", { "text-anchor": "end" });
      }
      svgEl("line", { class: "ax", x1: P.px0, y1: P.py1, x2: P.px1, y2: P.py1 }, svg);
      text(svg, P.px0, P.py1 + 14, "0", "ts tc");
      text(svg, P.px1, P.py1 + 14, String(P.x1), "ts tc");
      text(svg, 461, P.py1 + 28, "step", "ts tc");
      function curve(arr, cls) {
        svgEl("path", {
            d: arr
              .map(function (v, k) {
                return (k ? "L" : "M") + P.X(k).toFixed(1) + "," + P.Y(lg(v)).toFixed(1);
              })
              .join(" "),
            class: cls,
          }, svg);
      }
      if (B !== N) curve(ls, "c2");
      curve(lf, "c1 thick");
      svgEl("line", { class: "c1 thick", x1: 396, y1: 290, x2: 410, y2: 290 }, svg);
      text(svg, 413, 294, "full batch", "ts");
      if (B !== N) {
        svgEl("line", { class: "c2", x1: 470, y1: 290, x2: 484, y2: 290 }, svg);
        text(svg, 487, 294, "SGD", "ts");
      }
      var fmt = function (v, blew) {
        return blew ? TS("∞ (diverged)") : v < 1e-5 ? "< 1e-5" : v.toExponential(1);
      };
      var s =
        TS("ŷ = w·x + b fitted to ") + N + TS(" points by squared loss · after ") + T + TS(" steps: full-batch GD L − L* = ") + fmt(lf[lf.length - 1], full.blew);
      if (B !== N)
        s +=
          TS(", SGD with batches of ") + B + " = " + fmt(ls[ls.length - 1], sg.blew) +
          TS(" · each SGD step costs ") + B + "/" + N + TS(" of a full step (") + T + TS(" steps = ") + ((T * B) / N).toFixed(1) + TS(" epochs)") +
          TS(" · SGD heads the right way on average but keeps jittering around the minimum; a smaller η or a bigger batch shrinks the jitter");
      else s += TS(" · batch = all ") + N + TS(" points: SGD is exactly gradient descent");
      if (full.blew || sg.blew) s += TS(" · η is too large for this loss (stable only for η < ") + (1 / e1).toFixed(2) + ")";
      s += TS(" · click the plot to choose the start");
      out.textContent = s;
    }
    pointer(svg, Wd, Hd, {
      down: function (p, e, touch) {
        if (!touch && F.inside(p)) {
          start = [F.ix(p[0]), F.iy(p[1])];
          draw();
        }
        return false;
      },
      tap: function (p) {
        if (F.inside(p)) {
          start = [F.ix(p[0]), F.iy(p[1])];
          draw();
        }
      },
    });
    draw();
  });

  // ---------- helpers for the moving figures ----------
  function buttonRow(box) {
    return H.htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
  }
  function mid(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }
  // A Play button and a slider that share one value. Moving the slider, or any other control, stops the motion.
  // o: play (button label), label, min, max, step, value, fmt, ms, path(u) -> value for u from 0 to 1, show(value)
  function player(box, o) {
    var turn = 0,
      row = buttonRow(box);
    H.button(row, o.play, function () {
      if (!window.requestAnimationFrame) return seek(o.path(1));
      var id = ++turn,
        t0 = null;
      show(o.path(0));
      window.requestAnimationFrame(function step(now) {
        if (id !== turn) return;
        if (t0 === null) t0 = now;
        var u = mid((now - t0) / o.ms, 0, 1);
        show(o.path(u));
        if (u < 1) window.requestAnimationFrame(step);
      });
    });
    var input = H.slider(box, { label: o.label, min: o.min || 0, max: o.max, step: o.step, value: o.value, fmt: o.fmt, oninput: seek });
    var val = input.parentNode && input.parentNode.querySelector ? input.parentNode.querySelector("b") : null;
    function show(v) {
      input.value = v;
      if (val) val.textContent = (o.fmt || String)(parseFloat(input.value));
      o.show(v);
    }
    function seek(v) {
      turn++;
      show(v);
    }
    return { seek: seek, buttons: row };
  }
  function lineOf(pts) {
    return pts
      .map(function (p, i) {
        return (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1);
      })
      .join(" ");
  }
  function arrowTo(g, x1, y1, x2, y2, line, fill, size) {
    var a = Math.atan2(y2 - y1, x2 - x1),
      s = size || 7;
    svgEl("line", { class: line, x1: x1, y1: y1, x2: x2 - s * 0.7 * Math.cos(a), y2: y2 - s * 0.7 * Math.sin(a) }, g);
    svgEl("path", { class: fill, d: "M" + x2.toFixed(1) + "," + y2.toFixed(1) + " L" + (x2 - s * Math.cos(a - 0.45)).toFixed(1) + "," + (y2 - s * Math.sin(a - 0.45)).toFixed(1) + " L" + (x2 - s * Math.cos(a + 0.45)).toFixed(1) + "," + (y2 - s * Math.sin(a + 0.45)).toFixed(1) + " Z" }, g);
  }

  // ---------- threshold: 1,000 patients, 10 of them sick, sorted by a sliding threshold ----------
  window.NBWidgets.register("threshold", function (root, c) {
    var N = 990,
      r = H.rng(11),
      i,
      z = [];
    for (i = 0; i < N; i++) z.push(gauss(r) * 1.1);
    var top = z.slice().sort(function (a, b) {
      return b - a;
    });
    var cut = (top[21] + top[22]) / 2; // exactly 22 healthy people score at least 0.5
    var well = z.map(function (v) {
      return { s: 1 / (1 + Math.exp(cut - v)), y: r() };
    });
    var sick = [0.97, 0.93, 0.9, 0.84, 0.79, 0.71, 0.63, 0.55, 0.38, 0.21];
    function count(t) {
      var tp = 0,
        fp = 0;
      sick.forEach(function (s) {
        if (s >= t) tp++;
      });
      well.forEach(function (p) {
        if (p.s >= t) fp++;
      });
      return { tp: tp, fp: fp, fn: 10 - tp, tn: N - fp };
    }
    var t = c.t || 0.5;
    var box = H.controls(root);
    var pl = player(box, {
      play: "▶ Lower the threshold",
      label: "raise the alarm from score",
      max: 1,
      step: 0.01,
      value: t,
      ms: 9000,
      fmt: function (v) {
        return v.toFixed(2);
      },
      path: function (u) {
        return 1 - u;
      },
      show: function (v) {
        t = v;
        draw();
      },
    });
    [
      ["alarm for nobody", 1],
      ["30 alarms", 0.5],
      ["alarm for everybody", 0],
    ].forEach(function (b) {
      H.button(pl.buttons, b[0], function () {
        pl.seek(b[1]);
      });
    });
    var svg = H.makeSvg(root, 640, 330, "sick and healthy patients on a score axis with a movable threshold, and precision and recall below");
    var out = H.readout(root);
    var F = frame(74, 414, 214, 296, 0, 1, 0, 1);
    var curve = [];
    for (i = 0; i <= 100; i++) {
      var k = count(i / 100);
      curve.push({ t: i / 100, r: k.tp / 10, p: k.tp + k.fp ? k.tp / (k.tp + k.fp) : null });
    }
    function draw() {
      clear(svg);
      var k = count(t),
        x = F.X(t),
        flagged = k.tp + k.fp;
      svgEl("rect", { x: x, y: 22, width: Math.max(0, F.px1 - x), height: 170, class: "f2", "fill-opacity": 0.08 }, svg);
      text(svg, 66, 48, "sick", "ts", { "text-anchor": "end" });
      text(svg, 66, 126, "healthy", "ts", { "text-anchor": "end" });
      well.forEach(function (p) {
        var on = p.s >= t;
        svgEl("circle", { cx: F.X(p.s).toFixed(1), cy: (72 + p.y * 112).toFixed(1), r: on ? 2.6 : 1.7, class: on ? "f1" : "fm", style: "fill-opacity:" + (on ? 0.9 : 0.35) }, svg);
      });
      sick.forEach(function (s, j) {
        var on = s >= t;
        svgEl("circle", { cx: F.X(s), cy: 40 + (j % 2) * 10, r: 5, class: on ? "f3" : "c2 thick" }, svg);
      });
      svgEl("line", { class: "c2 thick", x1: x, y1: 18, x2: x, y2: F.py1 }, svg);
      text(svg, mid(x, 110, 380), 13, "alarm →", "ts tc");
      // precision and recall for every threshold
      [0, 0.5, 1].forEach(function (v) {
        svgEl("line", { class: "grid", x1: F.px0, y1: F.Y(v), x2: F.px1, y2: F.Y(v) }, svg);
        text(svg, F.px0 - 5, F.Y(v) + 4, 100 * v + "%", "ts", { "text-anchor": "end" });
        text(svg, F.X(v), F.py1 + 14, String(v), "ts tc");
      });
      text(svg, F.px1, F.py1 + 28, "score given by the model", "ts", { "text-anchor": "end" });
      svgEl("path", { class: "c3 thick", fill: "none", d: lineOf(curve.map(function (q) {
        return [F.X(q.t), F.Y(q.r)];
      })) }, svg);
      svgEl("path", { class: "c1 thick", fill: "none", d: lineOf(curve.filter(function (q) {
        return q.p !== null;
      }).map(function (q) {
        return [F.X(q.t), F.Y(q.p)];
      })) }, svg);
      svgEl("circle", { cx: x, cy: F.Y(k.tp / 10), r: 4.5, class: "f3" }, svg);
      if (flagged) svgEl("circle", { cx: x, cy: F.Y(k.tp / flagged), r: 4.5, class: "f1" }, svg);
      // panel
      var P = 440;
      function row(y, cls, s, n) {
        svgEl("circle", { cx: P + 5, cy: y - 4, r: 5, class: cls, style: cls === "fm" ? "fill-opacity:0.35" : "" }, svg);
        text(svg, P + 18, y, T(s) + ": " + n, "t", { "font-size": 13 });
      }
      row(40, "f3", "sick, caught", k.tp);
      row(62, "c2 thick", "sick, missed", k.fn);
      row(84, "f1", "healthy, false alarm", k.fp);
      row(106, "fm", "healthy, left alone", k.tn);
      text(svg, P, 146, T("sick people caught: ") + 10 * k.tp + "%", "f3", { "font-size": 13, "font-weight": 700 });
      text(svg, P, 162, "(recall)", "ts");
      text(svg, P, 190, T("alarms that are right: ") + (flagged ? Math.round((100 * k.tp) / flagged) + "%" : "–"), "f1", { "font-size": 13, "font-weight": 700 });
      text(svg, P, 206, "(precision)", "ts");
      text(svg, P, 236, T("correct answers: ") + ((k.tp + k.tn) / 10).toFixed(1) + "%", "t", { "font-size": 13 });
      text(svg, P, 252, "(accuracy)", "ts");
      out.textContent = !flagged
        ? T("No alarm at all: 99% of the answers are correct, and not one sick person is found.")
        : flagged === 1000
          ? T("Everybody gets an alarm: no sick person is missed, but 99 alarms out of 100 are false.")
          : flagged + T(flagged === 1 ? " alarm, " : " alarms, ") + k.tp + T(k.tp === 1 ? " of them for a sick person. " : " of them for sick people. ") + (k.fn ? T("Lower the threshold to miss fewer, at the price of more false alarms.") : T("Nobody sick is missed, but healthy people pay for it with false alarms."));
    }
    draw();
  });

  // ---------- valley: gradient descent on (w − 3)², one step at a time ----------
  window.NBWidgets.register("valley", function (root, c) {
    var n = 12,
      lr = c.lr || 0.1,
      at = 0;
    function dist(k) {
      return -3 * Math.pow(1 - 2 * lr, k);
    }
    function loss(d) {
      return d * d;
    }
    var box = H.controls(root);
    var pl = player(box, {
      play: "▶ Walk downhill",
      label: "steps taken",
      max: n,
      step: 0.05,
      value: 0,
      ms: 7000,
      fmt: function (v) {
        return String(Math.floor(v + 1e-9));
      },
      path: function (u) {
        var x = u * n,
          k = Math.min(Math.floor(x), n - 1);
        return u >= 1 ? n : k + mid((x - k) / 0.7, 0, 1);
      },
      show: function (v) {
        at = v;
        draw();
      },
    });
    var eta = H.slider(box, {
      label: "step size η",
      min: 0.02,
      max: 1.2,
      step: 0.01,
      value: lr,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        lr = v;
        pl.seek(0);
      },
    });
    var val = eta.parentNode && eta.parentNode.querySelector ? eta.parentNode.querySelector("b") : null;
    [
      ["small: 0.1", 0.1],
      ["just right: 0.5", 0.5],
      ["large: 0.9", 0.9],
      ["too large: 1.1", 1.1],
    ].forEach(function (b) {
      H.button(pl.buttons, b[0], function () {
        lr = b[1];
        eta.value = lr;
        if (val) val.textContent = lr.toFixed(2);
        pl.seek(0);
      });
    });
    var svg = H.makeSvg(root, 640, 300, "a ball stepping down a valley, and its height after each step");
    var out = H.readout(root);
    var F = frame(16, 376, 16, 262, -2.7, 8.7, 0, 30),
      P = frame(440, 624, 34, 250, 0, n, 0, 30),
      clipA = newId();
    function draw() {
      clear(svg);
      var g = svgEl("g", { "clip-path": clipRect(svg, F, clipA) }, svg),
        pts = [],
        i;
      for (i = 0; i <= 90; i++) {
        var w = F.x0 + ((F.x1 - F.x0) * i) / 90;
        pts.push([F.X(w), F.Y(loss(w - 3))]);
      }
      svgEl("path", { class: "c1 thick", fill: "none", d: lineOf(pts) }, g);
      var k = Math.min(n, Math.floor(at + 1e-9)),
        part = at - k,
        here = dist(k) + (k < n ? part * (dist(k + 1) - dist(k)) : 0);
      for (i = 0; i <= k; i++) {
        var a = dist(i);
        if (loss(a) > 200) break;
        if (i < k) svgEl("line", { class: "c2 dash", x1: F.X(3 + a), y1: F.Y(loss(a)), x2: F.X(3 + dist(i + 1)), y2: F.Y(loss(dist(i + 1))) }, g);
        svgEl("circle", { cx: F.X(3 + a), cy: F.Y(loss(a)), r: 3, class: "f2", "fill-opacity": 0.5 }, g);
      }
      svgEl("line", { class: "ax", x1: F.px0, y1: F.py1, x2: F.px1, y2: F.py1 }, svg);
      [0, 3, 6].forEach(function (v) {
        text(svg, F.X(v), F.py1 + 14, String(v).replace("-", "−"), "ts tc");
      });
      text(svg, F.px1, F.py1 + 28, "position w", "ts", { "text-anchor": "end" });
      svgEl("circle", { cx: F.X(3), cy: F.Y(0), r: 4, class: "f3" }, svg);
      text(svg, F.X(3), F.py1 + 28, "lowest point", "ts tc");
      svgEl("circle", { cx: F.X(3 + here), cy: F.Y(loss(here)), r: 7, class: "f2" }, g);
      // height after each step
      text(svg, P.px0, 20, "height after each step", "tb");
      [0, 10, 20, 30].forEach(function (v) {
        svgEl("line", { class: "grid", x1: P.px0, y1: P.Y(v), x2: P.px1, y2: P.Y(v) }, svg);
        text(svg, P.px0 - 5, P.Y(v) + 4, String(v), "ts", { "text-anchor": "end" });
      });
      var bw = (P.px1 - P.px0) / (n + 1);
      for (i = 0; i <= k; i++) {
        var L = loss(dist(i)),
          h = P.py1 - P.Y(Math.min(L, 30));
        svgEl("rect", { x: P.px0 + i * bw + 1.5, y: P.py1 - h, width: bw - 3, height: h, class: "f2", "fill-opacity": 0.8 }, svg);
        if (i % 3 === 0) text(svg, P.px0 + (i + 0.5) * bw, P.py1 + 14, String(i), "ts tc");
      }
      text(svg, P.px1, P.py1 + 28, "step", "ts", { "text-anchor": "end" });
      var f = 1 - 2 * lr,
        now = loss(dist(k));
      var msg = T("After ") + k + T(k === 1 ? " step: w = " : " steps: w = ") + (3 + dist(k)).toFixed(2).replace("-", "−") + T(", height ") + (now < 0.005 ? now.toFixed(4) : now.toFixed(2)) + ". ";
      if (Math.abs(f) < 1e-9) msg += T("This step size lands on the lowest point in one step.");
      else if (Math.abs(Math.abs(f) - 1) < 1e-9) msg += T("The ball jumps from one side to the other and never gets lower.");
      else if (f > 0) msg += T("Every step covers the same share of the remaining distance: ") + Math.round(100 * (1 - f)) + "%.";
      else if (f > -1) msg += T("Every step jumps over the lowest point, but lands a little lower on the other side.");
      else msg += T("Every step jumps over the lowest point and lands higher than before.");
      if (Math.abs(here) > 5.6) msg += " " + T("The ball has left the picture.");
      out.textContent = msg;
    }
    draw();
  });

  // ---------- gridworld: tabular Q-learning, one episode after another ----------
  window.NBWidgets.register("gridworld", function (root, c) {
    var R = 3,
      C = 4,
      WALL = 5,
      GOAL = 3,
      PIT = 7,
      START = 8,
      MAX = c.episodes || 150,
      gamma = 0.9,
      alpha = 0.5,
      eps = c.eps === undefined ? 0.3 : c.eps,
      seed = c.seed || 9,
      ep = 0,
      log;
    var MOVE = [
      [-1, 0],
      [0, 1],
      [1, 0],
      [0, -1],
    ];
    function next(s, a) {
      var i = Math.floor(s / C) + MOVE[a][0],
        j = (s % C) + MOVE[a][1];
      if (i < 0 || j < 0 || i >= R || j >= C || i * C + j === WALL) return s;
      return i * C + j;
    }
    function learn() {
      var r = H.rng(seed * 7919 + 13),
        Q = [],
        s,
        a;
      for (var i = 0; i < 20; i++) r();
      for (s = 0; s < R * C; s++) Q.push([0, 0, 0, 0]);
      log = [{ Q: copy(Q), path: [START], end: null }];
      for (var e = 0; e < MAX; e++) {
        s = START;
        var path = [s];
        while (s !== GOAL && s !== PIT && path.length < 200) {
          var m = Math.max.apply(null, Q[s]),
            best = [0, 1, 2, 3].filter(function (b) {
              return Q[s][b] > m - 1e-12;
            });
          a = r() < eps ? Math.min(3, Math.floor(r() * 4)) : best[Math.min(best.length - 1, Math.floor(r() * best.length))];
          var t = next(s, a),
            target = t === GOAL ? 1 : t === PIT ? -1 : gamma * Math.max.apply(null, Q[t]);
          Q[s][a] += alpha * (target - Q[s][a]);
          s = t;
          path.push(s);
        }
        log.push({ Q: copy(Q), path: path, end: s });
      }
    }
    function copy(Q) {
      return Q.map(function (q) {
        return q.slice();
      });
    }
    learn();
    var box = H.controls(root);
    // the first episodes are the interesting ones, so the motion starts slowly
    var pl = player(box, {
      play: "▶ Let it practise",
      label: "episodes played",
      max: MAX,
      step: 1,
      value: 0,
      ms: 11000,
      path: function (u) {
        return Math.round(MAX * u * u * u + Math.min(1, 1.5 * u) * 6 * (1 - u * u * u));
      },
      show: function (v) {
        ep = v;
        draw();
      },
    });
    H.slider(box, {
      label: "random moves ε",
      min: 0,
      max: 1,
      step: 0.1,
      value: eps,
      fmt: function (v) {
        return Math.round(100 * v) + "%";
      },
      oninput: function (v) {
        eps = v;
        learn();
        pl.seek(ep);
      },
    });
    H.button(pl.buttons, "new run", function () {
      seed++;
      learn();
      pl.seek(0);
    });
    var S = 88,
      X0 = 14,
      Y0 = 14;
    var svg = H.makeSvg(root, 640, 296, "a grid of cells whose learned values spread back from the goal");
    var out = H.readout(root);
    function cx(s) {
      return X0 + ((s % C) + 0.5) * S;
    }
    function cy(s) {
      return Y0 + (Math.floor(s / C) + 0.5) * S;
    }
    function draw() {
      clear(svg);
      var now = log[ep],
        known = 0,
        s;
      for (s = 0; s < R * C; s++) {
        var x = cx(s) - S / 2,
          y = cy(s) - S / 2;
        if (s === WALL) {
          svgEl("rect", { x: x, y: y, width: S, height: S, class: "fm", style: "fill-opacity:0.3" }, svg);
          text(svg, cx(s), cy(s) + 4, "wall", "ts tc");
          continue;
        }
        if (s === GOAL || s === PIT) {
          svgEl("rect", { x: x, y: y, width: S, height: S, class: s === GOAL ? "f3" : "f2", "fill-opacity": 0.35 }, svg);
          text(svg, cx(s), cy(s) + 7, s === GOAL ? "+1" : "−1", "tb tc", { "font-size": 20 });
          continue;
        }
        var q = now.Q[s],
          v = Math.max.apply(null, q),
          a = q.indexOf(v);
        if (v > 5e-4) {
          known++;
          svgEl("rect", { x: x, y: y, width: S, height: S, class: "f1", "fill-opacity": (0.08 + 0.55 * v).toFixed(3) }, svg);
          var dx = MOVE[a][1],
            dy = MOVE[a][0];
          arrowTo(svg, cx(s) - dx * 13, cy(s) + 6 - dy * 13, cx(s) + dx * 17, cy(s) + 6 + dy * 17, "c3 thick", "f3", 9);
        }
        text(svg, x + 6, y + 15, v > 5e-4 ? v.toFixed(2) : "0", v > 5e-4 ? "tb" : "ts", { "font-size": 12 });
      }
      for (var i = 0; i <= C; i++) svgEl("line", { class: "cm thin", x1: X0 + i * S, y1: Y0, x2: X0 + i * S, y2: Y0 + R * S }, svg);
      for (i = 0; i <= R; i++) svgEl("line", { class: "cm thin", x1: X0, y1: Y0 + i * S, x2: X0 + C * S, y2: Y0 + i * S }, svg);
      text(svg, X0 + 6, Y0 + R * S - 7, "start here", "ts");
      if (ep) {
        svgEl("path", { class: "c2", fill: "none", "stroke-opacity": 0.75, d: lineOf(now.path.map(function (p, k) {
          var w = k * 2.4;
          return [cx(p) + 7 * Math.sin(w), cy(p) + 24 + 6 * Math.cos(w)];
        })) }, svg);
      }
      var P = 392;
      text(svg, P, 32, "number: value learned so far", "ts");
      text(svg, P, 50, "green arrow: best move so far", "ts");
      text(svg, P, 68, "orange line: the last walk", "ts");
      text(svg, P, 104, T("cells with a value: ") + known + T(" of 9"), "tb");
      text(svg, P, 134, "moves in the last 60 episodes", "ts");
      // length of each episode
      var F = frame(P + 22, 626, 144, 262, 0, 60, 0, 40),
        lo = Math.max(1, ep - 59);
      [0, 20, 40].forEach(function (v) {
        svgEl("line", { class: "grid", x1: F.px0, y1: F.Y(v), x2: F.px1, y2: F.Y(v) }, svg);
        text(svg, F.px0 - 4, F.Y(v) + 4, v === 40 ? "40+" : String(v), "ts", { "text-anchor": "end" });
      });
      for (i = lo; i <= ep; i++) {
        var m = Math.min(40, log[i].path.length - 1);
        svgEl("rect", { x: F.X(i - lo) + 0.4, y: F.Y(m), width: 2.6, height: F.py1 - F.Y(m), class: log[i].end === GOAL ? "f3" : "f2" }, svg);
      }
      svgEl("rect", { x: F.px0, y: 274, width: 9, height: 9, class: "f3" }, svg);
      text(svg, F.px0 + 13, 283, "reached +1", "ts");
      svgEl("rect", { x: F.px0 + 98, y: 274, width: 9, height: 9, class: "f2" }, svg);
      text(svg, F.px0 + 111, 283, "did not", "ts");
      if (!ep) out.textContent = T("Nothing is known yet: every value is 0, so the first walk is blind.");
      else {
        var n = now.path.length - 1;
        out.textContent = T("Episode ") + ep + ": " + n + T(now.end === GOAL ? " moves, reached +1. " : now.end === PIT ? " moves, fell into −1. " : " moves, gave up. ") + (known === 9 ? T("Every cell now knows a way towards the goal.") : known ? T("Values appear next to the goal first and spread back from there.") : T("Still no cell has a positive value."));
      }
    }
    draw();
  });

  // ---------- bandit: a softmax policy that learns from one try at a time ----------
  window.NBWidgets.register("bandit", function (root, c) {
    var rew = c.rewards || [1, 2, 4],
      MAX = c.tries || 80,
      lr = c.lr || 0.2,
      base = !!c.baseline,
      seed = c.seed || 1,
      at = 0,
      log;
    var LINE = ["c1 thick", "c2 thick", "c3 thick"],
      FILL = ["f1", "f2", "f3"];
    function learn() {
      var r = H.rng(seed * 6101 + 5),
        th = [0, 0, 0];
      for (var i = 0; i < 20; i++) r();
      log = [{ p: H.softmax(th, 1), a: -1 }];
      for (var k = 0; k < MAX; k++) {
        var p = H.softmax(th, 1),
          u = r(),
          a = u < p[0] ? 0 : u < p[0] + p[1] ? 1 : 2,
          b = base
            ? p.reduce(function (s, v, j) {
                return s + v * rew[j];
              }, 0)
            : 0;
        for (var j = 0; j < 3; j++) th[j] += lr * (rew[a] - b) * ((j === a ? 1 : 0) - p[j]);
        log.push({ p: H.softmax(th, 1), a: a, w: rew[a] - b });
      }
    }
    learn();
    var box = H.controls(root);
    var pl = player(box, {
      play: "▶ Try, then adjust",
      label: "tries",
      max: MAX,
      step: 1,
      value: 0,
      ms: 11000,
      path: function (u) {
        return Math.round(MAX * u * u * 0.8 + MAX * u * 0.2);
      },
      show: function (v) {
        at = v;
        draw();
      },
    });
    H.slider(box, {
      label: "step size η",
      min: 0.05,
      max: 2,
      step: 0.05,
      value: lr,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        lr = v;
        learn();
        pl.seek(at);
      },
    });
    H.button(pl.buttons, "new run", function () {
      seed++;
      learn();
      pl.seek(0);
    });
    H.toggle(box, "judge each reward against the current average (a baseline)", base, function (v) {
      base = v;
      learn();
      pl.seek(at);
    });
    var svg = H.makeSvg(root, 640, 290, "the probability of three actions while the policy learns from its own tries");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var now = log[at],
        was = log[Math.max(0, at - 1)],
        F = frame(40, 280, 46, 232, 0, 3, 0, 1),
        G = frame(350, 590, 46, 232, 0, MAX, 0, 1),
        j;
      text(svg, F.px0, 18, "chance of choosing each action", "tb");
      text(svg, G.px0, 18, "the same chances, try by try", "tb");
      [0, 0.5, 1].forEach(function (v) {
        [F, G].forEach(function (Z) {
          svgEl("line", { class: "grid", x1: Z.px0, y1: Z.Y(v), x2: Z.px1, y2: Z.Y(v) }, svg);
          text(svg, Z.px0 - 5, Z.Y(v) + 4, 100 * v + "%", "ts", { "text-anchor": "end" });
        });
      });
      for (j = 0; j < 3; j++) {
        var x = F.X(j + 0.5),
          y = F.Y(now.p[j]);
        svgEl("rect", { x: x - 24, y: y, width: 48, height: F.py1 - y, class: FILL[j], "fill-opacity": 0.75 }, svg);
        text(svg, x, y - 6, Math.round(100 * now.p[j]) + "%", "t tc", { "font-size": 12 });
        if (now.a === j) svgEl("rect", { x: x - 38, y: F.py1 + 3, width: 76, height: 36, rx: 5, class: "cm thick", fill: "none" }, svg);
        text(svg, x, F.py1 + 18, T("action ") + (j + 1), "t tc", { "font-size": 12 });
        text(svg, x, F.py1 + 33, T("reward ") + rew[j], "ts tc");
        svgEl("path", { class: LINE[j], fill: "none", d: lineOf(log.slice(0, at + 1).map(function (q, i) {
          return [G.X(i), G.Y(q.p[j])];
        })) }, svg);
        svgEl("circle", { cx: G.X(at), cy: G.Y(now.p[j]), r: 3.5, class: FILL[j] }, svg);
      }
      text(svg, G.px0, G.py1 + 16, "0", "ts tc");
      text(svg, G.px1, G.py1 + 16, String(MAX), "ts tc");
      text(svg, G.px1, G.py1 + 32, "tries", "ts", { "text-anchor": "end" });
      var mean = now.p.reduce(function (s, v, i) {
        return s + v * rew[i];
      }, 0);
      if (!at) out.textContent = T("Before the first try all three actions are equally likely. Average reward: ") + mean.toFixed(2) + ".";
      else {
        var up = now.p[now.a] >= was.p[now.a];
        out.textContent = T("Try ") + at + T(": action ") + (now.a + 1) + T(" was chosen and paid ") + rew[now.a] + T(up ? ", so it becomes more likely (" : ", less than the average, so it becomes less likely (") + (100 * was.p[now.a]).toFixed(1) + "% → " + (100 * now.p[now.a]).toFixed(1) + T("%). Average reward now: ") + mean.toFixed(2) + ".";
      }
    }
    draw();
  });

  // ---------- flow: noise carried to data by the exact marginal velocity field ----------
  window.NBWidgets.register("flow", function (root, c) {
    var n = c.n || 260,
      SD = 0.13,
      cen = [],
      i;
    // data: two interleaved half-moons, drawn as many small Gaussians so that the field has a closed form
    for (i = 0; i < 14; i++) {
      var a = (Math.PI * i) / 13;
      cen.push([1.5 * Math.cos(a) - 0.75, 1.5 * Math.sin(a) - 0.4]);
      cen.push([0.75 - 1.5 * Math.cos(a), 0.4 - 1.5 * Math.sin(a)]);
    }
    // E[x1 − x0 | x_t = x] for x_t = (1 − t) x0 + t x1, with x0 ~ N(0, I) and x1 ~ mixture of N(m, SD² I)
    function field(x, y, t) {
      var v = (1 - t) * (1 - t) + t * t * SD * SD,
        k = (t * SD * SD - (1 - t)) / v,
        best = Infinity,
        d = cen.map(function (m) {
          var u = x - t * m[0],
            w = y - t * m[1],
            e = (u * u + w * w) / (2 * v);
          if (e < best) best = e;
          return e;
        }),
        s = 0,
        fx = 0,
        fy = 0;
      cen.forEach(function (m, j) {
        var q = Math.exp(best - d[j]);
        s += q;
        fx += q * (m[0] + k * (x - t * m[0]));
        fy += q * (m[1] + k * (y - t * m[1]));
      });
      return [fx / s, fy / s];
    }
    var r = H.rng(23),
      from = [],
      steps = c.steps || 100,
      tm = 0,
      showPath = false,
      showField = false,
      runs = {};
    for (i = 0; i < n; i++) from.push([gauss(r), gauss(r)]);
    function solveAll(m) {
      if (!runs[m])
        runs[m] = from.map(function (p) {
          var q = [p],
            x = p[0],
            y = p[1];
          for (var k = 0; k < m; k++) {
            var u = field(x, y, k / m);
            x += u[0] / m;
            y += u[1] / m;
            q.push([x, y]);
          }
          return q;
        });
      return runs[m];
    }
    function where(q, t) {
      var x = t * steps,
        k = Math.min(steps - 1, Math.floor(x)),
        f = x - k;
      return [q[k][0] + f * (q[k + 1][0] - q[k][0]), q[k][1] + f * (q[k + 1][1] - q[k][1])];
    }
    var box = H.controls(root);
    var pl = player(box, {
      play: "▶ Let the noise flow",
      label: "time t (0 = noise, 1 = data)",
      max: 1,
      step: 0.01,
      value: 0,
      ms: 6000,
      fmt: function (v) {
        return v.toFixed(2);
      },
      path: function (u) {
        return u;
      },
      show: function (v) {
        tm = v;
        draw();
      },
    });
    var row = buttonRow(box);
    [100, 8, 2, 1].forEach(function (m) {
      H.button(row, m === 1 ? "1 step" : m + T(" steps"), function () {
        steps = m;
        pl.seek(1);
      });
    });
    H.toggle(box, "show the paths of 40 points", showPath, function (v) {
      showPath = v;
      draw();
    });
    H.toggle(box, "show the velocity field", showField, function (v) {
      showField = v;
      draw();
    });
    var svg = H.makeSvg(root, 560, 330, "a cloud of random points flowing into two half-moons");
    var out = H.readout(root);
    var F = frame(10, 550, 10, 320, -4.18, 4.18, -2.4, 2.4),
      clipId = newId();
    function draw() {
      clear(svg);
      var g = svgEl("g", { "clip-path": clipRect(svg, F, clipId) }, svg);
      svgEl("rect", { x: F.px0, y: F.py0, width: F.px1 - F.px0, height: F.py1 - F.py0, class: "cm thin", "stroke-opacity": 0.25 }, svg);
      cen.forEach(function (m) {
        svgEl("circle", { cx: F.X(m[0]), cy: F.Y(m[1]), r: 13, class: "f2", "fill-opacity": 0.13 }, g);
      });
      var all = solveAll(steps);
      if (showField) {
        var t = Math.min(tm, 0.97);
        for (var x = -3.75; x < 4; x += 0.5)
          for (var y = -2; y < 2.3; y += 0.5) {
            var u = field(x, y, t),
              l = Math.sqrt(u[0] * u[0] + u[1] * u[1]) || 1,
              z = Math.min(0.4, 0.16 * l) / l;
            arrowTo(g, F.X(x), F.Y(y), F.X(x + z * u[0]), F.Y(y + z * u[1]), "cm thin", "cm", 5);
          }
      }
      if (showPath)
        all.slice(0, 40).forEach(function (q) {
          var pts = q.slice(0, Math.floor(tm * steps + 1e-9) + 1).concat([where(q, tm)]);
          svgEl("path", { class: "c1 thin", fill: "none", "stroke-opacity": 0.6, d: lineOf(pts.map(function (p) {
            return [F.X(p[0]), F.Y(p[1])];
          })) }, g);
        });
      all.forEach(function (q) {
        var p = where(q, tm);
        svgEl("circle", { cx: F.X(p[0]).toFixed(1), cy: F.Y(p[1]).toFixed(1), r: 2.6, class: "f1", "fill-opacity": 0.8 }, g);
      });
      text(svg, 20, 28, "orange: where the data live", "f2", { "font-size": 12 });
      var msg = tm < 0.005 ? T("Pure noise: 260 random points, with no trace of the shape.") : tm < 0.995 ? T("Each point asks the field for its direction, moves a little, and asks again.") : T("Arrived.");
      if (steps === 1) msg += " " + T("With a single step every point follows its first direction all the way, and that direction leads to the average of the data, where there is hardly any data.");
      else if (steps === 2) msg += " " + T("With two steps the cloud leans the right way, but most points still land between the moons.");
      else msg += " " + T("Steps used: ") + steps + ".";
      out.textContent = msg;
    }
    draw();
  });

  // ---------- proxy: keep the best of n answers by a score that a few bad answers can fool ----------
  // Ordinary answers: true quality N(0, 1), score = quality + N(0, 0.5²). A share q are exploits: quality −3, score 6.
  // An exploit wins whenever one is among the n answers, so both expectations have a simple closed form.
  window.NBWidgets.register("proxy", function (root, c) {
    var QS = [0, 0.001, 0.003, 0.01, 0.03, 0.1];
    var best = []; // expected maximum of n standard normals, n = 2^k
    for (var k = 0; k <= 9; k++) {
      var n = Math.pow(2, k), s = 0, cdf = 0, h = 0.01;
      for (var x = -7; x < 7; x += h) {
        var d = (Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI)) * h;
        s += x * n * Math.pow(cdf + d / 2, n - 1) * d;
        cdf += d;
      }
      best.push(s);
    }
    var qi = c.q === undefined ? 3 : c.q, at = c.k === undefined ? 3 : c.k;
    function hit(k) {
      return 1 - Math.pow(1 - QS[qi], Math.pow(2, k));
    }
    function truth(k) {
      return hit(k) * -3 + (1 - hit(k)) * best[k] * Math.sqrt(0.8);
    }
    function score(k) {
      return hit(k) * 6 + (1 - hit(k)) * best[k] * Math.sqrt(1.25);
    }
    var box = H.controls(root);
    H.slider(box, { label: "answers to choose from", min: 0, max: 9, step: 1, value: at, fmt: function (v) { return String(Math.pow(2, v)); }, oninput: function (v) { at = v; draw(); } });
    H.slider(box, { label: "answers that fool the score", min: 0, max: QS.length - 1, step: 1, value: qi, fmt: function (v) { return 100 * QS[v] + "%"; }, oninput: function (v) { qi = v; draw(); } });
    var svg = H.makeSvg(root, 640, 270, "score and true quality of the chosen answer against the number of answers to choose from");
    var out = H.readout(root);
    function X(k) { return 60 + k * 44; }
    function Y(v) { return 24 + ((6 - v) / 9) * 200; }
    function path(f) {
      return best.map(function (_, k) { return (k ? "L" : "M") + X(k) + "," + Y(f(k)).toFixed(1); }).join(" ");
    }
    function draw() {
      clear(svg);
      [-3, 0, 3, 6].forEach(function (v) {
        svgEl("line", { class: v ? "grid" : "ax", x1: X(0), y1: Y(v), x2: X(9), y2: Y(v) }, svg);
        text(svg, X(0) - 8, Y(v) + 4, String(v).replace("-", "−"), "ts", { "text-anchor": "end" });
      });
      best.forEach(function (_, k) { text(svg, X(k), 240, String(Math.pow(2, k)), "ts tc"); });
      text(svg, X(9), 258, "answers to choose from", "ts", { "text-anchor": "end" });
      svgEl("line", { class: "cm dash", x1: X(at), y1: 24, x2: X(at), y2: 224 }, svg);
      svgEl("path", { class: "c2 thick", d: path(score) }, svg);
      svgEl("path", { class: "c1 thick", d: path(truth) }, svg);
      svgEl("circle", { class: "f2", cx: X(at), cy: Y(score(at)), r: 5 }, svg);
      svgEl("circle", { class: "f1", cx: X(at), cy: Y(truth(at)), r: 5 }, svg);
      text(svg, 478, 60, T("score: ") + score(at).toFixed(2), "tb", { style: "fill: var(--f2)" });
      text(svg, 478, 84, T("true quality: ") + truth(at).toFixed(2).replace("-", "−"), "tb", { style: "fill: var(--f1)" });
      text(svg, 478, 118, "chance that a bad answer", "ts");
      text(svg, 478, 133, T("is among them: ") + Math.round(100 * hit(at)) + "%", "ts");
      var top = 0;
      best.forEach(function (_, k) { if (truth(k) > truth(top)) top = k; });
      out.textContent = QS[qi] === 0 ? T("Nothing fools the score, so choosing from more answers always helps.") : at > top ? T("Past the best point: the score still rises while the chosen answers get worse. The best choice here was ") + Math.pow(2, top) + "." : T("Still safe: score and quality rise together.");
    }
    draw();
  });

  // ---------- attempts: chance that at least one of k tries gets past a filter ----------
  window.NBWidgets.register("attempts", function (root, c) {
    var stop = c.stop || 95, k = c.k || 10, two = false;
    var box = H.controls(root);
    H.slider(box, { label: "attempts stopped by the filter", min: 50, max: 99.9, step: 0.1, value: stop, fmt: function (v) { return v.toFixed(1) + "%"; }, oninput: function (v) { stop = v; draw(); } });
    H.slider(box, { label: "attempts", min: 1, max: 200, step: 1, value: k, oninput: function (v) { k = v; draw(); } });
    H.toggle(box, "add a second, independent filter that stops 90%", two, function (v) { two = v; draw(); });
    var svg = H.makeSvg(root, 640, 250, "chance of at least one success against the number of attempts");
    var out = H.readout(root);
    function X(n) { return 60 + (n / 200) * 400; }
    function Y(p) { return 210 - p * 180; }
    function P(n, both) { return 1 - Math.pow(1 - (1 - stop / 100) * (both ? 0.1 : 1), n); }
    function path(both) {
      var d = "";
      for (var n = 0; n <= 200; n += 2) d += (n ? "L" : "M") + X(n) + "," + Y(P(n, both)).toFixed(1) + " ";
      return d;
    }
    function draw() {
      clear(svg);
      [0, 0.5, 1].forEach(function (p) {
        svgEl("line", { class: p ? "grid" : "ax", x1: X(0), y1: Y(p), x2: X(200), y2: Y(p) }, svg);
        text(svg, X(0) - 8, Y(p) + 4, 100 * p + "%", "ts", { "text-anchor": "end" });
      });
      [0, 50, 100, 150, 200].forEach(function (n) { text(svg, X(n), 226, String(n), "ts tc"); });
      text(svg, X(200), 243, "attempts", "ts", { "text-anchor": "end" });
      svgEl("line", { class: "cm dash", x1: X(k), y1: 30, x2: X(k), y2: 210 }, svg);
      svgEl("path", { class: two ? "c2 dash" : "c2 thick", d: path(false) }, svg);
      if (two) svgEl("path", { class: "c1 thick", d: path(true) }, svg);
      svgEl("circle", { class: "f2", cx: X(k), cy: Y(P(k, false)), r: 5 }, svg);
      if (two) svgEl("circle", { class: "f1", cx: X(k), cy: Y(P(k, true)), r: 5 }, svg);
      text(svg, 478, 70, T("one filter: ") + H.pct(P(k, false)), "tb", { style: "fill: var(--f2)" });
      if (two) text(svg, 478, 94, T("two filters: ") + H.pct(P(k, true)), "tb", { style: "fill: var(--f1)" });
      out.textContent = T("Chance that at least one attempt gets through: ") + H.pct(P(k, two)) + ". " + (two ? T("This counts only if the second filter fails for different reasons.") : "");
    }
    draw();
  });

  // ---------- superpose: n features as directions in a layer with only two dimensions ----------
  // Active features are added up; each feature is read back with a dot product and counts as "on" above 0.6.
  window.NBWidgets.register("superpose", function (root, c) {
    var n = c.n || 5, k = c.k || 1;
    var box = H.controls(root);
    H.slider(box, { label: "features stored", min: 2, max: 8, step: 1, value: n, oninput: function (v) { n = v; draw(); } });
    H.slider(box, { label: "features active at the same time", min: 1, max: 3, step: 1, value: k, oninput: function (v) { k = v; draw(); } });
    var svg = H.makeSvg(root, 640, 270, "feature directions in two dimensions and the value read back for each feature");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var on = (n === 2 ? [0, 1] : [0, 2, 1]).slice(0, Math.min(k, n)), d = [], h = [0, 0], i;
      for (i = 0; i < n; i++) {
        var a = n === 2 ? (i * Math.PI) / 2 : (2 * Math.PI * i) / n;
        d.push([Math.cos(a), Math.sin(a)]);
        if (on.indexOf(i) >= 0) { h[0] += d[i][0]; h[1] += d[i][1]; }
      }
      var ox = 135, oy = 140, R = 88;
      svgEl("circle", { class: "grid", cx: ox, cy: oy, r: R }, svg);
      d.forEach(function (v, i) {
        var act = on.indexOf(i) >= 0;
        svgEl("line", { class: act ? "c1 thick" : "cm", x1: ox, y1: oy, x2: ox + R * v[0], y2: oy - R * v[1] }, svg);
        svgEl("circle", { class: act ? "f1" : "fm", cx: ox + R * v[0], cy: oy - R * v[1], r: 5 }, svg);
        text(svg, ox + (R + 17) * v[0], oy - (R + 17) * v[1] + 4, String(i + 1), act ? "tb tc" : "ts tc");
      });
      if (on.length > 1) svgEl("line", { class: "c2 thick dash", x1: ox, y1: oy, x2: ox + R * h[0], y2: oy - R * h[1] }, svg);
      if (on.length > 1) svgEl("circle", { class: "f2", cx: ox + R * h[0], cy: oy - R * h[1], r: 5 }, svg);
      var x0 = 420, sc = 90, wrong = 0;
      text(svg, x0, 18, "value read back for each feature", "ts tc");
      svgEl("line", { class: "ax", x1: x0, y1: 28, x2: x0, y2: 36 + n * 27 }, svg);
      svgEl("line", { class: "cm dash", x1: x0 + 0.6 * sc, y1: 28, x2: x0 + 0.6 * sc, y2: 36 + n * 27 }, svg);
      d.forEach(function (v, i) {
        var r = v[0] * h[0] + v[1] * h[1], y = 36 + i * 27, act = on.indexOf(i) >= 0, read = r > 0.6;
        if (read !== act) wrong++;
        svgEl("rect", { class: act ? "f1" : "fm", x: r < 0 ? x0 + r * sc : x0, y: y, width: Math.max(Math.abs(r) * sc, 1), height: 18 }, svg);
        text(svg, 282, y + 14, String(i + 1), act ? "tb tc" : "ts tc");
        text(svg, 545, y + 14, read ? "read as on" : "read as off", "ts");
        if (read !== act) text(svg, 615, y + 14, "✗", "tb", { style: "fill: var(--f2)" });
      });
      out.textContent = wrong ? T("Features read back wrongly: ") + wrong + ". " + (on.length > 1 ? T("Active features disturb each other.") : T("The directions are too close together.")) : T("Every feature is read back correctly.") + (n > 2 ? " " + T("Two dimensions hold more than two features.") : "");
    }
    draw();
  });

  // ---------- lucky: many equally good models on one benchmark; the best score is luck ----------
  window.NBWidgets.register("lucky", function (root, c) {
    var QN = [50, 100, 200, 400, 1000, 2000, 5000], qi = c.q === undefined ? 3 : c.q, m = c.m || 20, seed = 7, P = 0.8;
    var box = H.controls(root);
    H.slider(box, { label: "questions in the benchmark", min: 0, max: 6, step: 1, value: qi, fmt: function (v) { return String(QN[v]); }, oninput: function (v) { qi = v; draw(); } });
    H.slider(box, { label: "versions tested", min: 1, max: 50, step: 1, value: m, oninput: function (v) { m = v; draw(); } });
    H.button(box, "test again", function () { seed++; draw(); });
    var svg = H.makeSvg(root, 640, 190, "scores of equally good models on the same benchmark");
    var out = H.readout(root);
    function X(s) { return 320 + (s - 80) * 24; }
    function draw() {
      clear(svg);
      var r = H.rng(seed), se = Math.sqrt((P * (1 - P)) / QN[qi]), best = 0, bi = 0, s = [], i;
      for (i = 0; i < m; i++) {
        s.push((100 * Math.round(QN[qi] * Math.min(1, P + se * gauss(r)))) / QN[qi]);
        if (s[i] > s[bi]) bi = i;
      }
      best = s[bi];
      svgEl("line", { class: "ax", x1: X(68), y1: 150, x2: X(92), y2: 150 }, svg);
      [70, 75, 80, 85, 90].forEach(function (v) { svgEl("line", { class: "ax", x1: X(v), y1: 150, x2: X(v), y2: 155 }, svg); text(svg, X(v), 170, v + "%", "ts tc"); });
      svgEl("line", { class: "c1 dash", x1: X(80), y1: 28, x2: X(80), y2: 150 }, svg);
      text(svg, X(80), 18, "true ability of every version: 80%", "ts tc");
      s.forEach(function (v, i) {
        svgEl("circle", { class: i === bi ? "f2" : "fm", cx: Math.max(X(67), Math.min(X(93), X(v))), cy: 138 - ((i * 7) % 11) * 9, r: i === bi ? 7 : 5, style: i === bi ? null : "fill-opacity: 0.35" }, svg);
      });
      out.textContent = T("Best score: ") + best.toFixed(1) + "%. " + T("Its true ability is still 80%, so luck gave it ") + (best - 80).toFixed(1).replace("-", "−") + T(" points.");
    }
    draw();
  });

  // ---------- model-fit: weights and KV cache against the memory of a graphics card ----------
  window.NBWidgets.register("model-fit", function (root, c) {
    // billions of weights, active per token, bytes of KV cache per token at 16 bits (2 · layers · KV heads · head size · 2)
    var MODELS = [["Qwen3-8B", 8.19, 8.19, 147456], ["Qwen3-30B-A3B", 30.53, 3.3, 98304], ["Qwen3-32B", 32.76, 32.76, 262144]];
    var BITS = [3, 4.9, 8.5, 16], NAMES = ["Q2", "Q4", "Q8", "BF16"], CARDS = [8, 12, 16, 24, 32, 48, 80];
    var mi = c.model === undefined ? 1 : c.model, bi = c.bits === undefined ? 3 : c.bits, ci = 3, cx = 3;
    var box = H.controls(root);
    H.slider(box, { label: "model", min: 0, max: 2, step: 1, value: mi, fmt: function (v) { return MODELS[v][0]; }, oninput: function (v) { mi = v; draw(); } });
    H.slider(box, { label: "bits per weight", min: 0, max: 3, step: 1, value: bi, fmt: function (v) { return BITS[v] + " (" + NAMES[v] + ")"; }, oninput: function (v) { bi = v; draw(); } });
    H.slider(box, { label: "tokens of text", min: 0, max: 5, step: 1, value: cx, fmt: function (v) { return Math.pow(2, v) + "K"; }, oninput: function (v) { cx = v; draw(); } });
    H.slider(box, { label: "memory of the card", min: 0, max: 6, step: 1, value: ci, fmt: function (v) { return CARDS[v] + " GB"; }, oninput: function (v) { ci = v; draw(); } });
    var svg = H.makeSvg(root, 640, 150, "memory for the weights and the KV cache against the memory of the card");
    var out = H.readout(root);
    function X(g) { return 30 + g * 7; }
    function draw() {
      clear(svg);
      var M = MODELS[mi], w = (M[1] * BITS[bi]) / 8, kv = (M[3] * 1024 * Math.pow(2, cx)) / 1e9, card = CARDS[ci], tot = w + kv;
      svgEl("rect", { class: "f1", x: X(0), y: 48, width: w * 7, height: 34 }, svg);
      svgEl("rect", { class: "f3", x: X(w), y: 48, width: Math.max(kv * 7, 1), height: 34 }, svg);
      svgEl("line", { class: "c2 thick", x1: X(card), y1: 32, x2: X(card), y2: 98 }, svg);
      text(svg, X(card), 24, T("card: ") + card + " GB", card > 70 ? "tb" : "tb tc", card > 70 ? { "text-anchor": "end" } : null);
      svgEl("line", { class: "ax", x1: X(0), y1: 98, x2: X(84), y2: 98 }, svg);
      [0, 20, 40, 60, 80].forEach(function (g) { text(svg, X(g), 114, g + " GB", "ts tc"); });
      svgEl("rect", { class: "f1", x: 30, y: 128, width: 11, height: 11 }, svg);
      text(svg, 46, 138, T("weights: ") + w.toFixed(1) + " GB", "t");
      svgEl("rect", { class: "f3", x: 220, y: 128, width: 11, height: 11 }, svg);
      text(svg, 236, 138, "KV cache: " + kv.toFixed(1) + " GB", "t");
      var free = card - tot;
      out.textContent = (free >= 1 ? T("It fits.") : free >= 0 ? T("Very tight: the program itself needs about 1 GB more.") : T("It does not fit. Missing: ") + (-free).toFixed(1) + " GB.") + " " + T("Read for each new token: ") + ((M[2] * BITS[bi]) / 8).toFixed(1) + " GB.";
    }
    draw();
  });

  // ---------- cam: a class activation map built up from the channels of a real network ----------
  // ResNet-50 (torchvision, ImageNet weights) on a photo at 224 x 224. Each entry: number of channels, summed in order
  // of their contribution to the class; their part of the score; the 7 x 7 map (times 10). The last one is all 2,048.
  var CAM = {"lab":[[1,0.66,[15,13,12,7,0,0,0,14,15,12,11,2,0,0,19,16,19,13,3,0,0,14,13,12,10,5,2,0,9,8,9,8,5,3,2,4,5,7,8,4,1,0,3,4,6,5,3,0,0]],[2,1.1,[20,21,21,12,0,0,0,24,27,23,19,3,2,1,31,30,32,21,5,1,1,22,19,18,15,6,3,2,14,13,14,10,5,4,3,10,12,15,13,4,1,1,7,8,10,9,4,0,0]],[3,1.45,[25,27,26,14,0,0,0,30,35,31,22,5,4,3,37,38,40,25,6,2,2,28,24,24,20,8,5,2,20,18,19,14,5,4,6,16,18,20,19,6,3,3,9,12,15,14,6,0,0]],[5,2.1,[32,41,39,23,1,0,0,43,55,51,38,10,4,5,58,65,61,40,11,6,4,41,38,39,29,11,7,4,23,21,24,18,6,5,7,19,21,23,21,6,3,3,12,14,18,17,6,0,0]],[10,3.41,[53,62,60,36,1,0,1,78,92,75,58,18,6,8,108,112,98,66,24,10,9,70,65,63,49,22,13,9,34,29,39,32,13,9,10,26,28,31,30,8,4,5,17,20,28,26,11,2,2]],[20,5.29,[80,94,91,63,9,2,4,112,129,109,89,36,13,14,153,157,138,100,42,19,21,106,97,96,81,37,22,21,50,41,59,49,24,17,21,37,36,42,43,16,11,16,33,34,42,38,22,12,13]],[50,9.05,[145,171,163,110,11,2,5,205,232,191,149,53,18,18,282,283,233,162,68,42,46,188,168,162,133,66,51,45,78,61,92,79,44,35,45,51,51,59,61,30,28,34,46,47,56,50,33,25,26]],[100,12.49,[190,226,213,151,18,5,8,265,304,256,202,79,29,29,356,371,311,221,93,61,73,250,228,221,175,88,71,66,112,89,132,106,67,57,70,77,73,84,84,48,48,57,77,75,84,72,56,45,46]],[300,17.53,[250,294,277,203,28,10,16,345,395,335,266,116,45,42,469,481,409,300,149,104,120,340,303,297,240,137,117,109,160,127,187,156,115,106,118,113,108,120,119,87,94,104,113,103,113,102,91,81,80]],[2048,11.51,[200,254,241,171,15,-1,2,295,365,296,232,66,11,14,388,424,355,245,46,1,1,270,254,249,176,31,7,-31,111,87,147,89,16,-20,-26,71,74,86,86,15,-25,-26,85,79,93,76,42,3,2]]],"cat":[[1,0.63,[2,2,3,2,0,0,0,2,3,4,2,4,0,0,5,7,8,9,14,10,9,7,10,8,8,14,10,9,8,9,10,7,13,11,11,5,8,7,9,9,8,6,4,5,4,5,5,5,5]],[2,1.13,[8,5,5,2,0,0,0,4,4,4,5,7,0,0,7,8,8,12,25,17,17,10,12,11,13,24,23,24,15,15,16,13,23,26,30,9,11,10,12,16,19,25,8,8,6,6,9,12,12]],[3,1.41,[9,5,5,2,0,0,0,4,4,4,5,7,0,0,7,8,8,13,32,24,24,10,12,11,13,31,31,33,20,19,19,15,29,33,37,14,16,14,15,20,23,30,10,11,9,8,12,16,17]],[5,1.8,[11,7,8,4,0,0,0,8,7,7,7,11,2,2,11,13,13,17,42,35,33,13,16,16,16,39,41,43,22,21,22,16,35,38,45,17,17,16,16,23,28,36,15,15,13,10,15,20,23]],[10,2.64,[23,19,17,12,3,0,1,21,23,17,16,21,8,5,23,27,28,28,54,46,46,22,25,26,26,52,49,52,30,25,27,22,45,45,51,24,24,22,19,32,36,44,22,22,20,14,22,29,32]],[20,3.89,[36,30,28,20,4,0,1,34,36,32,28,37,11,7,39,46,45,43,82,66,65,34,37,38,42,75,73,75,37,31,35,33,64,65,73,32,31,27,26,42,50,60,32,31,27,21,33,40,46]],[50,6.2,[59,53,53,39,7,1,2,61,66,57,52,64,21,13,73,83,76,71,123,100,103,70,64,62,66,115,112,113,56,45,46,50,99,100,114,47,43,39,38,63,83,103,46,42,39,33,48,59,70]],[100,8.5,[83,75,73,58,11,3,4,89,90,80,75,86,29,20,113,115,106,100,161,133,136,101,89,88,92,154,149,153,73,59,65,71,132,136,155,61,56,52,52,85,111,135,64,56,51,45,65,81,92]],[300,12.86,[121,112,108,88,19,7,11,145,142,120,111,124,50,37,189,183,161,151,228,195,204,158,138,136,138,217,216,222,116,94,106,115,187,200,225,97,90,83,82,130,170,205,95,82,78,72,95,119,130]],[2048,5.07,[24,4,8,2,-9,-16,-23,32,23,0,14,65,5,-5,25,26,8,37,150,127,127,30,27,10,22,137,155,146,49,38,19,23,110,124,146,54,52,38,33,66,100,138,51,46,40,32,42,61,73]]]};
  window.NBWidgets.register("cam", function (root) {
    var cls = "lab", k = 9;
    var box = H.controls(root);
    H.slider(box, { label: "channels added", min: 0, max: 9, step: 1, value: k, fmt: function (v) { return v === 9 ? T("all 2,048") : String(CAM.lab[v][0]); }, oninput: function (v) { k = v; draw(); } });
    H.button(box, "Labrador retriever", function () { cls = "lab"; draw(); });
    H.button(box, "tiger cat", function () { cls = "cat"; draw(); });
    var svg = H.makeSvg(root, 640, 300, "a photo of a puppy and a kitten with the class activation map drawn over it");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var d = CAM[cls][k], m = d[2], top = Math.max.apply(null, m), s = 40, i;
      svgEl("image", { href: "/assets/img/notebook/interpretability-cam-photo.jpg", x: 10, y: 10, width: 280, height: 280 }, svg);
      for (i = 0; i < 49; i++) {
        if (m[i] > 0) svgEl("rect", { class: "f2", x: 10 + (i % 7) * s, y: 10 + Math.floor(i / 7) * s, width: s, height: s, style: "fill-opacity: " + ((0.85 * m[i]) / top).toFixed(2) }, svg);
      }
      var x0 = 330, sc = 14, b = CAM[cls];
      text(svg, x0, 26, "score of the class so far", "t");
      b.forEach(function (e, j) {
        var y = 40 + j * 24;
        svgEl("rect", { class: j === k ? "f2" : "fm", x: x0 + 52, y: y, width: Math.max(e[1] * sc, 1), height: 16, style: j === k ? null : "fill-opacity: 0.3" }, svg);
        text(svg, x0 + 44, y + 13, String(e[0]), j === k ? "tb" : "ts", { "text-anchor": "end" });
        text(svg, x0 + 58 + e[1] * sc, y + 13, e[1].toFixed(1), j === k ? "tb" : "ts");
      });
      out.textContent = T(cls === "lab" ? "Labrador retriever" : "tiger cat") + ": " + (k === 9 ? T("the full map. Its average over the 49 squares is the score, ") : T("part of the map. So far it adds up to ")) + d[1].toFixed(1) + ".";
    }
    draw();
  });
})();
