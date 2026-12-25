// Interactive figures: ml widgets (Part II, chapters 1–4). Registered with the core in notebook-widgets.js.
// regression · bias-variance · logistic · knn · kmeans · pca · sgd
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
      if (hi - lo < 2) lo = hi - 2;
      var P = frame(392, 530, 30, 250, 0, Math.max(1, T), lo, hi);
      text(svg, 461, 16, "L − L* (log scale)", "ts tc");
      for (var e = lo; e <= hi; e++) {
        svgEl("line", { class: "grid", x1: P.px0, y1: P.Y(e), x2: P.px1, y2: P.Y(e) }, svg);
        if ((e - lo) % (hi - lo > 6 ? 2 : 1) === 0) text(svg, P.px0 - 4, P.Y(e) + 4, e >= 0 ? String(Math.pow(10, e)) : "1e" + e, "ts", { "text-anchor": "end" });
      }
      svgEl("line", { class: "ax", x1: P.px0, y1: P.py1, x2: P.px1, y2: P.py1 }, svg);
      text(svg, P.px0, P.py1 + 14, "0", "ts tc");
      text(svg, P.px1, P.py1 + 14, String(T), "ts tc");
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
})();
