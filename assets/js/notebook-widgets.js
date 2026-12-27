// Interactive figures for the notebook. A note embeds one with
//   <div class="nb-widget" data-widget="sampling" data-config='{"temperature": 0.8}'></div>
// and this script draws its controls and SVG. Colours come from the .nb-fig classes (c1/f1 …),
// so every widget follows light and dark mode. Nothing is sent anywhere.
//
// This file is the core: helpers, the registry and some widgets. More widgets live in
// notebook-widgets-*.js and register themselves with
//   NBWidgets.register("name", function (root, config, H) { ... })   // H = the helpers below
// All files are loaded with `defer`, so they run before the widgets are drawn on DOMContentLoaded.
//
// Translation: on Vietnamese pages the layout first loads notebook-widgets-vi-<file>.js, which add
// {"English text": "Vietnamese text"} entries to window.NB_I18N. T(s) returns the translation of s, or s itself.
// Every string a widget shows goes through T (the text/slider/toggle/button/makeSvg helpers apply it themselves);
// strings built from pieces translate each literal piece, and numbers are joined in afterwards.
(function () {
  var SVGNS = "http://www.w3.org/2000/svg";
  var I18N = window.NB_I18N || (window.NB_I18N = {});
  function T(s) {
    var v = I18N[s];
    return v === undefined ? s : v;
  }
  var TT = T; // the translator, for code where a local T (temperature) shadows it
  var CHIP_CLASSES = ["nbw-c0", "nbw-c1", "nbw-c2", "nbw-c3", "nbw-c4", "nbw-c5"];

  // ---------- small helpers ----------
  function svgEl(tag, attrs, parent) {
    var e = document.createElementNS(SVGNS, tag);
    for (var k in attrs) if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function htmlEl(tag, attrs, parent, text) {
    var e = document.createElement(tag);
    for (var k in attrs) if (attrs[k] !== null && attrs[k] !== undefined) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, cls, extra) {
    var t = svgEl("text", Object.assign({ x: x, y: y, class: cls || "t" }, extra || {}), parent);
    t.textContent = T(str);
    return t;
  }
  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }
  function makeSvg(root, w, h, label) {
    return svgEl("svg", { viewBox: "0 0 " + w + " " + h, width: w, role: "img", "aria-label": T(label || "interactive figure") }, root);
  }
  function controls(root) {
    return htmlEl("div", { class: "nbw-controls" }, root);
  }
  // A labelled range slider. opts: label, min, max, step, value, fmt(v) -> string, oninput(v)
  function slider(box, opts) {
    var wrap = htmlEl("label", { class: "nbw-ctl" }, box);
    var head = htmlEl("span", { class: "nbw-label" }, wrap);
    head.appendChild(document.createTextNode(T(opts.label) + " "));
    var val = htmlEl("b", {}, head);
    var input = htmlEl("input", { type: "range", min: opts.min, max: opts.max, step: opts.step, value: opts.value }, wrap);
    var fmt = opts.fmt || String;
    function show() {
      val.textContent = fmt(parseFloat(input.value));
    }
    input.addEventListener("input", function () {
      show();
      opts.oninput(parseFloat(input.value));
    });
    show();
    return input;
  }
  function toggle(box, label, value, onchange) {
    var wrap = htmlEl("label", { class: "nbw-ctl nbw-check" }, box);
    var input = htmlEl("input", { type: "checkbox" }, wrap);
    input.checked = !!value;
    wrap.appendChild(document.createTextNode(" " + T(label)));
    input.addEventListener("change", function () {
      onchange(input.checked);
    });
    return input;
  }
  function button(box, label, onclick) {
    var b = htmlEl("button", { type: "button", class: "nbw-btn" }, box, T(label));
    b.addEventListener("click", onclick);
    return b;
  }
  function readout(root) {
    return htmlEl("div", { class: "nbw-out" }, root);
  }
  function softmax(logits, T) {
    var m = Math.max.apply(null, logits);
    var e = logits.map(function (z) {
      return Math.exp((z - m) / T);
    });
    var s = e.reduce(function (a, b) {
      return a + b;
    }, 0);
    return e.map(function (v) {
      return v / s;
    });
  }
  function pct(p) {
    return (100 * p).toFixed(p < 0.1 ? 1 : 0) + "%";
  }
  function fmtNum(x) {
    var a = Math.abs(x);
    if (a >= 1e12) return (x / 1e12).toFixed(a >= 1e13 ? 0 : 1) + "T";
    if (a >= 1e9) return (x / 1e9).toFixed(a >= 1e10 ? 0 : 1) + "B";
    if (a >= 1e6) return (x / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
    if (a >= 1e3) return (x / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "K";
    return String(Math.round(x * 100) / 100);
  }
  function fmtBytes(b) {
    var u = ["B", "KiB", "MiB", "GiB", "TiB"]; // b is divided by 1024
    var i = 0;
    while (b >= 1024 && i < u.length - 1) {
      b /= 1024;
      i++;
    }
    return (b >= 100 ? b.toFixed(0) : b >= 10 ? b.toFixed(1) : b.toFixed(2)) + " " + u[i];
  }
  // Seeded random numbers, so a widget looks the same on every visit.
  function rng(seed) {
    var s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }
  // Probability bars: items [{label, p, cls, ghost}] drawn into an SVG group.
  function bars(g, items, x0, y0, w, h, maxP) {
    var n = items.length;
    var bw = w / n;
    var top = maxP || 1;
    svgEl("line", { class: "ax", x1: x0, y1: y0 + h, x2: x0 + w, y2: y0 + h }, g);
    items.forEach(function (it, i) {
      var x = x0 + i * bw + bw * 0.15;
      var bwid = bw * 0.7;
      if (it.ghost !== undefined) {
        var gh = (h * it.ghost) / top;
        svgEl("rect", { x: x, y: y0 + h - gh, width: bwid, height: gh, class: "fm", rx: 2 }, g);
      }
      var bh = (h * it.p) / top;
      svgEl("rect", { x: x, y: y0 + h - bh, width: bwid, height: Math.max(bh, 0), class: it.cls || "f1", rx: 2 }, g);
      text(g, x + bwid / 2, y0 + h - Math.max(bh, it.ghost ? (h * it.ghost) / top : 0) - 4, it.p > 0 ? pct(it.p) : "", "ts tc");
      text(g, x + bwid / 2, y0 + h + 15, it.label, "t tc", { "font-size": n > 8 ? 11 : 12 });
    });
  }

  var W = {};

  // ---------- softmax ----------
  W.softmax = function (root, c) {
    var labels = c.labels || ["A", "B", "C", "D"];
    var logits = (c.logits || [2, 1, 0.5, -1]).slice();
    var T = c.temperature || 1;
    var box = controls(root);
    logits.forEach(function (z, i) {
      slider(box, {
        label: "logit " + TT(labels[i]),
        min: -5,
        max: 5,
        step: 0.1,
        value: z,
        fmt: function (v) {
          return v.toFixed(1);
        },
        oninput: function (v) {
          logits[i] = v;
          draw();
        },
      });
    });
    slider(box, {
      label: "temperature T",
      min: 0.1,
      max: 5,
      step: 0.05,
      value: T,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        T = v;
        draw();
      },
    });
    var svg = makeSvg(root, 460, 210, "softmax probabilities");
    var out = readout(root);
    function draw() {
      clear(svg);
      var p = softmax(logits, T);
      bars(
        svg,
        p.map(function (v, i) {
          return { label: labels[i], p: v, cls: "f1" };
        }),
        30,
        20,
        400,
        160,
        1
      );
      var H = -p.reduce(function (a, v) {
        return a + (v > 0 ? v * Math.log2(v) : 0);
      }, 0);
      out.textContent =
        TT("softmax(z / T): probabilities sum to 1 · entropy ") +
        H.toFixed(2) +
        TT(" bits (max ") +
        Math.log2(p.length).toFixed(2) +
        TT(") · T → 0 picks the largest logit, T → ∞ makes it uniform");
    }
    draw();
  };

  // ---------- sampling (temperature, top-k, top-p) ----------
  W.sampling = function (root, c) {
    var tokens = c.tokens || ["mat", "floor", "sofa", "bed", "roof", "table", "moon", "keyboard"];
    var logits = c.logits || [3.2, 2.5, 2.0, 1.8, 0.9, 0.7, -0.5, -1.2];
    var T = c.temperature || 1,
      K = c.top_k || 0,
      P = c.top_p || 1;
    var history = [];
    var random = rng(7);
    var box = controls(root);
    slider(box, {
      label: "temperature",
      min: 0.1,
      max: 3,
      step: 0.05,
      value: T,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        T = v;
        draw();
      },
    });
    slider(box, {
      label: "top-k",
      min: 0,
      max: tokens.length,
      step: 1,
      value: K,
      fmt: function (v) {
        return v === 0 ? TT("off") : String(v);
      },
      oninput: function (v) {
        K = v;
        draw();
      },
    });
    slider(box, {
      label: "top-p",
      min: 0.05,
      max: 1,
      step: 0.01,
      value: P,
      fmt: function (v) {
        return v >= 1 ? TT("off") : v.toFixed(2);
      },
      oninput: function (v) {
        P = v;
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    button(btns, "Sample", function () {
      var r = random(),
        acc = 0;
      for (var i = 0; i < state.length; i++) {
        acc += state[i].q;
        if (state[i].q > 0 && r <= acc) {
          history.push(tokens[i]);
          break;
        }
      }
      if (history.length > 12) history.shift();
      draw();
    });
    button(btns, "Clear", function () {
      history = [];
      draw();
    });
    var svg = makeSvg(root, 520, 215, "next-token probabilities");
    var out = readout(root);
    var state = [];
    function draw() {
      var p = softmax(logits, T);
      var order = p
        .map(function (v, i) {
          return i;
        })
        .sort(function (a, b) {
          return p[b] - p[a];
        });
      var keep = {},
        cum = 0;
      order.forEach(function (i, rank) {
        var ok = (K === 0 || rank < K) && (P >= 1 || cum < P);
        if (ok) keep[i] = true;
        cum += p[i];
      });
      var mass = 0;
      order.forEach(function (i) {
        if (keep[i]) mass += p[i];
      });
      state = p.map(function (v, i) {
        return { p: v, q: keep[i] ? v / mass : 0 };
      });
      clear(svg);
      bars(
        svg,
        order.map(function (i) {
          return { label: tokens[i], p: state[i].q, ghost: p[i], cls: keep[i] ? "f2" : "fm" };
        }),
        20,
        20,
        480,
        150,
        1
      );
      var kept = Object.keys(keep).length;
      out.textContent =
        TT("grey = probability after temperature · orange = what is actually sampled from (renormalised over ") +
        kept +
        TT(kept === 1 ? " kept token" : " kept tokens") +
        ", " +
        pct(mass) +
        TT(" of the mass)") +
        (history.length ? TT(" · samples: ") + history.join(", ") : "");
    }
    draw();
  };

  // ---------- gradient descent on an elongated quadratic ----------
  W["gradient-descent"] = function (root, c) {
    var a = c.a || 1,
      b = c.b || 8,
      lr = c.lr || 0.1,
      mu = c.momentum || 0,
      steps = c.steps || 25;
    var start = c.start || [-4, 2.5];
    var Wd = 480,
      Hd = 300,
      X = 5,
      Y = (X * Hd) / Wd;
    function sx(x) {
      return Wd / 2 + (x / X) * (Wd / 2);
    }
    function sy(y) {
      return Hd / 2 - (y / Y) * (Hd / 2);
    }
    var box = controls(root),
      turn = 0,
      input;
    if (c.play)
      button(htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box), "▶ Take the steps", function () {
        var id = ++turn,
          t0 = null,
          goal = c.steps || 25;
        function set(v) {
          input.value = v;
          input.parentNode.querySelector("b").textContent = v;
          steps = v;
          draw();
        }
        if (!window.requestAnimationFrame) return set(goal);
        set(1);
        window.requestAnimationFrame(function step(now) {
          if (id !== turn) return;
          if (t0 === null) t0 = now;
          var u = Math.min(1, (now - t0) / 6000);
          set(Math.max(1, Math.round(u * goal)));
          if (u < 1) window.requestAnimationFrame(step);
        });
      });
    slider(box, {
      label: "learning rate η",
      min: 0.005,
      max: Math.max(0.3, (2.4 * (1 + mu)) / b), // far enough to pass the stability limit 2(1 + β)/b
      step: 0.005,
      value: lr,
      fmt: function (v) {
        return v.toFixed(3);
      },
      oninput: function (v) {
        lr = v;
        draw();
      },
    });
    slider(box, {
      label: "momentum β",
      min: 0,
      max: 0.95,
      step: 0.05,
      value: mu,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        mu = v;
        draw();
      },
    });
    input = slider(box, {
      label: "steps",
      min: 1,
      max: 100,
      step: 1,
      value: steps,
      oninput: function (v) {
        turn++;
        steps = v;
        draw();
      },
    });
    var svg = makeSvg(root, Wd, Hd, "gradient descent path on a contour plot");
    svg.classList.add("nbw-clickable");
    var out = readout(root);
    svg.addEventListener("click", function (e) {
      var r = svg.getBoundingClientRect();
      var px = ((e.clientX - r.left) / r.width) * Wd,
        py = ((e.clientY - r.top) / r.height) * Hd;
      start = [((px - Wd / 2) / (Wd / 2)) * X, (-(py - Hd / 2) / (Hd / 2)) * Y];
      draw();
    });
    function f(x, y) {
      return 0.5 * (a * x * x + b * y * y);
    }
    function draw() {
      clear(svg);
      [0.05, 0.2, 0.6, 1.5, 3, 6, 11, 18, 30].forEach(function (lv) {
        svgEl("ellipse", { cx: sx(0), cy: sy(0), rx: (Math.sqrt((2 * lv) / a) / X) * (Wd / 2), ry: (Math.sqrt((2 * lv) / b) / Y) * (Hd / 2), class: "grid" }, svg);
      });
      svgEl("line", { class: "grid", x1: 0, y1: sy(0), x2: Wd, y2: sy(0) }, svg);
      svgEl("line", { class: "grid", x1: sx(0), y1: 0, x2: sx(0), y2: Hd }, svg);
      var x = start[0],
        y = start[1],
        vx = 0,
        vy = 0;
      var pts = [[x, y]],
        blew = false;
      for (var i = 0; i < steps; i++) {
        vx = mu * vx - lr * a * x;
        vy = mu * vy - lr * b * y;
        x += vx;
        y += vy;
        if (!isFinite(x) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) {
          blew = true;
          break;
        }
        pts.push([x, y]);
      }
      var clip = function (v, m) {
        return Math.max(-m, Math.min(m, v));
      };
      var d = pts
        .map(function (p, i) {
          return (i ? "L" : "M") + sx(clip(p[0], 2 * X)).toFixed(1) + "," + sy(clip(p[1], 2 * Y)).toFixed(1);
        })
        .join(" ");
      svgEl("path", { d: d, class: "c2 thick" }, svg);
      pts.forEach(function (p, i) {
        if (Math.abs(p[0]) <= X && Math.abs(p[1]) <= Y) svgEl("circle", { cx: sx(p[0]), cy: sy(p[1]), r: i === 0 ? 5 : 2.6, class: i === 0 ? "f1" : "f2" }, svg);
      });
      svgEl("circle", { cx: sx(0), cy: sy(0), r: 4, class: "f3" }, svg);
      text(svg, 8, Hd - 8, "click to choose the start point", "ts");
      var last = pts[pts.length - 1];
      var lim = 2 / b;
      out.textContent =
        "f(x, y) = ½(" +
        a +
        "x² + " +
        b +
        "y²)" +
        T(" · after ") +
        (pts.length - 1) +
        T(" steps f = ") +
        (blew ? T("∞ (diverged)") : f(last[0], last[1]).toExponential(2)) +
        T(" · plain gradient descent is stable only for η < 2/") +
        b +
        " = " +
        lim.toFixed(3) +
        (lr >= lim && mu === 0 ? T(" → the steep y-direction oscillates and blows up") : "");
    }
    draw();
  };

  // ---------- attention heatmap ----------
  W.attention = function (root, c) {
    var tokens = c.tokens || ["The", "cat", "sat", "on", "the", "mat"];
    var n = tokens.length;
    var scores = c.scores;
    if (!scores) {
      var r = rng(3);
      scores = tokens.map(function (_, i) {
        return tokens.map(function (_, j) {
          return (i === j ? 1.2 : 0) + (r() * 2 - 0.5);
        });
      });
    }
    var causal = !!c.causal,
      sel = n - 1;
    var box = controls(root);
    toggle(box, "causal mask (a token only sees itself and earlier tokens)", causal, function (v) {
      causal = v;
      draw();
    });
    var cell = Math.min(46, Math.floor(300 / n));
    var left = 70,
      topY = 70;
    var Wd = left + n * cell + 30 + 230,
      Hd = Math.max(topY + n * cell + 20, 230);
    var svg = makeSvg(root, Wd, Hd, "attention weights heatmap");
    var out = readout(root);
    // tokens are words of the example sentence: drawn as given, never translated
    function tok(g, x, y, s, cls, extra) {
      var e = text(g, x, y, s, cls, extra);
      e.textContent = s;
      return e;
    }
    function weights() {
      return scores.map(function (row, i) {
        var masked = row.map(function (s, j) {
          return causal && j > i ? -Infinity : s;
        });
        var m = Math.max.apply(null, masked);
        var e = masked.map(function (s) {
          return s === -Infinity ? 0 : Math.exp(s - m);
        });
        var z = e.reduce(function (x, y) {
          return x + y;
        }, 0);
        return e.map(function (v) {
          return v / z;
        });
      });
    }
    function draw() {
      clear(svg);
      var A = weights();
      text(svg, left + (n * cell) / 2, 14, "keys (attended to)", "ts tc");
      text(svg, 10, topY - 10, "queries", "ts");
      tokens.forEach(function (t, j) {
        tok(svg, left + j * cell + cell / 2, topY - 8, t, "t tc", { "font-size": 11 });
      });
      tokens.forEach(function (t, i) {
        var lab = tok(svg, left - 6, topY + i * cell + cell / 2 + 4, t, "t", { "text-anchor": "end", "font-size": 11 });
        if (i === sel) lab.setAttribute("class", "tb");
        tokens.forEach(function (_, j) {
          var g = svgEl("g", { class: "nbw-cell" }, svg);
          svgEl("rect", { x: left + j * cell, y: topY + i * cell, width: cell - 2, height: cell - 2, class: "fm", rx: 2 }, g);
          svgEl("rect", { x: left + j * cell, y: topY + i * cell, width: cell - 2, height: cell - 2, class: "f1", "fill-opacity": Math.min(1, A[i][j] * 1.15).toFixed(3), rx: 2 }, g);
          if (cell >= 30 && !(causal && j > i)) text(g, left + j * cell + cell / 2 - 1, topY + i * cell + cell / 2 + 4, A[i][j].toFixed(2), "ts tc", { "font-size": 10 });
          g.addEventListener("mouseenter", function () {
            if (sel === i) return;
            sel = i;
            draw();
          });
          g.addEventListener("click", function () {
            sel = i;
            draw();
          });
        });
      });
      svgEl("rect", { x: left - 2, y: topY + sel * cell - 2, width: n * cell + 2, height: cell + 2, class: "c2", rx: 3 }, svg);
      // weights of the selected query as bars
      var bx = left + n * cell + 30;
      tok(svg, bx, topY - 30, "“" + tokens[sel] + T("” attends to:"), "tb", { "font-size": 12 });
      var rowH = Math.min(26, (Hd - topY) / n);
      tokens.forEach(function (t, j) {
        var y = topY - 18 + j * rowH;
        tok(svg, bx + 52, y + rowH / 2 + 4, t, "t", { "text-anchor": "end", "font-size": 11 });
        svgEl("rect", { x: bx + 58, y: y + 3, width: Math.max(0, 140 * A[sel][j]), height: rowH - 8, class: "f1", rx: 2 }, svg);
        text(svg, bx + 62 + 140 * A[sel][j], y + rowH / 2 + 4, pct(A[sel][j]), "ts");
      });
      out.textContent = T("Each row is a softmax over the scores qᵢ·kⱼ/√dₖ, so it sums to 1. Hover a row to inspect it") + (causal ? T("; masked cells (future tokens) get weight 0.") : ".");
    }
    draw();
  };

  // ---------- toy byte-pair encoding ----------
  W.tokenizer = function (root, c) {
    var sample = c.text || "low lower lowest newer wider new newest widest low low";
    var k = c.merges === undefined ? 10 : c.merges;
    var area = htmlEl("textarea", { class: "nbw-text", rows: 2, spellcheck: "false", "aria-label": T("training text") }, root);
    area.value = sample;
    var box = controls(root);
    var merges = [];
    var mergeSlider;
    var chips = htmlEl("div", { class: "nbw-chips" }, root);
    var out = readout(root);
    var list = htmlEl("ol", { class: "nbw-merges" }, root);
    function words(str) {
      return (str.match(/\s*\S+/g) || []).map(function (w) {
        return w.replace(/\s+/, "▁").split("");
      });
    }
    function apply(seq, a, b) {
      var outSeq = [];
      for (var i = 0; i < seq.length; i++) {
        if (i < seq.length - 1 && seq[i] === a && seq[i + 1] === b) {
          outSeq.push(a + b);
          i++;
        } else outSeq.push(seq[i]);
      }
      return outSeq;
    }
    function train() {
      var ws = words(area.value);
      merges = [];
      for (var step = 0; step < 40; step++) {
        var counts = {},
          order = [];
        ws.forEach(function (w) {
          for (var i = 0; i < w.length - 1; i++) {
            var key = w[i] + "\u0000" + w[i + 1];
            if (!(key in counts)) {
              counts[key] = 0;
              order.push(key);
            }
            counts[key]++;
          }
        });
        var best = null;
        order.forEach(function (key) {
          if (best === null || counts[key] > counts[best]) best = key;
        });
        if (best === null || counts[best] < 2) break;
        var pair = best.split("\u0000");
        merges.push({ a: pair[0], b: pair[1], n: counts[best] });
        ws = ws.map(function (w) {
          return apply(w, pair[0], pair[1]);
        });
      }
      mergeSlider.max = merges.length;
      if (k > merges.length) k = merges.length;
      mergeSlider.value = k;
      mergeSlider.dispatchEvent(new Event("input"));
    }
    function draw() {
      var ws = words(area.value);
      merges.slice(0, k).forEach(function (m) {
        ws = ws.map(function (w) {
          return apply(w, m.a, m.b);
        });
      });
      clear(chips);
      var ids = {},
        count = 0,
        chars = 0;
      ws.forEach(function (w) {
        w.forEach(function (t) {
          if (!(t in ids)) ids[t] = Object.keys(ids).length;
          htmlEl("span", { class: "nbw-chip " + CHIP_CLASSES[ids[t] % CHIP_CLASSES.length] }, chips, t);
          count++;
          chars += t.length;
        });
      });
      clear(list);
      merges.forEach(function (m, i) {
        var li = htmlEl("li", { class: i < k ? "nbw-on" : "" }, list, m.a + " + " + m.b + " → " + m.a + m.b + "  (" + m.n + "×)");
        li.title = T("merge ") + (i + 1);
      });
      out.textContent =
        chars +
        T(" characters → ") +
        count +
        T(" tokens after ") +
        k +
        T(k === 1 ? " merge" : " merges") +
        " (" +
        (chars / Math.max(1, count)).toFixed(2) +
        T(" characters per token) · ▁ marks a space · edit the text to retrain");
    }
    mergeSlider = slider(box, {
      label: "merges",
      min: 0,
      max: 40,
      step: 1,
      value: k,
      oninput: function (v) {
        k = v;
        draw();
      },
    });
    area.addEventListener("input", train);
    train();
  };

  // ---------- ViT patches ----------
  W.patches = function (root, c) {
    var size = c.image || 224;
    var options = c.options || [8, 14, 16, 32];
    var P = c.patch || 16;
    var pi = Math.max(0, options.indexOf(P));
    var hover = null;
    var box = controls(root);
    slider(box, {
      label: "patch size",
      min: 0,
      max: options.length - 1,
      step: 1,
      value: pi,
      fmt: function (v) {
        return options[v] + "×" + options[v];
      },
      oninput: function (v) {
        pi = v;
        draw();
      },
    });
    slider(box, {
      label: "image size",
      min: 64,
      max: 512,
      step: 32,
      value: size,
      fmt: function (v) {
        return v + "×" + v;
      },
      oninput: function (v) {
        size = v;
        draw();
      },
    });
    var S = 260;
    var svg = makeSvg(root, 520, 290, "image split into patches");
    var out = readout(root);
    function scene(g) {
      svgEl("rect", { x: 10, y: 10, width: S, height: S, class: "f1", "fill-opacity": 0.18 }, g);
      svgEl("circle", { cx: 10 + S * 0.74, cy: 10 + S * 0.26, r: S * 0.11, class: "f2" }, g);
      svgEl("path", { d: "M10," + (10 + S * 0.72) + " Q" + (10 + S * 0.3) + "," + (10 + S * 0.45) + " " + (10 + S * 0.6) + "," + (10 + S * 0.7) + " T" + (10 + S) + "," + (10 + S * 0.62) + " L" + (10 + S) + "," + (10 + S) + " L10," + (10 + S) + " Z", class: "f3", "fill-opacity": 0.75 }, g);
      svgEl("rect", { x: 10 + S * 0.18, y: 10 + S * 0.5, width: S * 0.07, height: S * 0.22, class: "fm" }, g);
      svgEl("circle", { cx: 10 + S * 0.215, cy: 10 + S * 0.46, r: S * 0.08, class: "f3" }, g);
    }
    function draw() {
      clear(svg);
      P = options[pi];
      var n = Math.floor(size / P);
      var N = n * n;
      var g = svgEl("g", {}, svg);
      scene(g);
      var step = S / (size / P);
      for (var i = 0; i <= n; i++) {
        var o = 10 + i * step;
        svgEl("line", { x1: o, y1: 10, x2: o, y2: 10 + n * step, class: "cm thin" }, g);
        svgEl("line", { x1: 10, y1: o, x2: 10 + n * step, y2: o, class: "cm thin" }, g);
      }
      var hit = svgEl("rect", { x: 10, y: 10, width: S, height: S, fill: "transparent" }, svg);
      hit.addEventListener("mousemove", function (e) {
        var r = svg.getBoundingClientRect();
        var px = ((e.clientX - r.left) / r.width) * 520 - 10,
          py = ((e.clientY - r.top) / r.height) * 290 - 10;
        var cx = Math.floor(px / step),
          cy = Math.floor(py / step);
        if (cx >= 0 && cy >= 0 && cx < n && cy < n && (!hover || hover[0] !== cx || hover[1] !== cy)) {
          hover = [cx, cy];
          draw();
        }
      });
      if (hover && hover[0] < n && hover[1] < n) {
        svgEl("rect", { x: 10 + hover[0] * step, y: 10 + hover[1] * step, width: step, height: step, class: "c2 thick" }, svg);
      }
      var x0 = 280;
      text(svg, x0, 40, T("patch ") + P + "×" + P + T(" × 3 channels"), "t");
      text(svg, x0, 58, "= " + P * P * 3 + T(" numbers → linear layer → 1 token"), "t");
      text(svg, x0, 98, T("tokens: (") + size + "/" + P + ")² = " + N, "tb", { "font-size": 15 });
      if (hover) text(svg, x0, 118, T("this patch is token #") + (hover[1] * n + hover[0] + 1) + T(" (row ") + (hover[1] + 1) + T(", col ") + (hover[0] + 1) + ")", "ts");
      var rel = (N * N) / (196 * 196);
      text(svg, x0, 158, T("attention matrix: ") + fmtNum(N * N) + T(" entries"), "t");
      text(svg, x0, 176, "= " + (rel >= 10 ? rel.toFixed(0) : rel.toFixed(2)) + T("× ViT-B/16 at 224² (196 tokens)"), "ts");
      var bw = Math.min(200, 200 * Math.sqrt(rel / 16));
      svgEl("rect", { x: x0, y: 192, width: 200, height: 10, class: "fm", rx: 2 }, svg);
      svgEl("rect", { x: x0, y: 192, width: Math.max(2, bw), height: 10, class: "f2", rx: 2 }, svg);
      text(svg, x0, 232, "+1 [CLS] token, + a position embedding", "ts");
      text(svg, x0, 248, "per token (see Positional Encoding)", "ts");
      out.textContent = T("Smaller patches keep more detail but the number of tokens grows as 1/P², and self-attention cost grows with the square of that. Hover the image to find a patch’s token number.");
    }
    draw();
  };

  // ---------- contrastive (InfoNCE / CLIP) ----------
  W.contrastive = function (root, c) {
    var rows = c.rows || ["dog photo", "cat photo", "car photo", "tree photo"];
    var cols = c.cols || ["a dog", "a cat", "a car", "a tree"];
    var n = Math.min(rows.length, cols.length);
    var sim = c.sim || [
      [0.31, 0.22, 0.05, 0.08],
      [0.24, 0.29, 0.04, 0.07],
      [0.03, 0.02, 0.33, 0.1],
      [0.09, 0.08, 0.11, 0.28],
    ];
    var tau = c.temperature || 0.07;
    var sel = 0;
    var box = controls(root);
    slider(box, {
      label: "temperature τ",
      min: -2.3,
      max: 0,
      step: 0.01,
      value: Math.log10(tau),
      fmt: function (v) {
        return Math.pow(10, v).toFixed(3);
      },
      oninput: function (v) {
        tau = Math.pow(10, v);
        draw();
      },
    });
    var cell = Math.min(62, Math.floor(260 / n));
    var left = 100,
      topY = 64;
    // Long captions (whole sentences, as in CLIP) are wrapped above their column and written above their bar
    var maxChars = Math.floor(cell / 6);
    var heads = cols.slice(0, n).map(function (t) {
      var lines = [""];
      T(t)
        .split(" ")
        .forEach(function (w) {
          var last = lines[lines.length - 1];
          if (last && last.length + 1 + w.length > maxChars) lines.push(w);
          else lines[lines.length - 1] = last ? last + " " + w : w;
        });
      return lines;
    });
    var longCaptions = heads.some(function (lines) {
      return lines.length > 1;
    });
    var Wd = left + n * cell + 210,
      Hd = topY + n * cell + 30;
    var svg = makeSvg(root, Wd, Hd, "similarity matrix and softmax");
    var out = readout(root);
    function draw() {
      clear(svg);
      var logits = sim.map(function (r) {
        return r.map(function (s) {
          return s / tau;
        });
      });
      var Prow = logits.map(function (r) {
        return softmax(r, 1);
      });
      var Pcol = cols.map(function (_, j) {
        return softmax(
          logits.map(function (r) {
            return r[j];
          }),
          1
        );
      });
      var lr = 0,
        lc = 0,
        acc = 0;
      for (var i = 0; i < n; i++) {
        lr -= Math.log(Prow[i][i]);
        lc -= Math.log(Pcol[i][i]);
        var best = Prow[i].indexOf(Math.max.apply(null, Prow[i]));
        if (best === i) acc++;
      }
      lr /= n;
      lc /= n;
      text(svg, left + (n * cell) / 2, 14, c.title_cols || "texts", "ts tc");
      text(svg, 8, topY - 10, c.title_rows || "images", "ts");
      heads.forEach(function (lines, j) {
        lines.forEach(function (t, k) {
          text(svg, left + j * cell + cell / 2, topY - 8 - 12 * (lines.length - 1 - k), t, "t tc", { "font-size": longCaptions ? 10.5 : 11 });
        });
      });
      rows.slice(0, n).forEach(function (t, i) {
        text(svg, left - 6, topY + i * cell + cell / 2 + 4, t, i === sel ? "tb" : "t", { "text-anchor": "end", "font-size": 11 });
        for (var j = 0; j < n; j++) {
          (function (i, j) {
            var g = svgEl("g", { class: "nbw-cell" }, svg);
            svgEl("rect", { x: left + j * cell, y: topY + i * cell, width: cell - 2, height: cell - 2, class: "fm", rx: 2 }, g);
            svgEl("rect", { x: left + j * cell, y: topY + i * cell, width: cell - 2, height: cell - 2, class: i === j ? "f3" : "f2", "fill-opacity": Prow[i][j].toFixed(3), rx: 2 }, g);
            text(g, left + j * cell + cell / 2 - 1, topY + i * cell + cell / 2, sim[i][j].toFixed(2), "ts tc", { "font-size": 10 });
            text(g, left + j * cell + cell / 2 - 1, topY + i * cell + cell / 2 + 12, pct(Prow[i][j]), "ts tc", { "font-size": 9 });
            g.addEventListener("click", function () {
              sel = i;
              draw();
            });
            g.addEventListener("mouseenter", function () {
              if (sel === i) return;
              sel = i;
              draw();
            });
          })(i, j);
        }
      });
      svgEl("rect", { x: left - 2, y: topY + sel * cell - 2, width: n * cell + 2, height: cell + 2, class: "c1", rx: 3 }, svg);
      var bx = left + n * cell + 24;
      text(svg, bx, topY - 30, T("softmax of row “") + T(rows[sel]) + "”", "tb", { "font-size": 12 });
      var rowH = Math.min(longCaptions ? 40 : 26, cell);
      for (var j = 0; j < n; j++) {
        var y = topY + j * rowH,
          barX = longCaptions ? bx : bx + 66,
          barY = longCaptions ? y + 17 : y + 4,
          barH = longCaptions ? 13 : rowH - 9;
        if (longCaptions) text(svg, bx, y + 12, cols[j], "t", { "font-size": 11 });
        else text(svg, bx + 60, y + rowH / 2 + 4, cols[j], "t", { "text-anchor": "end", "font-size": 11 });
        svgEl("rect", { x: barX, y: barY, width: Math.max(0, 100 * Prow[sel][j]), height: barH, class: j === sel ? "f3" : "f2", rx: 2 }, svg);
        text(svg, barX + 4 + 100 * Prow[sel][j], longCaptions ? barY + 10 : y + rowH / 2 + 4, pct(Prow[sel][j]), "ts");
      }
      out.textContent =
        T("each cell: cosine similarity, and below it the row-softmax at temperature τ (green = the matching pair) · loss by rows ") +
        lr.toFixed(3) +
        T(", by columns ") +
        lc.toFixed(3) +
        T(", symmetric InfoNCE ") +
        ((lr + lc) / 2).toFixed(3) +
        T(" · top-1 accuracy ") +
        acc +
        "/" +
        n +
        T(" · a smaller τ sharpens the softmax and punishes hard negatives more");
    }
    draw();
  };

  // ---------- Chinchilla scaling ----------
  W.scaling = function (root, c) {
    // Parametric fit L(N, D) = E + A/N^α + B/D^β as refitted by Besiroglu et al. 2024
    // ("Chinchilla Scaling: A replication attempt"); it reproduces Chinchilla's ~20 tokens per parameter.
    var E = 1.8172,
      A = 482.01,
      B = 2085.43,
      al = 0.3478,
      be = 0.3658;
    var logC = c.log_c || 21;
    var box = controls(root);
    slider(box, {
      label: "compute budget C",
      min: 18,
      max: 25,
      step: 0.1,
      value: logC,
      fmt: function (v) {
        return "10^" + v.toFixed(1) + " FLOPs";
      },
      oninput: function (v) {
        logC = v;
        draw();
      },
    });
    var Wd = 500,
      Hd = 280,
      x0 = 55,
      x1 = 480,
      y0 = 20,
      y1 = 235;
    var svg = makeSvg(root, Wd, Hd, "loss along an iso-FLOP curve");
    var out = readout(root);
    function L(N, D) {
      return E + A / Math.pow(N, al) + B / Math.pow(D, be);
    }
    function draw() {
      clear(svg);
      var C = Math.pow(10, logC);
      var lnMin = 6,
        lnMax = 13;
      var pts = [];
      for (var ln = lnMin; ln <= lnMax + 1e-9; ln += 0.02) {
        var N = Math.pow(10, ln),
          D = C / (6 * N);
        if (D < 1e6) continue;
        pts.push([ln, L(N, D), N, D]);
      }
      var best = pts.reduce(function (m, p) {
        return p[1] < m[1] ? p : m;
      }, pts[0]);
      var lmin = best[1] - 0.15,
        lmax = Math.min(best[1] + 3, Math.max.apply(null, pts.map(function (p) { return p[1]; })));
      function X(ln) {
        return x0 + ((ln - lnMin) / (lnMax - lnMin)) * (x1 - x0);
      }
      function Y(l) {
        return y1 - ((Math.min(l, lmax) - lmin) / (lmax - lmin)) * (y1 - y0);
      }
      svgEl("line", { class: "ax", x1: x0, y1: y1, x2: x1, y2: y1 }, svg);
      svgEl("line", { class: "ax", x1: x0, y1: y0, x2: x0, y2: y1 }, svg);
      [
        [7, "10M"],
        [8, "100M"],
        [9, "1B"],
        [10, "10B"],
        [11, "100B"],
        [12, "1T"],
      ].forEach(function (t) {
        svgEl("line", { class: "grid", x1: X(t[0]), y1: y0, x2: X(t[0]), y2: y1 }, svg);
        text(svg, X(t[0]), y1 + 16, t[1], "ts tc");
      });
      text(svg, (x0 + x1) / 2, Hd - 4, "parameters N (tokens D = C / 6N)", "ts tc");
      for (var k = 0; k <= 4; k++) {
        var lv = lmin + ((lmax - lmin) * k) / 4;
        text(svg, x0 - 6, Y(lv) + 4, lv.toFixed(2), "ts", { "text-anchor": "end" });
      }
      text(svg, x0 - 6, y0 - 10, "loss", "ts", { "text-anchor": "end" });
      var d = pts
        .map(function (p, i) {
          return (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1);
        })
        .join(" ");
      svgEl("path", { d: d, class: "c1 thick" }, svg);
      svgEl("circle", { cx: X(best[0]), cy: Y(best[1]), r: 5, class: "f2" }, svg);
      text(svg, X(best[0]) + 8, Y(best[1]) - 8, "optimum", "t");
      out.textContent =
        "C = 10^" +
        logC.toFixed(1) +
        T(" FLOPs → best N ≈ ") +
        fmtNum(best[2]) +
        T(" parameters, D ≈ ") +
        fmtNum(best[3]) +
        T(" tokens (") +
        (best[3] / best[2]).toFixed(0) +
        T(" tokens per parameter), predicted loss ") +
        best[1].toFixed(3) +
        T(". Left of the optimum the model is too small; right of it, it sees too few tokens. Fit: L = 1.82 + 482/N^0.348 + 2085/D^0.366 (Chinchilla, as refitted by Besiroglu et al. 2024).");
    }
    draw();
  };

  // ---------- LoRA ----------
  W.lora = function (root, c) {
    var d = c.d || 4096;
    var ranks = [1, 2, 4, 8, 16, 32, 64, 128, 256];
    var ri = Math.max(0, ranks.indexOf(c.r || 8));
    var box = controls(root);
    slider(box, {
      label: "width d",
      min: 512,
      max: 8192,
      step: 512,
      value: d,
      oninput: function (v) {
        d = v;
        draw();
      },
    });
    slider(box, {
      label: "rank r",
      min: 0,
      max: ranks.length - 1,
      step: 1,
      value: ri,
      fmt: function (v) {
        return String(ranks[v]);
      },
      oninput: function (v) {
        ri = v;
        draw();
      },
    });
    var svg = makeSvg(root, 520, 250, "full weight matrix versus low-rank update");
    var out = readout(root);
    function draw() {
      clear(svg);
      var r = ranks[ri],
        S = 170,
        t = Math.max(2, (S * r) / d);
      var y = 40;
      svgEl("rect", { x: 20, y: y, width: S, height: S, class: "f1", "fill-opacity": 0.35, rx: 2 }, svg);
      text(svg, 20 + S / 2, y + S / 2 + 4, "W (frozen)", "t tc");
      text(svg, 20 + S / 2, y - 10, d + " × " + d, "ts tc");
      text(svg, 20 + S + 22, y + S / 2 + 6, "+", "tb", { "font-size": 20 });
      var bx = 20 + S + 50;
      svgEl("rect", { x: bx, y: y, width: t, height: S, class: "f2", rx: 1 }, svg);
      text(svg, bx + t / 2, y - 10, "B: " + d + "×" + r, "ts tc");
      text(svg, bx + t + 14, y + S / 2 + 6, "·", "tb", { "font-size": 20 });
      var ax = bx + t + 28;
      svgEl("rect", { x: ax, y: y, width: S, height: t, class: "f2", rx: 1 }, svg);
      text(svg, ax + S / 2, y - 10, "A: " + r + "×" + d, "ts tc");
      text(svg, ax + S / 2, y + t + 18, T("ΔW = B·A has rank ≤ ") + r, "ts tc");
      var full = d * d,
        lo = 2 * d * r;
      text(svg, 20, 238, T("trainable per matrix: full ") + fmtNum(full) + T(" vs LoRA ") + fmtNum(lo) + " (" + ((100 * lo) / full).toFixed(lo / full < 0.01 ? 2 : 1) + "%)", "t");
      out.textContent = T("Fine-tuning learns only B and A (B starts at 0, so training starts exactly at the pretrained model). After training, B·A can be merged into W, so inference costs nothing extra.");
    }
    draw();
  };

  // ---------- KV cache ----------
  W["kv-cache"] = function (root, c) {
    var v = {
      layers: c.layers || 32,
      kv_heads: c.kv_heads || 32,
      head_dim: c.head_dim || 128,
      logctx: Math.log2(c.context || 4096),
      batch: c.batch || 1,
      bytes: c.bytes || 2,
    };
    var gpu = c.gpu_gb || 80;
    var box = controls(root);
    var inputs = {};
    function add(key, label, min, max, step, fmt) {
      inputs[key] = slider(box, {
        label: label,
        min: min,
        max: max,
        step: step,
        value: v[key],
        fmt: fmt,
        oninput: function (x) {
          v[key] = x;
          draw();
        },
      });
    }
    add("layers", "layers", 1, 128, 1);
    add("kv_heads", "KV heads", 1, 128, 1);
    add("head_dim", "head dim", 32, 256, 16);
    add("logctx", "context", 9, 17, 1, function (x) {
      return fmtNum(Math.pow(2, x)) + T(" tokens");
    });
    add("batch", "batch", 1, 128, 1);
    add("bytes", "bytes / value", 0.5, 4, 0.5, function (x) {
      return x + (x === 2 ? " (bf16)" : x === 1 ? " (int8/fp8)" : x === 0.5 ? " (int4)" : x === 4 ? " (fp32)" : "");
    });
    var presets = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    [
      ["Llama-2-7B", 32, 32, 128],
      ["Llama-3-8B (GQA)", 32, 8, 128],
      ["Llama-2-70B (GQA)", 80, 8, 128],
    ].forEach(function (p) {
      button(presets, p[0], function () {
        v.layers = p[1];
        v.kv_heads = p[2];
        v.head_dim = p[3];
        ["layers", "kv_heads", "head_dim"].forEach(function (k) {
          inputs[k].value = v[k];
          inputs[k].dispatchEvent(new Event("input"));
        });
      });
    });
    var svg = makeSvg(root, 520, 110, "KV cache size versus GPU memory");
    var out = readout(root);
    function draw() {
      clear(svg);
      var ctx = Math.pow(2, v.logctx);
      var perTok = 2 * v.layers * v.kv_heads * v.head_dim * v.bytes;
      var total = perTok * ctx * v.batch;
      var gb = total / Math.pow(1024, 3);
      var frac = gb / gpu;
      svgEl("rect", { x: 20, y: 40, width: 480, height: 26, class: "fm", rx: 3 }, svg);
      svgEl("rect", { x: 20, y: 40, width: Math.min(480, 480 * frac), height: 26, class: frac > 1 ? "f2" : "f1", rx: 3 }, svg);
      text(svg, 20, 30, "KV cache " + fmtBytes(total) + "  (" + (100 * frac).toFixed(frac < 0.1 ? 1 : 0) + T("% of an ") + gpu + T(" GB GPU)"), "tb");
      text(svg, 20, 88, frac > 1 ? "does not fit: shorten the context, use fewer KV heads (GQA), quantise the cache, or shard it" : "fits, next to the model weights (which need their own memory)", "ts");
      out.textContent = T("size = 2 (K and V) × layers × KV heads × head dim × tokens × batch × bytes = ") + fmtBytes(perTok) + T(" per token.");
    }
    draw();
  };

  // ---------- quantization ----------
  W.quantize = function (root, c) {
    var bits = c.bits || 4,
      outlier = !!c.outlier;
    var r = rng(11),
      base = [];
    for (var i = 0; i < 48; i++) {
      var u1 = Math.max(1e-9, r()),
        u2 = r();
      base.push(Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2));
    }
    var box = controls(root);
    slider(box, {
      label: "bits",
      min: 2,
      max: 8,
      step: 1,
      value: bits,
      oninput: function (v) {
        bits = v;
        draw();
      },
    });
    toggle(box, "add one outlier weight", outlier, function (v) {
      outlier = v;
      draw();
    });
    var Wd = 520,
      Hd = 240,
      x0 = 40,
      x1 = 505,
      mid = 120;
    var svg = makeSvg(root, Wd, Hd, "weights and their quantised values");
    var out = readout(root);
    function draw() {
      clear(svg);
      var w = base.slice();
      if (outlier) w[30] = 9;
      var qmax = Math.pow(2, bits - 1) - 1;
      var amax = Math.max.apply(
        null,
        w.map(function (x) {
          return Math.abs(x);
        })
      );
      var s = amax / qmax;
      var q = w.map(function (x) {
        return Math.max(-qmax, Math.min(qmax, Math.round(x / s))) * s;
      });
      var scale = 95 / amax;
      function Y(x) {
        return mid - x * scale;
      }
      svgEl("line", { class: "ax", x1: x0, y1: mid, x2: x1, y2: mid }, svg);
      if (2 * qmax + 1 <= 64)
        for (var k = -qmax; k <= qmax; k++) svgEl("line", { class: "grid", x1: x0, y1: Y(k * s), x2: x1, y2: Y(k * s) }, svg);
      var dx = (x1 - x0) / w.length;
      var used = {};
      w.forEach(function (x, i) {
        var cx = x0 + dx * (i + 0.5);
        svgEl("line", { class: "cm thin", x1: cx, y1: Y(x), x2: cx, y2: Y(q[i]) }, svg);
        svgEl("circle", { cx: cx, cy: Y(x), r: 3, class: "f1" }, svg);
        svgEl("rect", { x: cx - 3, y: Y(q[i]) - 1.5, width: 6, height: 3, class: "f2" }, svg);
        used[Math.round(q[i] / s)] = true;
      });
      var mse =
        w.reduce(function (a, x, i) {
          return a + (x - q[i]) * (x - q[i]);
        }, 0) / w.length;
      text(svg, x0, Hd - 10, T("● original weight   ▬ quantised value   lines: the ") + (2 * qmax + 1) + T(" levels"), "ts");
      out.textContent =
        bits +
        T("-bit absmax: scale = max|w| / ") +
        qmax +
        " = " +
        s.toFixed(3) +
        " · " +
        Object.keys(used).length +
        T(" of ") +
        (2 * qmax + 1) +
        T(" levels used · mean squared error ") +
        mse.toFixed(4) +
        (outlier ? T(" · one outlier stretches the scale, so most small weights collapse onto a few levels") : "");
    }
    draw();
  };

  // ---------- Gaussian ----------
  W.gaussian = function (root, c) {
    var mu = c.mu || 0,
      sigma = c.sigma || 1;
    var box = controls(root);
    slider(box, {
      label: "mean μ",
      min: -3,
      max: 3,
      step: 0.1,
      value: mu,
      fmt: function (v) {
        return v.toFixed(1);
      },
      oninput: function (v) {
        mu = v;
        draw();
      },
    });
    slider(box, {
      label: "std σ",
      min: 0.3,
      max: 3,
      step: 0.05,
      value: sigma,
      fmt: function (v) {
        return v.toFixed(2);
      },
      oninput: function (v) {
        sigma = v;
        draw();
      },
    });
    var Wd = 500,
      Hd = 240,
      x0 = 30,
      x1 = 480,
      y0 = 20,
      y1 = 205,
      R = 6,
      top = 1.4;
    var svg = makeSvg(root, Wd, Hd, "normal density");
    var out = readout(root);
    function X(x) {
      return x0 + ((x + R) / (2 * R)) * (x1 - x0);
    }
    function Yp(p) {
      return y1 - (p / top) * (y1 - y0);
    }
    function pdf(x, m, s) {
      return Math.exp(-0.5 * Math.pow((x - m) / s, 2)) / (s * Math.sqrt(2 * Math.PI));
    }
    function area(a, b) {
      var d = "M" + X(a).toFixed(1) + "," + y1;
      for (var x = a; x <= b + 1e-9; x += (b - a) / 60) d += " L" + X(x).toFixed(1) + "," + Yp(pdf(x, mu, sigma)).toFixed(1);
      return d + " L" + X(b).toFixed(1) + "," + y1 + " Z";
    }
    function draw() {
      clear(svg);
      svgEl("path", { d: area(Math.max(-R, mu - 2 * sigma), Math.min(R, mu + 2 * sigma)), class: "f1", "fill-opacity": 0.15 }, svg);
      svgEl("path", { d: area(Math.max(-R, mu - sigma), Math.min(R, mu + sigma)), class: "f1", "fill-opacity": 0.3 }, svg);
      var ref = "",
        cur = "";
      for (var x = -R; x <= R + 1e-9; x += 0.05) {
        ref += (ref ? " L" : "M") + X(x).toFixed(1) + "," + Yp(pdf(x, 0, 1)).toFixed(1);
        cur += (cur ? " L" : "M") + X(x).toFixed(1) + "," + Yp(pdf(x, mu, sigma)).toFixed(1);
      }
      svgEl("path", { d: ref, class: "cm dash" }, svg);
      svgEl("path", { d: cur, class: "c1 thick" }, svg);
      svgEl("line", { class: "ax", x1: x0, y1: y1, x2: x1, y2: y1 }, svg);
      for (var t = -R; t <= R; t += 2) text(svg, X(t), y1 + 16, String(t), "ts tc");
      text(svg, X(R) - 4, y0 + 10, "dashed: standard normal N(0, 1)", "ts", { "text-anchor": "end" });
      out.textContent =
        "N(" +
        mu.toFixed(1) +
        ", " +
        sigma.toFixed(2) +
        "²)" +
        T(" · peak height 1/(σ√2π) = ") +
        pdf(mu, mu, sigma).toFixed(3) +
        T(" · dark band μ ± σ holds 68.3% of the probability, light band μ ± 2σ holds 95.4% · the area under the curve is always 1");
    }
    draw();
  };

  // ---------- registry for the other widget files ----------
  window.NBWidgets = {
    register: function (name, fn) {
      W[name] = fn;
      if (booted) boot(); // a widget file that runs after the first pass draws its own widgets
    },
    helpers: {
      svgEl: svgEl,
      htmlEl: htmlEl,
      text: text,
      clear: clear,
      makeSvg: makeSvg,
      controls: controls,
      slider: slider,
      toggle: toggle,
      button: button,
      readout: readout,
      softmax: softmax,
      pct: pct,
      fmtNum: fmtNum,
      fmtBytes: fmtBytes,
      rng: rng,
      bars: bars,
      CHIP_CLASSES: CHIP_CLASSES,
      T: T,
    },
    T: T,
  };

  // ---------- boot ----------
  // Widget files load with `defer`, in order, and may run after this one has started, so a widget whose
  // file has not registered yet is simply left for later; register() draws it once its code arrives.
  var booted = false;
  function boot() {
    booted = true;
    document.querySelectorAll(".nb-widget[data-widget]").forEach(function (el) {
      if (el.getAttribute("data-ready")) return;
      var name = el.getAttribute("data-widget");
      if (!W[name]) return;
      el.setAttribute("data-ready", "1");
      // The site's MathJax treats $...$ as inline math anywhere on the page. Widgets print their own text
      // (shell prompts like "~$", $HOME, awk '{print $3}'), so keep MathJax out of them.
      el.classList.add("mathjax_ignore", "tex2jax_ignore");
      var cfg = {};
      try {
        cfg = JSON.parse(el.getAttribute("data-config") || "{}");
      } catch (e) {
        el.textContent = T("Widget config is not valid JSON.");
        return;
      }
      try {
        W[name](el, cfg, window.NBWidgets.helpers);
      } catch (e) {
        el.textContent = T("This interactive figure could not be drawn.");
        if (window.console) console.error(e);
      }
    });
  }
  // Anything still missing once the page has fully loaded is a real error (e.g. a misspelt name).
  window.addEventListener("load", function () {
    boot();
    document.querySelectorAll(".nb-widget[data-widget]:not([data-ready])").forEach(function (el) {
      el.textContent = T("Unknown widget: ") + el.getAttribute("data-widget");
    });
  });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
