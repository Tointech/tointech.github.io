// Interactive figures: math widgets (Part I). Registered with the core in notebook-widgets.js.
// vectors · matrix-transform · derivative · bayes · likelihood · divergence · svd · chain · taylor · entropy ·
// eigen-spin · span · lp-ball · jacobian · constrained · slope-dial · dice · simpson · darts · mutual
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var T = H.T;
  var svgEl = H.svgEl,
    htmlEl = H.htmlEl,
    text = H.text,
    clear = H.clear;
  var uid = 0;

  // ---------- shared helpers ----------
  // Number with d decimals, a real minus sign and no "−0.00".
  function fmt(v, d) {
    if (!isFinite(v)) return v > 0 ? "∞" : "−∞";
    var s = Math.abs(v) < 0.5 * Math.pow(10, -d) ? (0).toFixed(d) : v.toFixed(d);
    return s.replace("-", "−");
  }
  // Short form: drop trailing zeros (2.50 -> 2.5, 3.00 -> 3).
  function short(v, d) {
    var s = fmt(v, d === undefined ? 2 : d);
    if (s.indexOf(".") >= 0) s = s.replace(/0+$/, "").replace(/\.$/, "");
    return s;
  }
  function sci(v) {
    if (v === 0) return "0";
    if (v >= 0.01 && v < 1000) return v.toPrecision(3);
    var e = Math.floor(Math.log(v) / Math.LN10);
    return (v / Math.pow(10, e)).toFixed(2) + "·10" + sup(e);
  }
  function sup(n) {
    var m = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
    return String(n)
      .split("")
      .map(function (ch) {
        return m[ch] || ch;
      })
      .join("");
  }
  function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
  }
  // An arrow from (x1,y1) to (x2,y2) in SVG units: a line plus a filled head.
  function arrow(g, x1, y1, x2, y2, lineCls, headCls, size) {
    var s = size || 9;
    var dx = x2 - x1,
      dy = y2 - y1,
      L = Math.sqrt(dx * dx + dy * dy);
    if (L < 1e-6) return;
    var ux = dx / L,
      uy = dy / L;
    var hs = Math.min(s, L * 0.6);
    var bx = x2 - ux * hs,
      by = y2 - uy * hs;
    svgEl("line", { x1: x1.toFixed(1), y1: y1.toFixed(1), x2: bx.toFixed(1), y2: by.toFixed(1), class: lineCls }, g);
    var w = hs * 0.45;
    var pts = [
      [x2, y2],
      [bx - uy * w, by + ux * w],
      [bx + uy * w, by - ux * w],
    ]
      .map(function (q) {
        return q[0].toFixed(1) + "," + q[1].toFixed(1);
      })
      .join(" ");
    svgEl("polygon", { points: pts, class: headCls }, g);
  }
  // A clip rectangle with a site-unique id; returns the attribute value "url(#…)".
  function clipRect(svg, x, y, w, h) {
    var id = "nbw-math-clip-" + ++uid;
    var defs = svgEl("defs", {}, svg);
    var cp = svgEl("clipPath", { id: id }, defs);
    svgEl("rect", { x: x, y: y, width: w, height: h }, cp);
    return "url(#" + id + ")";
  }
  // Pointer position in viewBox units, for mouse and touch events.
  function pointer(svg, e, W, Hh) {
    var t = e.touches && e.touches.length ? e.touches[0] : e.changedTouches && e.changedTouches.length ? e.changedTouches[0] : e;
    var r = svg.getBoundingClientRect();
    if (!r.width || !r.height) return { x: 0, y: 0 };
    return { x: ((t.clientX - r.left) / r.width) * W, y: ((t.clientY - r.top) / r.height) * Hh };
  }
  // Dragging: pick(pt) returns a handle id (or null to ignore the press); move(id, pt) updates the state.
  // Listeners sit on the svg and the document, so redrawing the handles never breaks a drag.
  function draggable(svg, W, Hh, pick, move) {
    var active = null;
    function mv(e) {
      if (active === null) return;
      if (e.cancelable) e.preventDefault();
      move(active, pointer(svg, e, W, Hh));
    }
    function up() {
      active = null;
      document.removeEventListener("mousemove", mv);
      document.removeEventListener("mouseup", up);
      document.removeEventListener("touchmove", mv);
      document.removeEventListener("touchend", up);
      document.removeEventListener("touchcancel", up);
    }
    function down(e) {
      var p = pointer(svg, e, W, Hh);
      var id = pick(p);
      if (id === null || id === undefined) return;
      if (e.cancelable) e.preventDefault();
      active = id;
      move(active, p);
      document.addEventListener("mousemove", mv);
      document.addEventListener("mouseup", up);
      document.addEventListener("touchmove", mv, { passive: false });
      document.addEventListener("touchend", up);
      document.addEventListener("touchcancel", up);
    }
    svg.addEventListener("mousedown", down);
    svg.addEventListener("touchstart", down, { passive: false });
    svg.classList.add("nbw-clickable");
  }
  // Set a core slider programmatically (value and its label), optionally firing its oninput.
  function setSlider(input, v, fire) {
    input.value = v;
    if (fire) input.dispatchEvent(new Event("input"));
    else {
      var lab = input.parentNode && input.parentNode.querySelector("b");
      if (lab && input._fmt) lab.textContent = input._fmt(parseFloat(input.value));
    }
  }
  function slider(box, opts) {
    var s = H.slider(box, opts);
    s._fmt = opts.fmt || String;
    return s;
  }
  function buttons(box) {
    return htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
  }

  // =====================================================================
  // vectors: two draggable arrows, dot product, norms, angle, distance, projection
  // =====================================================================
  window.NBWidgets.register("vectors", function (root, c) {
    var a0 = c.a || [3, 1],
      b0 = c.b || [1, 2];
    var a = a0.slice(),
      b = b0.slice();
    var show = c.show || "dot";
    var snap = c.snap === undefined ? 0.5 : c.snap;
    var proj = c.projection !== undefined ? !!c.projection : show === "projection";
    var diff = c.difference !== undefined ? !!c.difference : show === "distance";
    var sum = c.sum !== undefined ? !!c.sum : show === "sum";
    // c.play: "walk" (a, then b) · "legs" (across, up, straight) · "stretch" (b longer and shorter) · "turn" (b all the way round)
    var mode = c.play,
      END = { walk: 2, legs: 3 }[mode] || 0,
      prog = 0,
      from = 0,
      base = b.slice(),
      mo = null;
    var box = H.controls(root);
    function angleOf(v) {
      return ((Math.atan2(v[1], v[0]) * 180) / Math.PI + 360) % 360;
    }
    function dragged() {
      if (mode === "stretch") base = b.slice();
      if (mode === "stretch" || mode === "turn") setSlider(mo.input, mode === "turn" ? angleOf(b) : 1, false);
    }
    if (END)
      mo = motion(box, {
        play: mode === "walk" ? "▶ Walk along a, then along b" : "▶ Walk across, then up",
        label: mode === "walk" ? "progress (1 = end of a, 2 = then b)" : "progress (1 = across, 2 = up, 3 = straight line)",
        max: END,
        step: 0.01,
        value: 0,
        ms: 2000 * END,
        fmt: function (v) {
          return fmt(v, 2);
        },
        path: stages(END),
        show: function (v) {
          prog = v;
          draw();
        },
      });
    else if (mode === "stretch")
      mo = motion(box, {
        play: "▶ Stretch b, then shrink it",
        label: "length of b",
        min: 0.4,
        max: 2.5,
        step: 0.01,
        value: 1,
        ms: 6000,
        fmt: function (v) {
          return "×" + fmt(v, 2);
        },
        path: function (u) {
          return u < 0.4 ? 1 + 1.5 * ease(u / 0.4) : u < 0.8 ? 2.5 - 2.1 * ease((u - 0.4) / 0.4) : 0.4 + 0.6 * ease((u - 0.8) / 0.2);
        },
        show: function (v) {
          b = [base[0] * v, base[1] * v];
          draw();
        },
      });
    else if (mode === "turn")
      mo = motion(box, {
        play: "▶ Turn b all the way round",
        label: "direction of b",
        max: 360,
        step: 1,
        value: angleOf(b),
        ms: 9000,
        fmt: function (v) {
          return fmt(v, 0) + "°";
        },
        path: function (u) {
          if (u === 0) from = angleOf(b);
          return u === 1 ? from : (from + 360 * u) % 360;
        },
        show: function (v) {
          var L = Math.hypot(b[0], b[1]),
            r = (v * Math.PI) / 180;
          b = [L * Math.cos(r), L * Math.sin(r)];
          draw();
        },
      });
    H.toggle(box, "show a + b (head to tail)", sum, function (v) {
      sum = v;
      draw();
    });
    H.toggle(box, "show the projection of b onto a", proj, function (v) {
      proj = v;
      draw();
    });
    H.toggle(box, "show a − b (the distance between the tips)", diff, function (v) {
      diff = v;
      draw();
    });
    var bt = buttons(box);
    H.button(bt, "Reset", function () {
      a = a0.slice();
      b = b0.slice();
      dragged();
      draw();
    });
    H.button(bt, "b ⟂ a", function () {
      var L = Math.sqrt(b[0] * b[0] + b[1] * b[1]) || 2;
      var La = Math.sqrt(a[0] * a[0] + a[1] * a[1]) || 1;
      b = [(-a[1] / La) * L, (a[0] / La) * L];
      dragged();
      draw();
    });
    H.button(bt, "b = 2a", function () {
      b = [2 * a[0], 2 * a[1]];
      dragged();
      draw();
    });
    var Wd = 560,
      Hd = 320,
      L0 = 10,
      T0 = 10,
      S = 300,
      XMIN = -4,
      XMAX = 6,
      YMIN = -4,
      YMAX = 6,
      U = S / (XMAX - XMIN);
    function sx(x) {
      return L0 + (x - XMIN) * U;
    }
    function sy(y) {
      return T0 + (YMAX - y) * U;
    }
    var svg = H.makeSvg(root, Wd, Hd, "two vectors a and b with their dot product, angle and projection");
    var out = H.readout(root);
    var clipUrl;
    draggable(
      svg,
      Wd,
      Hd,
      function (p) {
        var da = Math.hypot(p.x - sx(a[0]), p.y - sy(a[1])),
          db = Math.hypot(p.x - sx(b[0]), p.y - sy(b[1]));
        var best = da <= db ? "a" : "b";
        return Math.min(da, db) < 28 ? best : null;
      },
      function (id, p) {
        var x = XMIN + (p.x - L0) / U,
          y = YMAX - (p.y - T0) / U;
        if (snap > 0) {
          x = Math.round(x / snap) * snap;
          y = Math.round(y / snap) * snap;
        }
        x = clamp(x, XMIN, XMAX);
        y = clamp(y, YMIN, YMAX);
        var v = id === "a" ? a : b;
        if (v[0] === x && v[1] === y) return;
        v[0] = x;
        v[1] = y;
        dragged();
        draw();
      }
    );
    function draw() {
      clear(svg);
      var going = END && prog < END - 0.005;
      clipUrl = clipRect(svg, L0, T0, S, S);
      var g = svgEl("g", { "clip-path": clipUrl }, svg);
      for (var k = XMIN; k <= XMAX; k++) {
        svgEl("line", { class: "grid", x1: sx(k), y1: T0, x2: sx(k), y2: T0 + S }, g);
        svgEl("line", { class: "grid", x1: L0, y1: sy(k), x2: L0 + S, y2: sy(k) }, g);
      }
      svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: L0 + S, y2: sy(0) }, g);
      svgEl("line", { class: "ax", x1: sx(0), y1: T0, x2: sx(0), y2: T0 + S }, g);
      for (k = XMIN + 2; k < XMAX; k += 2) {
        if (k === 0) continue;
        text(g, sx(k), sy(0) + 13, String(k).replace("-", "−"), "ts tc", { "font-size": 10 });
        text(g, sx(0) - 4, sy(k) + 4, String(k).replace("-", "−"), "ts", { "font-size": 10, "text-anchor": "end" });
      }
      var dot = a[0] * b[0] + a[1] * b[1];
      var na = Math.sqrt(a[0] * a[0] + a[1] * a[1]),
        nb = Math.sqrt(b[0] * b[0] + b[1] * b[1]);
      var ok = na > 1e-9 && nb > 1e-9;
      var cos = ok ? clamp(dot / (na * nb), -1, 1) : 0;
      var ang = ok ? (Math.acos(cos) * 180) / Math.PI : 0;
      var dx = a[0] - b[0],
        dy = a[1] - b[1],
        dist = Math.sqrt(dx * dx + dy * dy);
      var pc = na > 1e-9 ? dot / (na * na) : 0,
        pv = [pc * a[0], pc * a[1]];
      // angle arc
      if (ok) {
        var ta = Math.atan2(a[1], a[0]),
          tb = Math.atan2(b[1], b[0]);
        var d = tb - ta;
        while (d > Math.PI) d -= 2 * Math.PI;
        while (d <= -Math.PI) d += 2 * Math.PI;
        var r = 22;
        var x1 = sx(0) + r * Math.cos(ta),
          y1 = sy(0) - r * Math.sin(ta),
          x2 = sx(0) + r * Math.cos(ta + d),
          y2 = sy(0) - r * Math.sin(ta + d);
        svgEl("path", { class: "ax", d: "M" + x1.toFixed(1) + "," + y1.toFixed(1) + " A" + r + "," + r + " 0 0 " + (d > 0 ? 0 : 1) + " " + x2.toFixed(1) + "," + y2.toFixed(1) }, g);
        var tm = ta + d / 2;
        text(g, sx(0) + 34 * Math.cos(tm), sy(0) - 34 * Math.sin(tm) + 4, "θ", "t tc");
      }
      // projection of b onto a
      if (proj && na > 1e-9) {
        var ux = a[0] / na,
          uy = a[1] / na;
        svgEl("line", { class: "cm thin dash", x1: sx(-20 * ux), y1: sy(-20 * uy), x2: sx(20 * ux), y2: sy(20 * uy) }, g);
        svgEl("line", { class: "cm dash", x1: sx(b[0]), y1: sy(b[1]), x2: sx(pv[0]), y2: sy(pv[1]) }, g);
        // right-angle marker at the foot
        var px = -uy,
          py = ux;
        var side = (b[0] - pv[0]) * px + (b[1] - pv[1]) * py >= 0 ? 1 : -1;
        var m = 0.25,
          back = pc >= 0 ? -1 : 1;
        if (Math.abs(pc) * na > 0.3 && dist > 0) {
          var q1 = [pv[0] + back * m * ux, pv[1] + back * m * uy],
            q2 = [q1[0] + side * m * px, q1[1] + side * m * py],
            q3 = [pv[0] + side * m * px, pv[1] + side * m * py];
          svgEl("path", { class: "cm thin", d: "M" + sx(q1[0]) + "," + sy(q1[1]) + " L" + sx(q2[0]) + "," + sy(q2[1]) + " L" + sx(q3[0]) + "," + sy(q3[1]) }, g);
        }
        arrow(g, sx(0), sy(0), sx(pv[0]), sy(pv[1]), "c3 thick", "f3", 9);
      }
      if (mode === "legs" && diff) {
        var ex = a[0] + clamp(prog, 0, 1) * (b[0] - a[0]),
          ey = a[1] + clamp(prog - 1, 0, 1) * (b[1] - a[1]);
        svgEl("line", { class: "cm thick", x1: sx(a[0]), y1: sy(a[1]), x2: sx(ex), y2: sy(a[1]) }, g);
        svgEl("line", { class: "cm thick", x1: sx(b[0]), y1: sy(a[1]), x2: sx(b[0]), y2: sy(ey) }, g);
        if (prog >= 1) text(g, (sx(a[0]) + sx(b[0])) / 2, sy(a[1]) + (b[1] >= a[1] ? 16 : -7), short(Math.abs(b[0] - a[0])), "tb tc");
        if (prog >= 2) text(g, sx(b[0]) + (b[0] >= a[0] ? 8 : -16), (sy(a[1]) + sy(b[1])) / 2 + 4, short(Math.abs(b[1] - a[1])), "tb");
        var w = clamp(prog - 2, 0, 1);
        if (going && w > 0) svgEl("line", { class: "c3 thick", x1: sx(a[0]), y1: sy(a[1]), x2: sx(a[0] + w * (b[0] - a[0])), y2: sy(a[1] + w * (b[1] - a[1])) }, g);
      }
      if (diff && !going) {
        svgEl("line", { class: "c3 thick dash", x1: sx(b[0]), y1: sy(b[1]), x2: sx(a[0]), y2: sy(a[1]) }, g);
        text(g, (sx(a[0]) + sx(b[0])) / 2 + (mode === "legs" ? -16 : 6), (sy(a[1]) + sy(b[1])) / 2 - 6, "‖a − b‖", "f3", { "font-size": 12, "text-anchor": mode === "legs" ? "end" : "start" });
      }
      var sm = [a[0] + b[0], a[1] + b[1]];
      if (sum && going && prog > 0) {
        var wa = clamp(prog, 0, 1),
          wb = clamp(prog - 1, 0, 1);
        if (wb > 0) arrow(g, sx(a[0]), sy(a[1]), sx(a[0] + wb * b[0]), sy(a[1] + wb * b[1]), "c2 thick dash", "f2", 11);
        svgEl("circle", { cx: sx(wa * a[0] + wb * b[0]), cy: sy(wa * a[1] + wb * b[1]), r: 7, class: "f3" }, g);
      }
      if (sum && !going) {
        svgEl("line", { class: "c2 dash", x1: sx(a[0]), y1: sy(a[1]), x2: sx(sm[0]), y2: sy(sm[1]) }, g);
        svgEl("line", { class: "c1 dash", x1: sx(b[0]), y1: sy(b[1]), x2: sx(sm[0]), y2: sy(sm[1]) }, g);
        arrow(g, sx(0), sy(0), sx(sm[0]), sy(sm[1]), "c3 thick", "f3", 11);
        text(g, sx(sm[0]) + 8, sy(sm[1]) - 6, "a + b", "f3", { "font-size": 13, "font-weight": 700 });
      }
      arrow(g, sx(0), sy(0), sx(a[0]), sy(a[1]), "c1 thick", "f1", 11);
      arrow(g, sx(0), sy(0), sx(b[0]), sy(b[1]), "c2 thick", "f2", 11);
      svgEl("circle", { cx: sx(a[0]), cy: sy(a[1]), r: 8, class: "f1", "fill-opacity": 0.25 }, svg);
      svgEl("circle", { cx: sx(b[0]), cy: sy(b[1]), r: 8, class: "f2", "fill-opacity": 0.25 }, svg);
      text(svg, sx(a[0]) + 10, sy(a[1]) + (a[1] >= b[1] ? -8 : 16), "a", "f1", { "font-size": 14, "font-weight": 700 });
      text(svg, sx(b[0]) + 10, sy(b[1]) + (b[1] > a[1] ? -8 : 16), "b", "f2", { "font-size": 14, "font-weight": 700 });
      text(svg, L0 + 4, T0 + S - 6, "drag the arrow tips", "ts");
      // panel
      var P = 330;
      var rows = [
        { k: "", s: "a = (" + short(a[0]) + ", " + short(a[1]) + ")", cls: "f1" },
        { k: "", s: "b = (" + short(b[0]) + ", " + short(b[1]) + ")", cls: "f2" },
        sum && !going ? { k: "sum", s: "a + b = (" + short(sm[0]) + ", " + short(sm[1]) + "), ‖a + b‖ = " + fmt(Math.hypot(sm[0], sm[1]), 2), cls: "f3" } : null,
        { k: "dot", s: "a·b = " + short(dot, 3) },
        { k: "", s: "‖a‖ = " + fmt(na, 2) + ",  ‖b‖ = " + fmt(nb, 2) },
        { k: "cosine", s: T("angle θ = ") + (ok ? fmt(ang, 1) + "°" : T("none (zero vector)")) },
        { k: "cosine", s: "cos θ = " + (ok ? fmt(cos, 3) : T("none")) },
        { k: "distance", s: "‖a − b‖ = " + (going && mode === "legs" ? "?" : fmt(dist, 2)) },
        { k: "projection", s: na > 1e-9 ? "proj = (" + fmt(pv[0], 2) + ", " + fmt(pv[1], 2) + ")" : T("proj: a is zero") },
        { k: "projection", s: na > 1e-9 ? T("signed length = ") + fmt(dot / na, 2) : "" },
      ];
      rows = rows.filter(function (row) {
        return row;
      });
      var gap = rows.length > 9 ? 27 : 28;
      rows.forEach(function (row, i) {
        var y = 34 + i * gap;
        var hi = row.k && row.k === show;
        if (hi) svgEl("rect", { x: P - 6, y: y - 18, width: 232, height: 26, rx: 4, class: "fm" }, svg);
        text(svg, P, y, row.s, row.cls ? row.cls + (hi ? " tb" : "") : hi ? "tb" : "t", row.cls ? { "font-size": 13 } : {});
      });
      // explanation
      var sgn = Math.abs(dot) < 1e-9 ? T("zero: the arrows are perpendicular (θ = 90°)") : dot > 0 ? T("positive: they point the same way (θ < 90°)") : T("negative: they point apart (θ > 90°)");
      var msg;
      if (show === "sum") {
        msg =
          "a + b = (" + short(a[0]) + " + " + short(b[0]) + ", " + short(a[1]) + " + " + short(b[1]) + ") = (" + short(sm[0]) + ", " + short(sm[1]) + ")" + T(": walk along a, then along b (dashed), or b then a: same end point. Triangle inequality: ‖a + b‖ = ") +
          fmt(Math.hypot(sm[0], sm[1]), 2) + " ≤ ‖a‖ + ‖b‖ = " + fmt(na + nb, 2) + T(", with equality only when a and b point the same way (press “b = 2a”).");
      } else if (show === "cosine") {
        msg = ok
          ? "cos θ = a·b / (‖a‖‖b‖) = " + short(dot, 3) + " / (" + fmt(na, 2) + " × " + fmt(nb, 2) + ") = " + fmt(cos, 3) + T(". It only sees the direction: press “b = 2a” or slide b along its own line and cos θ stays put while a·b and ‖a − b‖ change. 1 = same direction, 0 = perpendicular, −1 = opposite.")
          : T("A zero vector has no direction, so the angle and cosine are not defined.");
      } else if (show === "distance") {
        msg =
          "‖a − b‖ = √((" + short(a[0]) + " − " + short(b[0]) + ")² + (" + short(a[1]) + " − " + short(b[1]) + ")²) = " + fmt(dist, 2) + T(", the green dashed segment. Check: ‖a‖² − 2a·b + ‖b‖² = ") + short(na * na, 2) + " − " + short(2 * dot, 2) + " + " + short(nb * nb, 2) + " = " + short(dist * dist, 2) + " = ‖a − b‖².";
      } else if (show === "projection") {
        msg =
          na > 1e-9
            ? T("The shadow of b on the line of a is (a·b / ‖a‖²) a = (") + short(dot, 2) + " / " + short(na * na, 2) + ") a = (" + fmt(pv[0], 2) + ", " + fmt(pv[1], 2) + ")" + T(", signed length a·b / ‖a‖ = ") + fmt(dot / na, 2) + T(". The leftover b − proj is perpendicular to a; past 90° the shadow points backwards.")
            : T("Projecting onto the zero vector is not defined: drag a away from the origin.");
      } else {
        msg = "a·b = " + short(a[0]) + "·" + short(b[0]) + " + " + short(a[1]) + "·" + short(b[1]) + " = " + short(dot, 3) + " = ‖a‖‖b‖ cos θ, " + sgn + T(". Press “b ⟂ a” to make it 0, or “b = 2a” to see that it also grows with length.");
      }
      if (going && sum) msg = T("Walk along a, then along a copy of b that starts where a ends. Where do you arrive?");
      if (going && mode === "legs") msg = T("From the tip of a to the tip of b: first straight across, then straight up. How long is the direct line?");
      out.textContent = msg;
    }
    draw();
  });

  // =====================================================================
  // matrix-transform: a 2×2 matrix acting on the plane; det as area; real eigenvectors
  // =====================================================================
  window.NBWidgets.register("matrix-transform", function (root, c) {
    var m = c.m || [
      [2, -1],
      [1, 1],
    ];
    var A = [m[0][0], m[0][1], m[1][0], m[1][1]];
    var eig = !!c.show_eigen;
    var xv = c.x || null;
    var names = ["a (row 1, col 1)", "b (row 1, col 2)", "c (row 2, col 1)", "d (row 2, col 2)"];
    var box = H.controls(root);
    var inputs = names.map(function (nm, i) {
      return slider(box, {
        label: nm,
        min: -3,
        max: 3,
        step: 0.01,
        value: A[i],
        fmt: function (v) {
          return fmt(v, 2);
        },
        oninput: function (v) {
          A[i] = v;
          seek(1);
        },
      });
    });
    var c30 = Math.cos(Math.PI / 6),
      s30 = Math.sin(Math.PI / 6);
    var presets = [
      ["start", A.slice()],
      ["identity", [1, 0, 0, 1]],
      ["rotate 30°", [c30, -s30, s30, c30]],
      ["shear", [1, 1, 0, 1]],
      ["scale", [2, 0, 0, 0.5]],
      ["projection", [1, 0, 0, 0]],
      ["reflection", [1, 0, 0, -1]],
    ];
    var bt = buttons(box);
    presets.forEach(function (p) {
      H.button(bt, p[0], function () {
        for (var i = 0; i < 4; i++) {
          A[i] = p[1][i]; // exact, so that a rotation has determinant 1; sliders and labels round it
          setSlider(inputs[i], A[i], false);
        }
        play();
      });
    });
    // Motion: M is the map drawn right now, on the way from the identity (t = 0) to A (t = 1).
    // Each point moves in a straight line, M = I + t(A − I), so eigenvectors never leave their lines;
    // a rotation (with scaling) turns instead, so that it does not seem to shrink on the way.
    var t = 1,
      M = A.slice(),
      run = 0;
    var bm = buttons(box);
    H.button(bm, "▶ Play the move", function () {
      play();
    });
    var tIn = slider(box, {
      label: "progress (0 = before, 1 = after)",
      min: 0,
      max: 1,
      step: 0.01,
      value: 1,
      fmt: function (v) {
        return fmt(v, 2);
      },
      oninput: function (v) {
        seek(v);
      },
    });
    function show(v) {
      t = v;
      if (t === 1) M = A.slice();
      else if (Math.abs(A[2]) > 1e-9 && Math.abs(A[0] - A[3]) < 1e-9 && Math.abs(A[1] + A[2]) < 1e-9) {
        var ang = t * Math.atan2(A[2], A[0]),
          len = Math.pow(Math.hypot(A[0], A[2]), t);
        M = [len * Math.cos(ang), -len * Math.sin(ang), len * Math.sin(ang), len * Math.cos(ang)];
      } else M = [1 + t * (A[0] - 1), t * A[1], t * A[2], 1 + t * (A[3] - 1)];
      setSlider(tIn, t, false);
      draw();
    }
    // Jump to one moment and stop any motion under way.
    function seek(v) {
      run++;
      show(v);
    }
    function play() {
      if (!window.requestAnimationFrame) return seek(1);
      var id = ++run,
        t0 = null;
      show(0);
      function step(now) {
        if (id !== run) return;
        if (t0 === null) t0 = now;
        var u = clamp((now - t0) / 2200, 0, 1);
        show(u * u * (3 - 2 * u)); // ease in and out
        if (u < 1) window.requestAnimationFrame(step);
      }
      window.requestAnimationFrame(step);
    }
    H.toggle(box, "show eigenvectors (directions that only get stretched)", eig, function (v) {
      eig = v;
      draw();
    });
    var Wd = 560,
      Hd = 340,
      L0 = 10,
      T0 = 10,
      S = 320,
      R = 4,
      U = S / (2 * R);
    function sx(x) {
      return L0 + (x + R) * U;
    }
    function sy(y) {
      return T0 + (R - y) * U;
    }
    function ap(x, y) {
      return [M[0] * x + M[1] * y, M[2] * x + M[3] * y];
    }
    var svg = H.makeSvg(root, Wd, Hd, "a 2 by 2 matrix transforming the grid and the unit square");
    var out = H.readout(root);
    function eigen() {
      var tr = A[0] + A[3],
        det = A[0] * A[3] - A[1] * A[2];
      var disc = tr * tr - 4 * det;
      if (disc < -1e-9) return { real: false, re: tr / 2, im: Math.sqrt(-disc) / 2 };
      var sq = Math.sqrt(Math.max(0, disc));
      var ls = [(tr + sq) / 2, (tr - sq) / 2];
      var scale = Math.max(1, Math.abs(A[0]), Math.abs(A[1]), Math.abs(A[2]), Math.abs(A[3]));
      if (Math.abs(A[1]) < 1e-9 * scale && Math.abs(A[2]) < 1e-9 * scale && Math.abs(A[0] - A[3]) < 1e-9 * scale)
        return { real: true, all: true, ls: [A[0], A[0]] };
      var vs = ls.map(function (l) {
        var v;
        var r1 = [A[1], l - A[0]],
          r2 = [l - A[3], A[2]];
        var n1 = Math.hypot(r1[0], r1[1]),
          n2 = Math.hypot(r2[0], r2[1]);
        v = n1 >= n2 ? r1 : r2;
        var n = Math.max(n1, n2);
        if (n < 1e-12) return [1, 0];
        v = [v[0] / n, v[1] / n];
        if (v[0] < -1e-12 || (Math.abs(v[0]) < 1e-12 && v[1] < 0)) v = [-v[0], -v[1]];
        return v;
      });
      var same = sq < 1e-9;
      return { real: true, ls: ls, vs: same ? [vs[0]] : vs, defective: same };
    }
    function draw() {
      clear(svg);
      var cu = clipRect(svg, L0, T0, S, S);
      var g = svgEl("g", { "clip-path": cu }, svg);
      var k;
      for (k = -R; k <= R; k++) {
        svgEl("line", { class: "grid", x1: sx(k), y1: T0, x2: sx(k), y2: T0 + S }, g);
        svgEl("line", { class: "grid", x1: L0, y1: sy(k), x2: L0 + S, y2: sy(k) }, g);
      }
      svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: L0 + S, y2: sy(0), "stroke-opacity": 0.35 }, g);
      svgEl("line", { class: "ax", x1: sx(0), y1: T0, x2: sx(0), y2: T0 + S, "stroke-opacity": 0.35 }, g);
      // transformed grid
      var far = 40;
      for (k = -8; k <= 8; k++) {
        var p1 = ap(k, -far),
          p2 = ap(k, far),
          q1 = ap(-far, k),
          q2 = ap(far, k);
        var axis = k === 0;
        svgEl("line", { class: "c1 thin", "stroke-opacity": axis ? 0.8 : 0.35, x1: sx(p1[0]).toFixed(1), y1: sy(p1[1]).toFixed(1), x2: sx(p2[0]).toFixed(1), y2: sy(p2[1]).toFixed(1) }, g);
        svgEl("line", { class: "c1 thin", "stroke-opacity": axis ? 0.8 : 0.35, x1: sx(q1[0]).toFixed(1), y1: sy(q1[1]).toFixed(1), x2: sx(q2[0]).toFixed(1), y2: sy(q2[1]).toFixed(1) }, g);
      }
      var det = A[0] * A[3] - A[1] * A[2],
        now = M[0] * M[3] - M[1] * M[2]; // the same as det once the move is finished
      // unit square before and after
      svgEl("rect", { x: sx(0), y: sy(1), width: U, height: U, class: "fm" }, g);
      svgEl("rect", { x: sx(0), y: sy(1), width: U, height: U, class: "cm thin dash" }, g);
      var e1 = ap(1, 0),
        e2 = ap(0, 1);
      var poly = [
        [0, 0],
        e1,
        [e1[0] + e2[0], e1[1] + e2[1]],
        e2,
      ]
        .map(function (p) {
          return sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1);
        })
        .join(" ");
      svgEl("polygon", { points: poly, class: now < 0 ? "f2" : "f1", "fill-opacity": 0.22 }, g);
      svgEl("polygon", { points: poly, class: now < 0 ? "c2" : "c1" }, g);
      // eigenvectors
      var E = eigen();
      if (eig && E.real) {
        var dirs = E.all ? [[1, 0], [0, 1]] : E.vs;
        dirs.forEach(function (v, i) {
          var l = E.all ? E.ls[0] : E.ls[i];
          svgEl("line", { class: "c3 dash", x1: sx(-far * v[0]), y1: sy(-far * v[1]), x2: sx(far * v[0]), y2: sy(far * v[1]) }, g);
          var lt = 1 + t * (l - 1); // the stretch so far
          arrow(g, sx(0), sy(0), sx(lt * v[0]), sy(lt * v[1]), "c3 thick", "f3", 10);
          var lx = clamp(sx(-3.3 * v[0]) + 6, L0 + 6, L0 + S - 60),
            ly = clamp(sy(-3.3 * v[1]) - 6, T0 + 16, T0 + S - 8);
          text(g, lx, ly, "λ = " + short(l, 2), "f3", { "font-size": 12, "font-weight": 700 });
        });
      }
      // e1, e2 and their images
      arrow(g, sx(0), sy(0), sx(1), sy(0), "cm thin", "fm", 7);
      arrow(g, sx(0), sy(0), sx(0), sy(1), "cm thin", "fm", 7);
      arrow(g, sx(0), sy(0), sx(e1[0]), sy(e1[1]), "c2 thick", "f2", 10);
      arrow(g, sx(0), sy(0), sx(e2[0]), sy(e2[1]), "c3 thick", "f3", 10);
      text(g, sx(e1[0]) + 6, sy(e1[1]) + 14, "Ae₁", "f2", { "font-size": 12 });
      text(g, sx(e2[0]) + 6, sy(e2[1]) - 6, "Ae₂", "f3", { "font-size": 12 });
      if (xv) {
        var ax = ap(xv[0], xv[1]);
        svgEl("line", { class: "cm dash thin", x1: sx(xv[0]), y1: sy(xv[1]), x2: sx(ax[0]), y2: sy(ax[1]) }, g);
        svgEl("circle", { cx: sx(xv[0]), cy: sy(xv[1]), r: 4, class: "fm" }, g);
        svgEl("circle", { cx: sx(xv[0]), cy: sy(xv[1]), r: 4, class: "cm" }, g);
        svgEl("circle", { cx: sx(ax[0]), cy: sy(ax[1]), r: 4.5, class: "f1" }, g);
        // x can sit on the tip of Ae₁, whose label is at the lower right: then write "x" at the upper left
        var onTip = Math.hypot(xv[0] - e1[0], xv[1] - e1[1]) < 0.4;
        text(g, sx(xv[0]) + (onTip ? -13 : 6), sy(xv[1]) + (onTip ? -6 : 14), "x", "ts");
        text(g, sx(ax[0]) + 7, sy(ax[1]) - 6, "Ax", "t", { "font-size": 12 });
      }
      svgEl("rect", { x: L0, y: T0, width: S, height: S, class: "cm thin", "stroke-opacity": 0.4 }, svg);
      // panel: the matrix
      var P = 350;
      text(svg, P, 44, "A =", "t");
      svgEl("path", { class: "ax", d: "M" + (P + 40) + ",22 h-5 v38 h5" }, svg);
      svgEl("path", { class: "ax", d: "M" + (P + 150) + ",22 h5 v38 h-5" }, svg);
      text(svg, P + 68, 37, fmt(A[0], 2), "f2 tc", { "font-size": 13 });
      text(svg, P + 122, 37, fmt(A[1], 2), "f3 tc", { "font-size": 13 });
      text(svg, P + 68, 55, fmt(A[2], 2), "f2 tc", { "font-size": 13 });
      text(svg, P + 122, 55, fmt(A[3], 2), "f3 tc", { "font-size": 13 });
      text(svg, P, 80, "columns: Ae₁ (orange), Ae₂ (green)", "ts");
      var y = 108;
      text(svg, P, y, "det A = ad − bc = " + fmt(det, 2), "tb");
      y += 20;
      var area = Math.abs(now) < 1e-9 ? T("squashed flat: no inverse") : now < 0 ? T("areas ×") + fmt(-now, 2) + T(", orientation flipped") : T("areas ×") + fmt(now, 2);
      text(svg, P, y, (t < 1 ? T("so far: ") : "") + area, "ts");
      y += 30;
      if (eig) {
        text(svg, P, y, "trace = a + d = " + fmt(A[0] + A[3], 2), "t");
        y += 22;
        if (!E.real) {
          text(svg, P, y, "λ = " + fmt(E.re, 2) + " ± " + fmt(E.im, 2) + T("i (complex)"), "t");
          text(svg, P, y + 20, "no real eigenvector:", "ts");
          text(svg, P, y + 36, "every direction gets turned", "ts");
        } else if (E.all) {
          text(svg, P, y, "λ = " + short(E.ls[0], 2) + T(" (twice)"), "f3", { "font-size": 13 });
          text(svg, P, y + 20, "every direction is an eigenvector", "ts");
        } else {
          E.ls.forEach(function (l, i) {
            var v = E.vs[Math.min(i, E.vs.length - 1)];
            text(svg, P, y + i * 22, "λ" + (i ? "₂" : "₁") + " = " + fmt(l, 2) + T("  along (") + fmt(v[0], 2) + ", " + fmt(v[1], 2) + ")", "f3", { "font-size": 12 });
          });
          if (E.defective) text(svg, P, y + 44, "only one eigen-direction", "ts");
          text(svg, P, y + (E.defective ? 62 : 46), "λ₁ + λ₂ = trace,  λ₁λ₂ = det", "ts");
        }
      } else {
        text(svg, P, y, "Ae₁ = (" + fmt(A[0], 2) + ", " + fmt(A[2], 2) + ")", "f2", { "font-size": 12 });
        text(svg, P, y + 20, "Ae₂ = (" + fmt(A[1], 2) + ", " + fmt(A[3], 2) + ")", "f3", { "font-size": 12 });
        if (xv) {
          var xa = [A[0] * xv[0] + A[1] * xv[1], A[2] * xv[0] + A[3] * xv[1]]; // the final answer, even mid-move
          text(svg, P, y + 40, "A(" + short(xv[0]) + ", " + short(xv[1]) + ") = (" + short(xa[0], 2) + ", " + short(xa[1], 2) + ")", "t", { "font-size": 12 });
        }
      }
      text(svg, P, Hd - 12, "faint grid: before · blue grid: after", "ts");
      var msg =
        T("The first column of A is where e₁ = (1, 0) lands, the second is where e₂ = (0, 1) lands; every other point follows by linearity, so grid lines stay straight, parallel and evenly spaced. The unit square becomes the shaded parallelogram with signed area det A = ") +
        fmt(det, 2) +
        (Math.abs(det) < 1e-9 ? T(": the plane collapses onto a line (or a point), so A cannot be undone.") : det < 0 ? T(" (negative: the plane is flipped, shown in orange).") : ".");
      if (eig) {
        if (!E.real) msg += T(" With complex eigenvalues no direction keeps its line: A rotates every vector.");
        else if (E.all) msg += T(" A is a multiple of the identity, so every vector is only stretched.");
        else msg += T(" Along the green dashed lines A acts as plain multiplication: Av = λv (the green arrows are A applied to unit eigenvectors).");
      }
      out.textContent = msg;
    }
    draw();
  });

  // =====================================================================
  // derivative: secant vs tangent, difference quotient vs the true derivative
  // =====================================================================
  window.NBWidgets.register("derivative", function (root, c) {
    var F = {
      x2: { name: "x²", f: function (x) { return x * x; }, d: function (x) { return 2 * x; }, dn: "2x", X: [-2.5, 2.5], Y: [-1, 6] },
      x3: { name: "x³ − x", f: function (x) { return x * x * x - x; }, d: function (x) { return 3 * x * x - 1; }, dn: "3x² − 1", X: [-2.2, 2.2], Y: [-3.5, 3.5] },
      sin: { name: "sin x", f: Math.sin, d: Math.cos, dn: "cos x", X: [-3.5, 3.5], Y: [-1.7, 1.7] },
      exp: { name: "eˣ", f: Math.exp, d: Math.exp, dn: "eˣ", X: [-3, 2.3], Y: [-0.6, 7] },
      abs: { name: "|x|", f: Math.abs, d: function (x) { return x > 0 ? 1 : x < 0 ? -1 : NaN; }, dn: "sign(x)", X: [-2.5, 2.5], Y: [-0.8, 2.6] },
    };
    var alias = { "x^2": "x2", "x²": "x2", square: "x2", "x^3-x": "x3", "x3-x": "x3", cubic: "x3", "sin x": "sin", "e^x": "exp", "|x|": "abs" };
    var key = c.f || "x2";
    key = alias[key] || key;
    if (!F[key]) key = "x2";
    var x = c.x === undefined ? 1 : c.x,
      h = c.h === undefined ? 1 : c.h;
    var box = H.controls(root);
    var bt = buttons(box);
    Object.keys(F).forEach(function (k) {
      H.button(bt, "f = " + F[k].name, function () {
        key = k;
        draw();
      });
    });
    var xs = slider(box, {
      label: "point x",
      min: -2,
      max: 2,
      step: 0.01,
      value: x,
      fmt: function (v) {
        return fmt(v, 2);
      },
      oninput: function (v) {
        x = v;
        draw();
      },
    });
    var hFrom = h;
    var hs = motion(box, {
      play: "▶ Shrink h to 0",
      label: "step h",
      min: -1.5,
      max: 1.5,
      step: 0.01,
      value: h,
      ms: 5000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: function (u) {
        if (u === 0) hFrom = Math.abs(h) < 0.05 ? (h < 0 ? -1 : 1) : h;
        return hFrom * Math.pow(0.01 / Math.abs(hFrom), ease(u));
      },
      show: function (v) {
        h = v;
        draw();
      },
    }).input;
    var Wd = 520,
      Hd = 300,
      L0 = 40,
      R0 = 505,
      T0 = 12,
      B0 = 282;
    var svg = H.makeSvg(root, Wd, Hd, "a function with a secant line and its tangent line");
    var out = H.readout(root);
    function fn() {
      return F[key];
    }
    function sx(v) {
      var D = fn().X;
      return L0 + ((v - D[0]) / (D[1] - D[0])) * (R0 - L0);
    }
    function sy(v) {
      var Y = fn().Y;
      return B0 - ((v - Y[0]) / (Y[1] - Y[0])) * (B0 - T0);
    }
    function ux(px) {
      var D = fn().X;
      return D[0] + ((px - L0) / (R0 - L0)) * (D[1] - D[0]);
    }
    draggable(
      svg,
      Wd,
      Hd,
      function (p) {
        var f = fn().f;
        var dp = Math.hypot(p.x - sx(x), p.y - sy(f(x))),
          dq = Math.hypot(p.x - sx(x + h), p.y - sy(f(x + h)));
        if (Math.min(dp, dq) > 30) return null;
        return dp <= dq ? "p" : "q";
      },
      function (id, p) {
        var v = Math.round(ux(p.x) * 100) / 100;
        if (id === "p") setSlider(xs, clamp(v, -2, 2), true);
        else setSlider(hs, clamp(Math.round((v - x) * 100) / 100, -1.5, 1.5), true);
      }
    );
    function line(g, x0, y0, slope, cls) {
      var D = fn().X;
      var xa = D[0] - 1,
        xb = D[1] + 1;
      svgEl("line", { class: cls, x1: sx(xa).toFixed(1), y1: sy(y0 + slope * (xa - x0)).toFixed(1), x2: sx(xb).toFixed(1), y2: sy(y0 + slope * (xb - x0)).toFixed(1) }, g);
    }
    function draw() {
      clear(svg);
      var o = fn(),
        f = o.f;
      var cu = clipRect(svg, L0, T0, R0 - L0, B0 - T0);
      var g = svgEl("g", { "clip-path": cu }, svg);
      // axes and ticks
      svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: R0, y2: sy(0) }, g);
      svgEl("line", { class: "ax", x1: sx(0), y1: T0, x2: sx(0), y2: B0 }, g);
      for (var t = Math.ceil(o.X[0]); t <= o.X[1]; t++) {
        if (t === 0) continue;
        svgEl("line", { class: "ax", x1: sx(t), y1: sy(0) - 3, x2: sx(t), y2: sy(0) + 3 }, g);
        text(g, sx(t), sy(0) + 15, String(t).replace("-", "−"), "ts tc", { "font-size": 10 });
      }
      for (t = Math.ceil(o.Y[0]); t <= o.Y[1]; t++) {
        if (t === 0 || sy(t) < T0 + 8 || sy(t) > B0 - 8) continue;
        svgEl("line", { class: "ax", x1: sx(0) - 3, y1: sy(t), x2: sx(0) + 3, y2: sy(t) }, g);
        text(g, sx(0) - 6, sy(t) + 4, String(t).replace("-", "−"), "ts", { "font-size": 10, "text-anchor": "end" });
      }
      // curve
      var d = "";
      for (var i = 0; i <= 300; i++) {
        var xx = o.X[0] + ((o.X[1] - o.X[0]) * i) / 300;
        var yy = clamp(f(xx), o.Y[0] - 5, o.Y[1] + 5);
        d += (i ? " L" : "M") + sx(xx).toFixed(1) + "," + sy(yy).toFixed(1);
      }
      svgEl("path", { d: d, class: "c1 thick" }, g);
      var fx = f(x),
        fxh = f(x + h);
      var dv = o.d(x);
      var hasD = isFinite(dv);
      var zeroH = Math.abs(h) < 1e-9;
      var q = zeroH ? NaN : (fxh - fx) / h;
      if (hasD) line(g, x, fx, dv, "c3 dash");
      if (!zeroH) {
        line(g, x, fx, q, "c2");
        svgEl("line", { class: "cm dash", x1: sx(x), y1: sy(fx), x2: sx(x + h), y2: sy(fx) }, g);
        svgEl("line", { class: "cm dash", x1: sx(x + h), y1: sy(fx), x2: sx(x + h), y2: sy(fxh) }, g);
        text(g, (sx(x) + sx(x + h)) / 2, sy(fx) + (fxh >= fx ? 15 : -6), "h", "ts tc");
        text(g, sx(x + h) + (h > 0 ? 5 : -5), (sy(fx) + sy(fxh)) / 2 + 4, "Δf", "ts", { "text-anchor": h > 0 ? "start" : "end" });
        svgEl("circle", { cx: sx(x + h), cy: sy(fxh), r: 6, class: "f2" }, g);
      }
      svgEl("circle", { cx: sx(x), cy: sy(fx), r: 6.5, class: "f1" }, g);
      // legend
      svgEl("rect", { x: L0 + 2, y: T0 + 2, width: 190, height: 58, rx: 4, class: "fb", "fill-opacity": 0.85 }, svg);
      text(svg, L0 + 6, T0 + 16, "f(x) = " + o.name, "f1", { "font-size": 13, "font-weight": 700 });
      text(svg, L0 + 6, T0 + 34, zeroH ? "secant: needs h ≠ 0" : T("secant, slope ") + fmt(q, 3), "f2", { "font-size": 12 });
      text(svg, L0 + 6, T0 + 52, hasD ? T("tangent, slope ") + fmt(dv, 3) : "tangent: none at this x", "f3", { "font-size": 12 });
      text(svg, R0 - 4, B0 - 6, "drag the blue or orange point", "ts", { "text-anchor": "end" });
      // readout
      var msg;
      var xs2 = fmt(x, 2),
        hs2 = fmt(h, 2);
      if (zeroH) {
        msg = T("h = 0 gives [f(x + 0) − f(x)] / 0 = 0/0, which is meaningless. The derivative is the limit of the quotient as h → 0, never its value at h = 0: move h a little away from 0 on either side.");
      } else {
        msg = T("Difference quotient [f(") + xs2 + " + " + hs2 + ") − f(" + xs2 + ")] / " + hs2 + " = (" + fmt(fxh, 4) + " − " + fmt(fx, 4) + ") / " + hs2 + " = " + fmt(q, 3) + ". ";
        if (hasD) {
          msg += T("True derivative f′(") + xs2 + ") = " + o.dn + " = " + fmt(dv, 3) + T(", gap ") + fmt(q - dv, 3) + ". ";
          if (key === "x2") msg += T("For x² the quotient is exactly 2x + h, so the gap is exactly h: shrink h and the orange secant turns into the green tangent.");
          else if (key === "abs" && x * (x + h) < 0) msg += T("The secant jumps across the kink at 0, so it is far off until h is smaller than |x|.");
          else msg += T("Shrink h toward 0 (from either side) and the orange secant turns into the green tangent; the gap shrinks roughly in proportion to h.");
        } else {
          msg += T("At x = 0 the quotient of |x| is |h|/h: +1 for every h > 0 and −1 for every h < 0. The right and left limits disagree, so |x| has no derivative at 0 (a kink). Frameworks just pick a value there (a subgradient, usually 0), as for ReLU.");
        }
      }
      out.textContent = msg;
    }
    draw();
  });

  // =====================================================================
  // bayes: base rates with 1,000 people as squares
  // =====================================================================
  window.NBWidgets.register("bayes", function (root, c) {
    var prior = c.prior === undefined ? 0.01 : c.prior,
      sens = c.sens === undefined ? 0.99 : c.sens,
      spec = c.spec === undefined ? 0.95 : c.spec,
      per = c.per || 1000,
      t = c.play ? 0 : 2;
    function pf(v) {
      if (v === 0) return "0%";
      if (v < 0.001) return (100 * v).toPrecision(2) + "%";
      return (100 * v).toFixed(v < 0.1 ? 2 : 1).replace(/\.?0+%?$/, "") + "%";
    }
    var box = H.controls(root);
    if (c.play)
      motion(box, {
        play: "▶ Test all 1,000 people",
        label: "progress (1 = the sick tested, 2 = everyone tested)",
        max: 2,
        step: 0.01,
        value: 0,
        ms: 5000,
        fmt: function (v) {
          return fmt(v, 2);
        },
        path: stages(2),
        show: function (v) {
          t = v;
          draw();
        },
      });
    slider(box, { label: "prior P(D)", min: 0.001, max: 0.5, step: 0.001, value: prior, fmt: pf, oninput: function (v) { prior = v; draw(); } });
    slider(box, { label: "sensitivity P(+ ∣ D)", min: 0.5, max: 1, step: 0.001, value: sens, fmt: pf, oninput: function (v) { sens = v; draw(); } });
    slider(box, { label: "specificity P(− ∣ ¬D)", min: 0.5, max: 1, step: 0.001, value: spec, fmt: pf, oninput: function (v) { spec = v; draw(); } });
    var Wd = 560,
      Hd = 300;
    var svg = H.makeSvg(root, Wd, Hd, "1000 people split into true and false positives and negatives");
    var out = H.readout(root);
    function cnt(v) {
      if (v === 0) return "0";
      if (v < 0.1) return v.toPrecision(2);
      var s = v.toFixed(1).replace(/\.0$/, "");
      return s.replace(/^(\d+)(\d{3})/, "$1,$2").replace(/^(\d+)(\d{3}),/, "$1,$2,");
    }
    function draw() {
      clear(svg);
      var N = 1000;
      var sick = Math.round(N * prior);
      var tp = Math.round(N * prior * sens);
      var fn = sick - tp;
      var fp = Math.round(N * (1 - prior) * (1 - spec));
      var tn = N - sick - fp;
      var cols = 40,
        rows = 25,
        cs = 8,
        X0 = 10,
        Y0 = 30;
      text(svg, X0, 18, "1,000 people, one square each (expected counts, rounded)", "ts");
      var done = t > 1.995;
      if (!done) {
        // people not tested yet: the sick keep an open square, the healthy a grey one
        tp = Math.round(tp * clamp(t, 0, 1));
        fn = sick - tp;
        fp = Math.round(fp * clamp(t - 1, 0, 1));
        tn = N - sick - fp;
      }
      var kinds = [];
      var i;
      for (i = 0; i < tp; i++) kinds.push(0);
      for (i = 0; i < fn; i++) kinds.push(1);
      for (i = 0; i < fp; i++) kinds.push(2);
      for (i = 0; i < tn; i++) kinds.push(3);
      var g = svgEl("g", {}, svg);
      kinds.forEach(function (k, j) {
        var col = Math.floor(j / rows),
          row = j % rows;
        var at = { x: X0 + col * cs, y: Y0 + row * cs, width: cs - 1.5, height: cs - 1.5, rx: 1 };
        if (k === 0) at["class"] = "f2";
        else if (k === 2) at["class"] = "f1";
        else if (k === 1) {
          at["class"] = "c2 thin";
          at.x += 0.5;
          at.y += 0.5;
          at.width -= 1;
          at.height -= 1;
        } else at["class"] = "fm";
        svgEl("rect", at, g);
      });
      // legend
      var ly = Y0 + rows * cs + 22;
      var leg = !done
        ? [
            ["c2 thin", T("sick: ") + sick],
            ["fm", T("healthy: ") + (N - sick)],
            ["f2", T("sick, test +: ") + tp],
            ["f1", T("healthy, test +: ") + fp],
          ]
        : [
        ["f2", T("sick, test +: ") + tp + T(" (true +)")],
        ["c2 thin", T("sick, test −: ") + fn + T(" (missed)")],
        ["f1", T("healthy, test +: ") + fp + T(" (false +)")],
        ["fm", T("healthy, test −: ") + tn],
      ];
      leg.forEach(function (l, j) {
        var lx = X0 + (j % 2) * 170,
          yy = ly + Math.floor(j / 2) * 20;
        svgEl("rect", { x: lx, y: yy - 9, width: 9, height: 9, rx: 1, class: l[0] }, svg);
        text(svg, lx + 14, yy, l[1], "ts", { "font-size": 10.5 });
      });
      if (!done) {
        text(svg, 360, 60, "Who tests positive?", "tb");
        text(svg, 360, 86, T("orange, sick: ") + tp, "f2", { "font-size": 14, "font-weight": 700 });
        text(svg, 360, 110, T("blue, healthy: ") + fp, "f1", { "font-size": 14, "font-weight": 700 });
        out.textContent = T("First the sick people take the test, then the healthy ones. At the end, look only at the coloured squares: which colour wins?");
        return;
      }
      // exact probabilities
      var pTP = prior * sens,
        pFP = (1 - prior) * (1 - spec),
        pFN = prior * (1 - sens),
        pTN = (1 - prior) * spec;
      var post = pTP / (pTP + pFP),
        postNeg = pFN + pTN > 0 ? pFN / (pFN + pTN) : 0;
      var P = 360,
        BW = 185;
      function bar(y, title, aP, bP, aCls, bCls, aLab, bLab, res) {
        text(svg, P, y, title, "tb", { "font-size": 12 });
        var tot = aP + bP;
        var wa = tot > 0 ? (BW * aP) / tot : 0;
        svgEl("rect", { x: P, y: y + 8, width: BW, height: 22, class: "fm", rx: 2 }, svg);
        if (wa > 0) svgEl("rect", { x: P, y: y + 8, width: Math.max(wa, 1.5), height: 22, class: aCls, rx: 2 }, svg);
        if (bCls) svgEl("rect", { x: P + wa, y: y + 8, width: BW - wa, height: 22, class: bCls, rx: 2 }, svg);
        text(svg, P, y + 46, aLab, "ts", { "font-size": 10.5 });
        text(svg, P + BW, y + 46, bLab, "ts", { "font-size": 10.5, "text-anchor": "end" });
        text(svg, P, y + 68, res, "t", { "font-size": 13 });
      }
      var M = per,
        perS = cnt(M);
      bar(40, T("tested +  (") + cnt(M * (pTP + pFP)) + T(" per ") + perS + ")", pTP, pFP, "f2", "f1", T("sick ") + cnt(M * pTP), T("healthy ") + cnt(M * pFP), "P(D ∣ +) = " + pf(post));
      bar(150, T("tested −  (") + cnt(M * (pFN + pTN)) + T(" per ") + perS + ")", pFN, pTN, "f2", null, T("sick ") + cnt(M * pFN), T("healthy ") + cnt(M * pTN), "P(D ∣ −) = " + pf(postNeg));
      N = M;
      out.textContent =
        T("Per ") + perS + T(" people: ") +
        cnt(N * prior) +
        T(" are sick and ") +
        cnt(N * pTP) +
        T(" of them test positive; ") +
        cnt(N * (1 - prior)) +
        T(" are healthy and ") +
        cnt(N * pFP) +
        T(" of them test positive anyway. So P(D ∣ +) = ") +
        cnt(N * pTP) +
        " / (" +
        cnt(N * pTP) +
        " + " +
        cnt(N * pFP) +
        ") = " +
        pf(post) +
        T(" and P(D ∣ −) = ") +
        pf(postNeg) +
        "." +
        (post < 0.5 ? T(" A positive result is still more likely a false alarm: the healthy are so numerous that their few errors outnumber the true positives. Raise the prior or the specificity and watch the posterior jump.") : T(" Here a positive result is more likely real."));
    }
    draw();
  });

  // =====================================================================
  // likelihood: coin flips, likelihood over θ, MLE; optional Beta prior, posterior, MAP
  // =====================================================================
  window.NBWidgets.register("likelihood", function (root, c) {
    var n = c.n === undefined ? 10 : c.n,
      k = c.k === undefined ? 7 : c.k,
      usePrior = !!c.prior,
      al = c.alpha === undefined ? 2 : c.alpha,
      be = c.beta === undefined ? 2 : c.beta,
      useLog = !!c.log,
      th = c.play ? 0 : 1;
    k = Math.min(k, n);
    var box = H.controls(root);
    var ks;
    if (c.play)
      motion(box, {
        play: "▶ Try every θ",
        label: "candidate θ",
        max: 1,
        step: 0.005,
        value: 0,
        ms: 6000,
        fmt: function (v) {
          return fmt(v, 2);
        },
        path: function (u) {
          return u;
        },
        show: function (v) {
          th = v;
          draw();
        },
      });
    slider(box, {
      label: "flips n",
      min: 1,
      max: 100,
      step: 1,
      value: n,
      oninput: function (v) {
        n = v;
        ks.max = n;
        if (k > n) k = n;
        setSlider(ks, k, false);
        draw();
      },
    });
    ks = slider(box, {
      label: "heads k",
      min: 0,
      max: n,
      step: 1,
      value: k,
      oninput: function (v) {
        k = Math.min(v, n);
        draw();
      },
    });
    H.toggle(box, "log-likelihood", useLog, function (v) {
      useLog = v;
      draw();
    });
    H.toggle(box, "add a Beta(α, β) prior → posterior and MAP", usePrior, function (v) {
      usePrior = v;
      pbox.style.display = v ? "" : "none";
      draw();
    });
    var pbox = htmlEl("div", { class: "nbw-controls" }, root);
    pbox.style.display = usePrior ? "" : "none";
    slider(pbox, { label: "prior α (pseudo-heads + 1)", min: 1, max: 20, step: 0.5, value: al, oninput: function (v) { al = v; draw(); } });
    slider(pbox, { label: "prior β (pseudo-tails + 1)", min: 1, max: 20, step: 0.5, value: be, oninput: function (v) { be = v; draw(); } });
    var Wd = 520,
      Hd = 292,
      L0 = 52,
      R0 = 500,
      T0 = 58,
      B0 = 245,
      LOGMIN = -12;
    var svg = H.makeSvg(root, Wd, Hd, "likelihood of the heads probability theta");
    var out = H.readout(root);
    function xl(a, t) {
      // a·log t with 0·log 0 = 0
      return a === 0 ? 0 : t <= 0 ? -Infinity : a * Math.log(t);
    }
    function logBetaShape(a, b, t) {
      return xl(a, t) + xl(b, 1 - t);
    }
    function sx(t) {
      return L0 + t * (R0 - L0);
    }
    function sy(v) {
      // v is either relative likelihood in [0,1] or log of it in [LOGMIN, 0]
      if (useLog) return B0 - ((Math.max(v, LOGMIN) - LOGMIN) / -LOGMIN) * (B0 - T0);
      return B0 - v * (B0 - T0);
    }
    function curve(g, a, b, mode, cls, upto) {
      // shape θ^a (1−θ)^b, normalised so the maximum (at mode) is 1
      var top = logBetaShape(a, b, mode);
      var d = "";
      for (var i = 0; i <= 400 * (upto === undefined ? 1 : upto); i++) {
        var t = i / 400;
        var lv = logBetaShape(a, b, t) - top;
        var v = useLog ? lv : Math.exp(lv);
        if (!isFinite(v)) v = useLog ? LOGMIN : 0;
        d += (i ? " L" : "M") + sx(t).toFixed(1) + "," + sy(v).toFixed(1);
      }
      svgEl("path", { d: d, class: cls }, g);
    }
    function marker(g, t, cls, lab, y, tcls) {
      svgEl("line", { class: cls + " dash", x1: sx(t), y1: y + 4, x2: sx(t), y2: B0 }, g);
      var right = t < 0.75;
      text(g, sx(t) + (right ? 5 : -5), y, lab, tcls, { "font-size": 12, "font-weight": 700, "text-anchor": right ? "start" : "end" });
    }
    function draw() {
      clear(svg);
      var g = svgEl("g", {}, svg);
      svgEl("line", { class: "ax", x1: L0, y1: B0, x2: R0, y2: B0 }, g);
      svgEl("line", { class: "ax", x1: L0, y1: T0 - 6, x2: L0, y2: B0 }, g);
      [0, 0.25, 0.5, 0.75, 1].forEach(function (t) {
        svgEl("line", { class: "ax", x1: sx(t), y1: B0, x2: sx(t), y2: B0 + 4 }, g);
        text(g, sx(t), B0 + 17, String(t), "ts tc");
      });
      text(g, (L0 + R0) / 2, B0 + 36, "θ = probability of heads", "ts tc");
      var ticks = useLog ? [0, -4, -8, -12] : [0, 0.5, 1];
      ticks.forEach(function (v) {
        svgEl("line", { class: "grid", x1: L0, y1: sy(v), x2: R0, y2: sy(v) }, g);
        text(g, L0 - 6, sy(v) + 4, String(v).replace("-", "−"), "ts", { "text-anchor": "end" });
      });
      var yl = (T0 + B0) / 2;
      text(g, 14, yl, useLog ? "log L(θ) − log L(θ̂)" : "L(θ) / L(θ̂)", "ts tc", { transform: "rotate(-90 14 " + yl + ")" });
      var mle = k / n;
      var a2 = k + al,
        b2 = n - k + be;
      var map = (a2 - 1) / (a2 + b2 - 2);
      var pmode = al + be > 2 ? (al - 1) / (al + be - 2) : 0.5;
      var trying = th < 0.9975;
      if (usePrior) curve(g, al - 1, be - 1, pmode, "c3 dash");
      curve(g, k, n - k, mle, "c1 thick", th);
      if (usePrior) curve(g, a2 - 1, b2 - 1, map, "c2 thick");
      if (trying) {
        var lt = logBetaShape(k, n - k, th),
          rel = lt - logBetaShape(k, n - k, mle);
        var yv = sy(useLog ? rel : Math.exp(rel));
        svgEl("line", { class: "c2 dash", x1: sx(th), y1: B0, x2: sx(th), y2: yv }, g);
        svgEl("circle", { cx: sx(th), cy: yv, r: 6, class: "f2" }, g);
      } else marker(g, mle, "c1", "MLE " + fmt(mle, 3), T0 - 8, "f1");
      if (usePrior) marker(g, map, "c2", "MAP " + fmt(map, 3), T0 - 24, "f2");
      // legend
      var items = [["c1 thick", T("likelihood")]];
      if (usePrior) items.push(["c3 dash", T("prior Beta(") + short(al, 1) + ", " + short(be, 1) + ")"], ["c2 thick", T("posterior Beta(") + short(a2, 1) + ", " + short(b2, 1) + ")"]);
      var lx = L0;
      items.forEach(function (l) {
        svgEl("line", { class: l[0], x1: lx, y1: 10, x2: lx + 20, y2: 10 }, svg);
        text(svg, lx + 26, 14, l[1], "ts");
        lx += 26 + 7 * l[1].length + 18;
      });
      var ll = xl(k, mle) + xl(n - k, 1 - mle),
        lh = xl(n, 0.5);
      var Lm = Math.exp(ll),
        Lh = Math.exp(lh);
      var msg = k + T(" heads in ") + n + T(" flips: L(θ) = θ") + sup(k) + "(1 − θ)" + sup(n - k) + ". MLE θ̂ = k/n = " + k + "/" + n + " = " + fmt(mle, 3) + T(", with L(θ̂) = ") + sci(Lm) + T(" vs L(0.5) = ") + sci(Lh);
      msg += Lm > 0 && Lh > 0 ? T(" (log-likelihoods ") + fmt(ll, 2) + T(" vs ") + fmt(lh, 2) + ")." : ".";
      if (usePrior) {
        msg +=
          T(" Prior Beta(") + short(al, 1) + ", " + short(be, 1) + T(") × likelihood = posterior Beta(k + α, n − k + β) = Beta(") + short(a2, 1) + ", " + short(b2, 1) + "). MAP = (k + α − 1)/(n + α + β − 2) = " + short(a2 - 1, 1) + "/" + short(a2 + b2 - 2, 1) + " = " + fmt(map, 3) +
          T(": the prior acts like ") + short(al - 1, 1) + T(al === 2 ? " extra head" : " extra heads") + T(" and ") + short(be - 1, 1) + T(be === 2 ? " extra tail" : " extra tails") + T(". Raise n with the same fraction of heads and MAP moves onto the MLE.");
      } else {
        msg += T(" Increase n with the same fraction of heads and the curve narrows: more data pin θ down.");
      }
      if (trying) msg = T("Suppose the coin lands heads with probability θ = ") + fmt(th, 2) + T(". Then these exact flips (") + k + T(" heads, ") + (n - k) + T(" tails) have probability ") + sci(Math.exp(logBetaShape(k, n - k, th))) + ".";
      out.textContent = msg;
    }
    draw();
  });

  // =====================================================================
  // divergence: two discrete distributions, entropy, cross-entropy, KL both ways
  // =====================================================================
  window.NBWidgets.register("divergence", function (root, c) {
    var labels = (c.labels || ["A", "B", "C"]).slice(0, 5);
    var K = Math.max(2, labels.length);
    while (labels.length < K) labels.push(String.fromCharCode(65 + labels.length));
    function norm(v) {
      var s = 0;
      for (var i = 0; i < K; i++) s += Math.max(0, v[i] || 0);
      return labels.map(function (_, i) {
        return s > 0 ? Math.max(0, v[i] || 0) / s : 1 / K;
      });
    }
    var p0 = norm(c.p || [0.5, 0.25, 0.25]),
      q0 = norm(c.q || [0.25, 0.25, 0.5]);
    var p = p0.slice(),
      q = q0.slice();
    var nats = c.unit === "nats";
    var lg = function (v) {
      return nats ? Math.log(v) : Math.log(v) / Math.LN2;
    };
    var unit = function () {
      return T(nats ? " nats" : " bits").slice(1); // keys with a space: "bits" alone is a slider label elsewhere
    };
    var box = H.controls(root);
    var qFrom = q.slice();
    var mo = c.play
      ? motion(box, {
          play: "▶ Move q onto p",
          label: "how far q has moved (1 = q equals p)",
          max: 1,
          step: 0.01,
          value: 0,
          ms: 5000,
          fmt: function (v) {
            return fmt(v, 2);
          },
          path: ease,
          show: function (v) {
            q = p.map(function (pi, i) {
              return qFrom[i] + v * (pi - qFrom[i]);
            });
            syncSliders();
            draw();
          },
        })
      : null;
    function held() {
      qFrom = q.slice();
      if (mo) setSlider(mo.input, 0, false);
    }
    var sl = { p: [], q: [] };
    function setValue(which, i, v) {
      var d = which === "p" ? p : q;
      v = clamp(v, 0, 1);
      var rest = 0,
        j;
      for (j = 0; j < K; j++) if (j !== i) rest += d[j];
      for (j = 0; j < K; j++) {
        if (j === i) continue;
        d[j] = rest > 1e-12 ? (d[j] * (1 - v)) / rest : (1 - v) / (K - 1);
      }
      d[i] = v;
      held();
      syncSliders();
      draw();
    }
    ["p", "q"].forEach(function (w) {
      labels.forEach(function (lab, i) {
        sl[w].push(
          slider(box, {
            label: w + "(" + lab + ")",
            min: 0,
            max: 1,
            step: 0.01,
            value: (w === "p" ? p : q)[i],
            fmt: function (v) {
              return v.toFixed(2);
            },
            oninput: function (v) {
              setValue(w, i, v);
            },
          })
        );
      });
    });
    function syncSliders() {
      labels.forEach(function (_, i) {
        setSlider(sl.p[i], p[i].toFixed(2), false);
        setSlider(sl.q[i], q[i].toFixed(2), false);
      });
    }
    var bt = buttons(box);
    H.button(bt, "Reset", function () {
      p = p0.slice();
      q = q0.slice();
      held();
      syncSliders();
      draw();
    });
    H.button(bt, "q = p", function () {
      q = p.slice();
      held();
      syncSliders();
      draw();
    });
    H.button(bt, "q uniform", function () {
      q = labels.map(function () {
        return 1 / K;
      });
      held();
      syncSliders();
      draw();
    });
    H.button(bt, "swap p and q", function () {
      var t = p;
      p = q;
      q = t;
      held();
      syncSliders();
      draw();
    });
    H.toggle(box, "use nats (natural log) instead of bits", nats, function (v) {
      nats = v;
      draw();
    });
    var Wd = 560,
      Hd = 290,
      L0 = 34,
      R0 = 350,
      T0 = 34,
      B0 = 214;
    var gw = (R0 - L0) / K,
      bw = Math.min(34, gw * 0.32);
    function sy(v) {
      return B0 - v * (B0 - T0);
    }
    function barX(w, i) {
      return L0 + i * gw + gw / 2 + (w === "p" ? -bw - 2 : 2);
    }
    var svg = H.makeSvg(root, Wd, Hd, "two distributions p and q with entropy, cross-entropy and KL divergence");
    var out = H.readout(root);
    draggable(
      svg,
      Wd,
      Hd,
      function (pt) {
        if (pt.x < L0 || pt.x > R0 || pt.y < T0 - 20 || pt.y > B0 + 8) return null;
        var i = clamp(Math.floor((pt.x - L0) / gw), 0, K - 1);
        var mid = L0 + i * gw + gw / 2;
        return (pt.x < mid ? "p" : "q") + i;
      },
      function (id, pt) {
        var w = id.charAt(0),
          i = parseInt(id.slice(1), 10);
        var v = Math.round(clamp((B0 - pt.y) / (B0 - T0), 0, 1) * 100) / 100;
        setValue(w, i, v);
      }
    );
    function H1(d) {
      var s = 0;
      d.forEach(function (v) {
        if (v > 0) s -= v * lg(v);
      });
      return s;
    }
    function CE(a, b) {
      var s = 0;
      for (var i = 0; i < K; i++) {
        if (a[i] <= 0) continue;
        if (b[i] <= 0) return Infinity;
        s -= a[i] * lg(b[i]);
      }
      return s;
    }
    function draw() {
      clear(svg);
      var g = svgEl("g", {}, svg);
      [0, 0.25, 0.5, 0.75, 1].forEach(function (v) {
        svgEl("line", { class: "grid", x1: L0, y1: sy(v), x2: R0, y2: sy(v) }, g);
        text(g, L0 - 5, sy(v) + 4, String(v), "ts", { "text-anchor": "end", "font-size": 10 });
      });
      svgEl("line", { class: "ax", x1: L0, y1: B0, x2: R0, y2: B0 }, g);
      svgEl("rect", { x: L0, y: 8, width: 10, height: 10, class: "f1" }, g);
      text(g, L0 + 14, 17, "p (true)", "ts");
      svgEl("rect", { x: L0 + 80, y: 8, width: 10, height: 10, class: "f2" }, g);
      text(g, L0 + 94, 17, "q (model)", "ts");
      text(g, R0, 17, "drag the bar tops", "ts", { "text-anchor": "end" });
      labels.forEach(function (lab, i) {
        ["p", "q"].forEach(function (w) {
          var v = (w === "p" ? p : q)[i];
          var x = barX(w, i);
          svgEl("rect", { x: x, y: sy(v), width: bw, height: Math.max(0, B0 - sy(v)), class: w === "p" ? "f1" : "f2", rx: 2 }, g);
          svgEl("line", { class: (w === "p" ? "c1" : "c2") + " thick", x1: x - 2, y1: sy(v), x2: x + bw + 2, y2: sy(v) }, g);
          text(g, x + bw / 2, sy(v) - 5, v.toFixed(2), "ts tc", { "font-size": 10 });
        });
        var cx = L0 + i * gw + gw / 2;
        text(g, cx, B0 + 16, lab, "t tc");
        var term = p[i] <= 0 ? 0 : q[i] <= 0 ? Infinity : p[i] * lg(p[i] / q[i]);
        text(g, cx, B0 + 34, (term > 0 ? "+" : "") + fmt(term, 3), "ts tc", { "font-size": 10.5 });
      });
      text(g, L0, B0 + 54, "below each outcome: its term p·log(p/q) in KL(p ‖ q)", "ts", { "font-size": 10.5 });
      var hp = H1(p),
        hq = H1(q),
        hpq = CE(p, q),
        hqp = CE(q, p);
      var klpq = isFinite(hpq) ? Math.max(0, hpq - hp) : Infinity,
        klqp = isFinite(hqp) ? Math.max(0, hqp - hq) : Infinity;
      var P = 372;
      var rows = [
        ["H(p) = " + fmt(hp, 3), "t"],
        ["H(q) = " + fmt(hq, 3), "t"],
        ["H(p, q) = " + fmt(hpq, 3), "t"],
        ["KL(p ‖ q) = " + fmt(klpq, 3), "tb"],
        ["KL(q ‖ p) = " + fmt(klqp, 3), "tb"],
      ];
      text(svg, P, 40, T("in ") + unit(), "ts");
      rows.forEach(function (r, j) {
        text(svg, P, 66 + j * 26, r[0], r[1]);
      });
      text(svg, P, 66 + 5 * 26, "H(p, q) = H(p) + KL(p ‖ q)", "ts");
      var maxH = lg(K);
      text(svg, P, 66 + 5 * 26 + 18, T("max entropy log ") + K + " = " + fmt(maxH, 3), "ts");
      var msg = "H(p, q) = −Σ p log q = " + fmt(hpq, 3) + " " + unit() + T(" is never below H(p) = ") + fmt(hp, 3) + T("; the excess is KL(p ‖ q) = ") + fmt(klpq, 3) + ". ";
      if (!isFinite(klpq)) msg += T("q gives probability 0 to an outcome that p can produce, so KL(p ‖ q) is infinite: a model must never call a possible outcome impossible. ");
      var same = true;
      for (var i = 0; i < K; i++) if (Math.abs(p[i] - q[i]) > 1e-9) same = false;
      if (same) msg += T("Here q = p, so both KLs are 0.");
      else if (isFinite(klpq) && isFinite(klqp) && Math.abs(klpq - klqp) < 5e-4) msg += T("The other direction, KL(q ‖ p), happens to be equal here; drag any bar and the two separate: KL is not symmetric in general, so it is not a true distance.");
      else msg += T("The other direction, KL(q ‖ p) = ") + fmt(klqp, 3) + T(", is a different number: KL is not symmetric, so it is not a true distance.");
      out.textContent = msg;
    }
    draw();
  });

  // A Play button and a progress slider that share one value, from 0 to o.max. Moving the slider stops the motion.
  // o: play (button label), label, max, step, value, fmt, ms, path(u) -> value for u from 0 to 1, show(value)
  function motion(box, o) {
    var run = 0;
    var bt = buttons(box);
    H.button(bt, o.play, play);
    var input = slider(box, {
      label: o.label,
      min: o.min || 0,
      max: o.max,
      step: o.step,
      value: o.value,
      fmt: o.fmt,
      oninput: seek,
    });
    function show(v) {
      setSlider(input, v, false);
      o.show(v);
    }
    function seek(v) {
      run++;
      show(v);
    }
    function play() {
      if (!window.requestAnimationFrame) return seek(o.path(1));
      var id = ++run,
        t0 = null;
      show(o.path(0));
      function step(now) {
        if (id !== run) return;
        if (t0 === null) t0 = now;
        var u = clamp((now - t0) / o.ms, 0, 1);
        show(o.path(u));
        if (u < 1) window.requestAnimationFrame(step);
      }
      window.requestAnimationFrame(step);
    }
    return { seek: seek, play: play, buttons: bt, input: input };
  }
  function ease(u) {
    return u * u * (3 - 2 * u);
  }
  // n stages one after another, each eased, with a short rest after each: 0 -> n
  function stages(n) {
    return function (u) {
      var x = u * n,
        k = Math.min(Math.floor(x), n - 1);
      return k + ease(clamp((x - k) / 0.8, 0, 1));
    };
  }

  // =====================================================================
  // svd: the unit circle rotated by Vᵀ, stretched by Σ, rotated by U
  // =====================================================================
  window.NBWidgets.register("svd", function (root, c) {
    var m = c.m || [
      [3, 0],
      [4, 5],
    ];
    var A, th, ph, s1, s2, R;
    var t = 0;
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Play: rotate, stretch, rotate",
      label: "progress (0 = circle, 3 = A applied)",
      max: 3,
      step: 0.01,
      value: 0,
      ms: 6000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: stages(3),
      show: function (v) {
        t = v;
        draw();
      },
    });
    [
      ["start", [m[0][0], m[0][1], m[1][0], m[1][1]]],
      ["shear", [1, 1, 0, 1]],
      ["rank 1", [2, 1, 4, 2]],
    ].forEach(function (p) {
      H.button(mo.buttons, p[0], function () {
        set(p[1]);
        mo.seek(0);
      });
    });
    // A = Rot(ph) · diag(s1, s2) · Rot(th), with s1 ≥ |s2| (s2 < 0 only when A flips the plane)
    function set(a) {
      A = a;
      var E = (a[0] + a[3]) / 2,
        F = (a[0] - a[3]) / 2,
        G = (a[2] + a[1]) / 2,
        K = (a[2] - a[1]) / 2;
      var q = Math.hypot(E, K),
        r = Math.hypot(F, G);
      s1 = q + r;
      s2 = q - r;
      if (Math.abs(s2) < 1e-9) s2 = 0;
      var a1 = Math.atan2(G, F),
        a2 = Math.atan2(K, E);
      ph = (a2 + a1) / 2;
      th = (a2 - a1) / 2;
      R = Math.max(1.7, s1 * 1.12);
    }
    var Wd = 620,
      S = 360,
      L0 = 10,
      T0 = 10;
    var svg = H.makeSvg(root, Wd, S + 20, "the unit circle turning into an ellipse in three steps: rotate, stretch, rotate");
    var out = H.readout(root);
    function sx(x) {
      return L0 + ((x + R) / (2 * R)) * S;
    }
    function sy(y) {
      return T0 + ((R - y) / (2 * R)) * S;
    }
    function draw() {
      clear(svg);
      var g = svgEl("g", { "clip-path": clipRect(svg, L0, T0, S, S) }, svg);
      for (var k = -Math.floor(R); k <= R; k++) {
        svgEl("line", { class: "grid", x1: sx(k), y1: T0, x2: sx(k), y2: T0 + S }, g);
        svgEl("line", { class: "grid", x1: L0, y1: sy(k), x2: L0 + S, y2: sy(k) }, g);
      }
      svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: L0 + S, y2: sy(0), "stroke-opacity": 0.35 }, g);
      svgEl("line", { class: "ax", x1: sx(0), y1: T0, x2: sx(0), y2: T0 + S, "stroke-opacity": 0.35 }, g);
      var a = clamp(t, 0, 1) * th,
        b = clamp(t - 1, 0, 1),
        d = clamp(t - 2, 0, 1) * ph;
      var k1 = 1 + b * (s1 - 1),
        k2 = 1 + b * (s2 - 1);
      function at(x, y) {
        var x1 = k1 * (Math.cos(a) * x - Math.sin(a) * y),
          y1 = k2 * (Math.sin(a) * x + Math.cos(a) * y);
        return [Math.cos(d) * x1 - Math.sin(d) * y1, Math.sin(d) * x1 + Math.cos(d) * y1];
      }
      var pts = [],
        i,
        q;
      for (i = 0; i <= 120; i++) {
        q = at(Math.cos((i * Math.PI) / 60), Math.sin((i * Math.PI) / 60));
        pts.push(sx(q[0]).toFixed(1) + "," + sy(q[1]).toFixed(1));
      }
      svgEl("circle", { class: "cm thin dash", cx: sx(0), cy: sy(0), r: S / (2 * R) }, g);
      svgEl("polygon", { class: "f1", "fill-opacity": 0.12, points: pts.join(" ") }, g);
      svgEl("polygon", { class: "c1 thick", points: pts.join(" ") }, g);
      // dots glued to the circle, so that a turn can be seen
      for (i = 0; i < 12; i++) {
        q = at(Math.cos((i * Math.PI) / 6), Math.sin((i * Math.PI) / 6));
        svgEl("circle", { class: "f1", cx: sx(q[0]).toFixed(1), cy: sy(q[1]).toFixed(1), r: 2.4 }, g);
      }
      var p1 = at(Math.cos(th), -Math.sin(th)),
        p2 = at(Math.sin(th), Math.cos(th));
      arrow(g, sx(0), sy(0), sx(p1[0]), sy(p1[1]), "c2 thick", "f2", 10);
      arrow(g, sx(0), sy(0), sx(p2[0]), sy(p2[1]), "c3 thick", "f3", 10);
      function name(p, str, cls) {
        var n = Math.hypot(p[0], p[1]);
        if (n < 0.05) return;
        var off = 15;
        text(g, sx(p[0]) + (p[0] / n) * off, sy(p[1]) - (p[1] / n) * off + 4, str, cls + " tc", { "font-size": 13, "font-weight": 700 });
      }
      var end = t > 2.995;
      name(p1, t < 0.005 ? "v₁" : end ? "σ₁u₁" : "", "f2");
      name(p2, t < 0.005 ? "v₂" : end ? "σ₂u₂" : "", "f3");
      svgEl("rect", { x: L0, y: T0, width: S, height: S, class: "cm thin", "stroke-opacity": 0.4 }, svg);
      // side panel
      var P = L0 + S + 24;
      text(svg, P, 40, "A =", "t");
      svgEl("path", { class: "ax", d: "M" + (P + 38) + ",18 h-5 v38 h5" }, svg);
      svgEl("path", { class: "ax", d: "M" + (P + 108) + ",18 h5 v38 h-5" }, svg);
      text(svg, P + 56, 33, short(A[0], 2), "t tc");
      text(svg, P + 92, 33, short(A[1], 2), "t tc");
      text(svg, P + 56, 51, short(A[2], 2), "t tc");
      text(svg, P + 92, 51, short(A[3], 2), "t tc");
      var now = t < 0.005 || end ? 0 : t <= 1 ? 1 : t <= 2 ? 2 : 3;
      [
        ["1. Vᵀ: rotate", "v₁, v₂ turn onto the axes"],
        ["2. Σ: stretch", "each axis by its own σ"],
        ["3. U: rotate", "into the final position"],
      ].forEach(function (r, i) {
        var y = 96 + i * 52,
          on = now === i + 1;
        if (on) svgEl("rect", { x: P - 8, y: y - 18, width: 206, height: 44, rx: 6, class: "f1", "fill-opacity": 0.12 }, svg);
        text(svg, P, y, r[0], on ? "tb" : "t");
        text(svg, P, y + 17, r[1], "ts");
      });
      text(svg, P, 268, "σ₁ = " + fmt(s1, 2), "f2", { "font-size": 14, "font-weight": 700 });
      text(svg, P + 96, 268, "σ₂ = " + fmt(Math.abs(s2), 2), "f3", { "font-size": 14, "font-weight": 700 });
      text(svg, P, 296, T("angle between the arrows: ") + angle(p1, p2), "ts");
      text(svg, P, 316, "dashed: the circle at the start", "ts");
      out.textContent =
        s2 === 0
          ? T("Here σ₂ = 0: the circle is squashed onto a line. Only one direction survives, so A has rank 1.")
          : T("The two arrows start perpendicular and end perpendicular. In between, the only change of shape is step 2, a stretch along the axes; steps 1 and 3 just turn the picture.");
    }
    function angle(p, q) {
      var n = Math.hypot(p[0], p[1]) * Math.hypot(q[0], q[1]);
      if (n < 1e-9) return "–";
      return fmt((Math.acos(clamp((p[0] * q[0] + p[1] * q[1]) / n, -1, 1)) * 180) / Math.PI, 0) + "°";
    }
    set([m[0][0], m[0][1], m[1][0], m[1][1]]);
    draw();
  });

  // =====================================================================
  // chain: a nudge travelling through two functions, on three number lines with the same scale
  // =====================================================================
  window.NBWidgets.register("chain", function (root, c) {
    var F = {
      sin: {
        g: function (x) {
          return x * x;
        },
        dg: function (x) {
          return 2 * x;
        },
        f: Math.sin,
        df: Math.cos,
        names: ["x", "u = x²", "z = sin u"],
      },
      gears: {
        g: function (x) {
          return 2 * x;
        },
        dg: function () {
          return 2;
        },
        f: function (u) {
          return 1.5 * u;
        },
        df: function () {
          return 1.5;
        },
        names: ["x", "u = 2x", "z = 1.5u"],
      },
    };
    var fn = F[c.fn] || F.sin,
      x = c.x === undefined ? 1 : c.x,
      h = c.h === undefined ? 0.3 : c.h,
      t = 0;
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Send the nudge through",
      label: "progress (0 = x, 1 = u, 2 = z)",
      max: 2,
      step: 0.01,
      value: 0,
      ms: 4000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: stages(2),
      show: function (v) {
        t = v;
        draw();
      },
    });
    H.button(mo.buttons, "sin(x²)", function () {
      fn = F.sin;
      mo.seek(0);
    });
    H.button(mo.buttons, "gears: ×2, then ×1.5", function () {
      fn = F.gears;
      mo.seek(0);
    });
    slider(box, {
      label: "point x",
      min: 0,
      max: 1.4,
      step: 0.01,
      value: x,
      fmt: function (v) {
        return fmt(v, 2);
      },
      oninput: function (v) {
        x = v;
        draw();
      },
    });
    slider(box, {
      label: "nudge Δx",
      min: 0.01,
      max: 0.4,
      step: 0.01,
      value: h,
      fmt: function (v) {
        return fmt(v, 2);
      },
      oninput: function (v) {
        h = v;
        draw();
      },
    });
    var Wd = 640,
      Hd = 285,
      U = 74;
    var svg = H.makeSvg(root, Wd, Hd, "three number lines for x, u and z; a small nudge of x becomes a nudge of u and then of z");
    var out = H.readout(root);
    var Y = [48, 138, 228];
    function sx(v) {
      return 100 + v * U;
    }
    function draw() {
      clear(svg);
      var u0 = fn.g(x),
        u1 = fn.g(x + h),
        z0 = fn.f(u0),
        z1 = fn.f(u1);
      var P = [
        [x, x + h],
        [u0, u1],
        [z0, z1],
      ];
      var cls = ["1", "2", "3"];
      var D = ["Δx", "Δu", "Δz"];
      Y.forEach(function (y, i) {
        svgEl("line", { class: "ax", x1: sx(-0.3), y1: y, x2: sx(5.5), y2: y }, svg);
        for (var k = 0; k <= 5; k++) {
          svgEl("line", { class: "ax", x1: sx(k), y1: y - 4, x2: sx(k), y2: y + 4 }, svg);
          text(svg, sx(k), y + 17, String(k), "ts tc");
        }
        text(svg, 4, y + 4, fn.names[i], "tb");
      });
      function bar(lo, hi, y, n, op) {
        svgEl("line", { x1: sx(lo).toFixed(1), y1: y, x2: sx(hi).toFixed(1), y2: y, class: "c" + n, "stroke-width": 7, "stroke-opacity": op, style: "stroke-width:7" }, svg);
        svgEl("circle", { cx: sx(lo).toFixed(1), cy: y, r: 4.5, class: "f" + n, "fill-opacity": op }, svg);
      }
      for (var i = 0; i < 3; i++) {
        if (t < i - 0.005) continue;
        bar(P[i][0], P[i][1], Y[i], cls[i], 1);
        text(svg, sx(Math.max(P[i][0], P[i][1])) + 8, Y[i] - 9, D[i] + " = " + fmt(P[i][1] - P[i][0], 3), "f" + cls[i], { "font-size": 13, "font-weight": 700 });
        if (i) {
          [0, 1].forEach(function (e) {
            svgEl("line", { class: "cm thin dash", x1: sx(P[i - 1][e]), y1: Y[i - 1], x2: sx(P[i][e]), y2: Y[i] }, svg);
          });
          var rate = (P[i][1] - P[i][0]) / (P[i - 1][1] - P[i - 1][0]);
          text(svg, 440, Y[i] - 40, T("nudge ×") + fmt(rate, 2), "tb");
          text(svg, 440, Y[i] - 24, (i === 1 ? "g′(x) = " : "f′(u) = ") + fmt(i === 1 ? fn.dg(x) : fn.df(u0), 2), "ts");
        }
      }
      var k0 = Math.min(1, Math.floor(t)),
        w = t - k0;
      if (w > 0.005 && w < 0.995) {
        bar(P[k0][0] + w * (P[k0 + 1][0] - P[k0][0]), P[k0][1] + w * (P[k0 + 1][1] - P[k0][1]), Y[k0] + w * (Y[k0 + 1] - Y[k0]), cls[k0 + 1], 0.55);
      }
      if (t > 1.995) {
        text(svg, 100, Hd - 8, "Δz / Δx = " + fmt((z1 - z0) / h, 3), "tb");
        text(svg, 262, Hd - 8, "f′(u) · g′(x) = " + fmt(fn.df(u0) * fn.dg(x), 3), "tb");
      }
      out.textContent =
        t < 1.995
          ? T("All three rulers have the same scale. Watch the length of the coloured bar: each function stretches or shrinks the nudge it receives.")
          : fn === F.gears
            ? T("Constant rates: the nudge is always doubled, then multiplied by 1.5, so it grows ×3 whatever its size.")
            : T("The two numbers at the bottom differ, because x² and sin bend along the way. Make Δx smaller and they come together: that limit is the chain rule.");
    }
    draw();
  });

  // =====================================================================
  // taylor: a function and its Taylor polynomial around 0, one term at a time
  // =====================================================================
  window.NBWidgets.register("taylor", function (root, c) {
    function fact(k) {
      return k < 2 ? 1 : k * fact(k - 1);
    }
    var F = {
      cos: {
        f: Math.cos,
        a: function (k) {
          return k % 2 ? 0 : (k % 4 ? -1 : 1) / fact(k);
        },
        den: function (k) {
          return k + "!";
        },
        name: "cos x",
        x: [-7, 7],
        y: [-2.4, 2.4],
        at: 2,
      },
      exp: {
        f: Math.exp,
        a: function (k) {
          return 1 / fact(k);
        },
        den: function (k) {
          return k + "!";
        },
        name: "eˣ",
        x: [-4, 3],
        y: [-3, 12],
        at: 1,
      },
      log: {
        f: function (x) {
          return x > -1 ? Math.log(1 + x) : NaN;
        },
        a: function (k) {
          return k ? (k % 2 ? 1 : -1) / k : 0;
        },
        den: function (k) {
          return String(k);
        },
        name: "ln(1 + x)",
        x: [-1.3, 2.6],
        y: [-3, 3],
        at: 1.5,
      },
    };
    var N = 12;
    var fn = F[c.fn] || F.cos,
      n = c.order || 0,
      at = fn.at;
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Add terms one by one",
      label: "order (highest power kept)",
      max: N,
      step: 1,
      value: n,
      ms: 11000,
      fmt: function (v) {
        return String(Math.floor(v + 1e-6));
      },
      path: stages(N),
      show: function (v) {
        n = v;
        draw();
      },
    });
    [F.cos, F.exp, F.log].forEach(function (k) {
      H.button(mo.buttons, k.name, function () {
        fn = k;
        probe.min = fn.x[0] < -1 && fn === F.log ? -0.95 : fn.x[0];
        probe.max = fn.x[1];
        at = fn.at;
        setSlider(probe, at, false);
        mo.seek(0);
      });
    });
    var probe = slider(box, {
      label: "compare at x",
      min: fn.x[0],
      max: fn.x[1],
      step: 0.05,
      value: at,
      fmt: function (v) {
        return fmt(v, 2);
      },
      oninput: function (v) {
        at = v;
        draw();
      },
    });
    var Wd = 640,
      Hd = 350,
      L0 = 10,
      T0 = 40,
      PW = 620,
      PH = 262;
    var svg = H.makeSvg(root, Wd, Hd, "a function and its Taylor polynomial around 0, which hugs it over a wider range as terms are added");
    var out = H.readout(root);
    function sx(x) {
      return L0 + ((x - fn.x[0]) / (fn.x[1] - fn.x[0])) * PW;
    }
    function sy(y) {
      return T0 + ((fn.y[1] - clamp(y, fn.y[0] - 50, fn.y[1] + 50)) / (fn.y[1] - fn.y[0])) * PH;
    }
    // Between two orders the next term fades in, so the curve bends instead of jumping.
    function poly(x) {
      var whole = Math.floor(n + 1e-6),
        s = 0;
      for (var k = 0; k <= whole; k++) s += fn.a(k) * Math.pow(x, k);
      if (whole < N) s += Math.max(0, n - whole) * fn.a(whole + 1) * Math.pow(x, whole + 1);
      return s;
    }
    function path(f) {
      var d = "",
        pen = false;
      for (var i = 0; i <= 310; i++) {
        var x = fn.x[0] + (i / 310) * (fn.x[1] - fn.x[0]),
          y = f(x);
        if (!isFinite(y)) {
          pen = false;
          continue;
        }
        d += (pen ? "L" : "M") + sx(x).toFixed(1) + "," + sy(y).toFixed(1) + " ";
        pen = true;
      }
      return d;
    }
    function formula() {
      var parts = [],
        whole = Math.floor(n + 1e-6);
      for (var k = 0; k <= whole; k++) {
        var a = fn.a(k);
        if (!a) continue;
        var body = k === 0 ? "1" : (k === 1 ? "x" : "x" + sup(k)) + (k < 2 ? "" : "/" + fn.den(k));
        parts.push((a < 0 ? " − " : parts.length ? " + " : "") + body);
      }
      if (!parts.length) return "0";
      if (parts.length > 7) parts = parts.slice(0, 5).concat([" + …"], parts.slice(-1));
      return parts.join("");
    }
    function draw() {
      clear(svg);
      var g = svgEl("g", { "clip-path": clipRect(svg, L0, T0, PW, PH) }, svg);
      for (var k = Math.ceil(fn.x[0]); k <= fn.x[1]; k++) {
        svgEl("line", { class: "grid", x1: sx(k), y1: T0, x2: sx(k), y2: T0 + PH }, g);
        text(svg, sx(k), T0 + PH + 16, fmt(k, 0), "ts tc");
      }
      svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: L0 + PW, y2: sy(0), "stroke-opacity": 0.4 }, g);
      // where the polynomial is within 0.1 of the function
      var dx = (fn.x[1] - fn.x[0]) / 1000,
        lo = 0,
        hi = 0;
      function ok(x) {
        return x >= fn.x[0] && x <= fn.x[1] && Math.abs(fn.f(x) - poly(x)) <= 0.1;
      }
      while (ok(hi + dx)) hi += dx;
      while (ok(lo - dx)) lo -= dx;
      svgEl("rect", { x: sx(lo).toFixed(1), y: T0, width: Math.max(1, sx(hi) - sx(lo)).toFixed(1), height: PH, class: "f3", "fill-opacity": 0.13 }, g);
      svgEl("path", { class: "ax thick", d: path(fn.f), "stroke-opacity": 0.85 }, g);
      svgEl("path", { class: "c2 thick", d: path(poly) }, g);
      svgEl("circle", { class: "f2", cx: sx(0), cy: sy(fn.f(0)), r: 5 }, g);
      var tv = fn.f(at),
        pv = poly(at);
      svgEl("line", { class: "c1 dash thin", x1: sx(at), y1: T0, x2: sx(at), y2: T0 + PH }, g);
      if (isFinite(tv)) {
        svgEl("line", { class: "c1 thick", x1: sx(at), y1: sy(tv), x2: sx(at), y2: sy(pv) }, g);
        svgEl("circle", { class: "f1", cx: sx(at), cy: sy(tv), r: 4 }, g);
        svgEl("circle", { class: "f1", cx: sx(at), cy: sy(pv), r: 4 }, g);
      }
      svgEl("rect", { x: L0, y: T0, width: PW, height: PH, class: "cm thin", "stroke-opacity": 0.4 }, svg);
      text(svg, L0, 24, "p(x) = " + formula(), "f2", { "font-size": 14, "font-weight": 700 });
      text(svg, L0, Hd - 8, T("at x = ") + fmt(at, 2) + ":  " + fn.name + " = " + fmt(tv, 4) + ",  p(x) = " + fmt(pv, 4) + T(",  error ") + fmt(Math.abs(tv - pv), 4), "t");
      out.textContent =
        fn === F.log
          ? T("Uncoloured line: the function. Orange: the polynomial. Green band: where they differ by at most 0.1. For ln(1 + x) the band never gets past x = 1, however many terms you add: beyond it, extra terms make things worse.")
          : T("Uncoloured line: the function. Orange: the polynomial. Green band: where they differ by at most 0.1. Each new term leaves the match at 0 untouched and widens the band.");
    }
    draw();
  });

  // =====================================================================
  // entropy: a biased coin; each outcome is a box p wide and −log₂ p tall, and the total area is the entropy
  // =====================================================================
  window.NBWidgets.register("entropy", function (root, c) {
    var p = c.p || 0.5;
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Bend the coin",
      label: "P(heads)",
      min: 0.01,
      max: 0.99,
      step: 0.01,
      value: p,
      ms: 9000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: function (u) {
        return 0.5 + 0.49 * Math.sin(2 * Math.PI * ease(u));
      },
      show: function (v) {
        p = v;
        draw();
      },
    });
    [
      ["fair coin", 0.5],
      ["heads 90%", 0.9],
      ["heads 99%", 0.99],
    ].forEach(function (b) {
      H.button(mo.buttons, b[0], function () {
        mo.seek(b[1]);
      });
    });
    var Wd = 640,
      Hd = 300,
      B = 250; // baseline
    var svg = H.makeSvg(root, Wd, Hd, "left: two boxes, as wide as the probability and as tall as the surprise of heads and tails; right: the entropy curve");
    var out = H.readout(root);
    function lg(q) {
      return -Math.log(q) / Math.LN2;
    }
    function ent(q) {
      return q <= 0 || q >= 1 ? 0 : q * lg(q) + (1 - q) * lg(1 - q);
    }
    function draw() {
      clear(svg);
      var X = 44,
        W = 250,
        V = 30; // units per bit
      var e = ent(p),
        sh = lg(p),
        st = lg(1 - p),
        k;
      for (k = 0; k <= 7; k++) {
        svgEl("line", { class: k ? "grid" : "ax", x1: X, y1: B - k * V, x2: X + W, y2: B - k * V }, svg);
        text(svg, X - 8, B - k * V + 4, String(k), "ts", { "text-anchor": "end" });
      }
      text(svg, X - 30, 22, "surprise (bits)", "ts");
      var xm = X + p * W;
      svgEl("rect", { x: X, y: B - sh * V, width: p * W, height: sh * V, class: "f2", "fill-opacity": 0.55 }, svg);
      svgEl("rect", { x: xm, y: B - st * V, width: (1 - p) * W, height: st * V, class: "f1", "fill-opacity": 0.55 }, svg);
      svgEl("line", { class: "c3 thick dash", x1: X, y1: B - e * V, x2: X + W, y2: B - e * V }, svg);
      text(svg, X + W + 6, B - e * V + 4, T("average ") + fmt(e, 2), "f3", { "font-size": 12, "font-weight": 700 });
      text(svg, X, B + 20, T("heads: width ") + fmt(p, 2) + T(", height ") + fmt(sh, 2), "f2", { "font-size": 12 });
      text(svg, X, B + 37, T("tails: width ") + fmt(1 - p, 2) + T(", height ") + fmt(st, 2), "f1", { "font-size": 12 });
      // the curve
      var CX = 410,
        CW = 210,
        CH = 180;
      var d = "";
      for (k = 0; k <= 100; k++) d += (k ? "L" : "M") + (CX + (k / 100) * CW).toFixed(1) + "," + (B - ent(k / 100) * CH).toFixed(1) + " ";
      svgEl("path", { class: "ax", d: "M" + CX + "," + (B - CH - 8) + " V" + B + " H" + (CX + CW) }, svg);
      svgEl("path", { class: "c3 thick", d: d }, svg);
      svgEl("line", { class: "cm dash thin", x1: CX + p * CW, y1: B, x2: CX + p * CW, y2: B - e * CH }, svg);
      svgEl("circle", { class: "f3", cx: CX + p * CW, cy: B - e * CH, r: 5.5 }, svg);
      [0, 0.5, 1].forEach(function (q) {
        text(svg, CX + q * CW, B + 16, String(q), "ts tc");
      });
      text(svg, CX - 7, B - CH + 4, "1", "ts", { "text-anchor": "end" });
      text(svg, CX + CW / 2, B + 34, "P(heads)", "ts tc");
      text(svg, CX, 34, T("entropy H = ") + fmt(e, 2) + T(" bits"), "tb");
      out.textContent =
        T("Heads: ") + fmt(p, 2) + " × " + fmt(sh, 2) + " = " + fmt(p * sh, 2) + T(". Tails: ") + fmt(1 - p, 2) + " × " + fmt(st, 2) + " = " + fmt((1 - p) * st, 2) + T(". The coloured area is their sum, the average surprise: ") + fmt(e, 2) + T(" bits") + ".";
    }
    draw();
  });

  // A square plane with a unit grid and axes, clipped; returns the drawing group and the two scales.
  function plane(svg, L0, T0, S, x0, x1, y0, step) {
    var w = x1 - x0;
    if (y0 === undefined) y0 = x0;
    function sx(x) {
      return L0 + ((x - x0) / w) * S;
    }
    function sy(y) {
      return T0 + S - ((y - y0) / w) * S;
    }
    var g = svgEl("g", { "clip-path": clipRect(svg, L0, T0, S, S) }, svg);
    var d = step || 1,
      k;
    for (k = Math.ceil(x0 / d) * d; k <= x1 + 1e-9; k += d) svgEl("line", { class: "grid", x1: sx(k), y1: T0, x2: sx(k), y2: T0 + S }, g);
    for (k = Math.ceil(y0 / d) * d; k <= y0 + w + 1e-9; k += d) svgEl("line", { class: "grid", x1: L0, y1: sy(k), x2: L0 + S, y2: sy(k) }, g);
    svgEl("line", { class: "ax", x1: L0, y1: sy(0), x2: L0 + S, y2: sy(0), "stroke-opacity": 0.45 }, g);
    svgEl("line", { class: "ax", x1: sx(0), y1: T0, x2: sx(0), y2: T0 + S, "stroke-opacity": 0.45 }, g);
    return { g: g, sx: sx, sy: sy };
  }
  function pathOf(n, at) {
    var d = "";
    for (var i = 0; i <= n; i++) {
      var q = at(i / n);
      d += (i ? " L" : "M") + q[0].toFixed(1) + "," + q[1].toFixed(1);
    }
    return d;
  }
  function pair(x, y, d) {
    return "(" + short(x, d) + ", " + short(y, d) + ")";
  }
  function deg(v) {
    return fmt(v, 0) + "°";
  }

  // =====================================================================
  // eigen-spin: turn a unit arrow x and watch when Ax falls on the same line
  // =====================================================================
  window.NBWidgets.register("eigen-spin", function (root, c) {
    var m = c.m || [
      [2, 1],
      [1, 2],
    ];
    var A = [m[0][0], m[0][1], m[1][0], m[1][1]],
      A0 = A.slice(),
      an = c.angle || 0;
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Turn the arrow x",
      label: "angle of x",
      max: 180,
      step: 1,
      value: an,
      ms: 8000,
      fmt: deg,
      path: function (u) {
        return 180 * u;
      },
      show: function (v) {
        an = v;
        draw();
      },
    });
    [
      ["start", A0],
      ["shear", [1, 1, 0, 1]],
      ["rotate 90°", [0, -1, 1, 0]],
    ].forEach(function (p) {
      H.button(mo.buttons, p[0], function () {
        A = p[1];
        mo.seek(0);
      });
    });
    var Wd = 600,
      S = 340;
    var svg = H.makeSvg(root, Wd, S + 20, "a turning arrow x and its image Ax; on an eigen-direction both lie on one line");
    var out = H.readout(root);
    // angles (0 ≤ e < 180) and eigenvalues of the real eigen-directions
    function eig() {
      var tr = A[0] + A[3],
        D = tr * tr - 4 * (A[0] * A[3] - A[1] * A[2]);
      if (D < -1e-12) return [];
      var q = Math.sqrt(Math.max(0, D));
      return (q < 1e-9 ? [tr / 2] : [(tr + q) / 2, (tr - q) / 2]).map(function (l) {
        var v = Math.abs(A[1]) > 1e-9 ? [A[1], l - A[0]] : Math.abs(A[2]) > 1e-9 ? [l - A[3], A[2]] : Math.abs(A[0] - l) < 1e-9 ? [1, 0] : [0, 1];
        var e = (Math.atan2(v[1], v[0]) * 180) / Math.PI;
        return { a: ((e % 180) + 180) % 180, l: l };
      });
    }
    function draw() {
      clear(svg);
      var s1 = Math.hypot((A[0] + A[3]) / 2, (A[2] - A[1]) / 2) + Math.hypot((A[0] - A[3]) / 2, (A[2] + A[1]) / 2);
      var R = Math.max(1.6, s1 * 1.12);
      var P = plane(svg, 10, 10, S, -R, R),
        g = P.g;
      function im(x, y) {
        return [A[0] * x + A[1] * y, A[2] * x + A[3] * y];
      }
      [false, true].forEach(function (mapped) {
        svgEl("path", { class: (mapped ? "c2" : "c1") + " thin dash", d: pathOf(120, function (u) {
          var q = [Math.cos(2 * Math.PI * u), Math.sin(2 * Math.PI * u)];
          if (mapped) q = im(q[0], q[1]);
          return [P.sx(q[0]), P.sy(q[1])];
        }) }, g);
      });
      var hit = null;
      eig().forEach(function (e) {
        var gap = Math.abs(((an - e.a + 270) % 180) - 90);
        if (gap < 1.6) hit = e;
        if (e.a > an + 1.6 && gap >= 1.6) return;
        var r = (e.a * Math.PI) / 180;
        svgEl("line", { class: "c3 dash", x1: P.sx(-9 * Math.cos(r)), y1: P.sy(-9 * Math.sin(r)), x2: P.sx(9 * Math.cos(r)), y2: P.sy(9 * Math.sin(r)) }, g);
      });
      var t = ((hit ? hit.a + (an - hit.a > 90 ? 180 : 0) : an) * Math.PI) / 180,
        x = [Math.cos(t), Math.sin(t)],
        y = im(x[0], x[1]);
      svgEl("line", { class: "cm thin", x1: P.sx(-9 * x[0]), y1: P.sy(-9 * x[1]), x2: P.sx(9 * x[0]), y2: P.sy(9 * x[1]) }, g);
      arrow(g, P.sx(0), P.sy(0), P.sx(y[0]), P.sy(y[1]), (hit ? "c3" : "c2") + " thick", hit ? "f3" : "f2", 11);
      arrow(g, P.sx(0), P.sy(0), P.sx(x[0]), P.sy(x[1]), "c1 thick", "f1", 11);
      text(svg, P.sx(x[0] * 0.6) - 14, P.sy(x[1] * 0.6) - 6, "x", "f1", { "font-size": 14, "font-weight": 700 });
      text(svg, clamp(P.sx(y[0]) + 8, 14, S - 14), clamp(P.sy(y[1]) - 8, 24, S), "Ax", hit ? "f3" : "f2", { "font-size": 14, "font-weight": 700 });
      var len = Math.hypot(y[0], y[1]),
        off = len > 1e-9 ? (Math.acos(clamp((x[0] * y[0] + x[1] * y[1]) / len, -1, 1)) * 180) / Math.PI : 0;
      var X = 372;
      text(svg, X, 40, "A = [" + short(A[0]) + " " + short(A[1]) + "; " + short(A[2]) + " " + short(A[3]) + "]", "tb");
      text(svg, X, 72, "x = (" + fmt(x[0], 2) + ", " + fmt(x[1], 2) + ")", "f1", { "font-size": 13 });
      text(svg, X, 96, "Ax = (" + fmt(y[0], 2) + ", " + fmt(y[1], 2) + ")", hit ? "f3" : "f2", { "font-size": 13 });
      text(svg, X, 128, T("angle between x and Ax: ") + fmt(off, 1) + "°", "t");
      text(svg, X, 152, T("length of Ax: ") + fmt(len, 2), "t");
      if (hit) {
        svgEl("rect", { x: X - 6, y: 172, width: 220, height: 50, rx: 4, class: "fm" }, svg);
        text(svg, X, 192, "same line: an eigenvector", "f3", { "font-size": 13, "font-weight": 700 });
        text(svg, X, 212, "Ax = " + short(hit.l) + " x,  λ = " + short(hit.l), "tb");
      }
      out.textContent = hit
        ? T("Here Ax lies on the line of x: the matrix only multiplies x by λ = ") + short(hit.l) + "."
        : eig().length
          ? T("Ax points away from the line of x. Keep turning: the green dashed lines mark the special directions found so far.")
          : T("This matrix turns every arrow, so no direction stays on its own line: it has no real eigenvector.");
    }
    draw();
  });

  // =====================================================================
  // span: which points can c₁a + c₂b reach?
  // =====================================================================
  window.NBWidgets.register("span", function (root, c) {
    var a = c.a || [2, 1],
      b = c.b || [-1, 1],
      b0 = b,
      k = 0;
    var C = [];
    for (var i = -4; i <= 4; i++) for (var j = -4; j <= 4; j++) C.push([i / 2, (i % 2 ? -j : j) / 2]);
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Try many combinations",
      label: "combinations tried",
      max: C.length,
      step: 1,
      value: 0,
      ms: 7000,
      path: function (u) {
        return Math.round(u * C.length);
      },
      show: function (v) {
        k = v;
        draw();
      },
    });
    H.button(mo.buttons, "two directions", function () {
      b = b0;
      mo.seek(0);
    });
    H.button(mo.buttons, "same direction", function () {
      b = [-a[0] / 2, -a[1] / 2];
      mo.seek(0);
    });
    var Wd = 600,
      S = 340;
    var svg = H.makeSvg(root, Wd, S + 20, "all points reached by combinations of two arrows");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var P = plane(svg, 10, 10, S, -6.5, 6.5),
        g = P.g,
        line = Math.abs(a[0] * b[1] - a[1] * b[0]) < 1e-9;
      var full = k >= C.length;
      if (full && line) svgEl("line", { class: "c3 thick", "stroke-opacity": 0.45, x1: P.sx(-9 * a[0]), y1: P.sy(-9 * a[1]), x2: P.sx(9 * a[0]), y2: P.sy(9 * a[1]) }, g);
      if (full && !line) svgEl("rect", { class: "f3", "fill-opacity": 0.13, x: 10, y: 10, width: S, height: S }, g);
      for (var n = 0; n < k; n++) svgEl("circle", { class: "f3", r: 3, cx: P.sx(C[n][0] * a[0] + C[n][1] * b[0]).toFixed(1), cy: P.sy(C[n][0] * a[1] + C[n][1] * b[1]).toFixed(1) }, g);
      if (k > 0 && !full) {
        var q = C[k - 1],
          u = [q[0] * a[0], q[0] * a[1]],
          v = [u[0] + q[1] * b[0], u[1] + q[1] * b[1]];
        arrow(g, P.sx(0), P.sy(0), P.sx(u[0]), P.sy(u[1]), "c1 dash", "f1", 8);
        arrow(g, P.sx(u[0]), P.sy(u[1]), P.sx(v[0]), P.sy(v[1]), "c2 dash", "f2", 8);
        text(svg, 372, 104, "c₁ = " + short(q[0]) + ",  c₂ = " + short(q[1]), "t");
        text(svg, 372, 128, "c₁a + c₂b = " + pair(v[0], v[1]), "f3", { "font-size": 13, "font-weight": 700 });
      }
      arrow(g, P.sx(0), P.sy(0), P.sx(a[0]), P.sy(a[1]), "c1 thick", "f1", 11);
      arrow(g, P.sx(0), P.sy(0), P.sx(b[0]), P.sy(b[1]), "c2 thick", "f2", 11);
      text(svg, 372, 40, "a = " + pair(a[0], a[1]), "f1", { "font-size": 13 });
      text(svg, 372, 64, "b = " + pair(b[0], b[1]), "f2", { "font-size": 13 });
      if (full) text(svg, 372, 116, line ? "the span is a line" : "the span is the whole plane", "f3", { "font-size": 14, "font-weight": 700 });
      out.textContent = !full
        ? T("Each green dot is one choice of c₁ and c₂: walk c₁ copies of a, then c₂ copies of b.")
        : line
          ? T("b points along a, so it adds nothing new: every combination stays on one line. Rank 1.")
          : T("a and b point in different directions, so with all real c₁ and c₂ the dots fill the whole plane. Rank 2.");
    }
    draw();
  });

  // =====================================================================
  // lp-ball: all points as far away as v, when distance is the p-norm
  // =====================================================================
  window.NBWidgets.register("lp-ball", function (root, c) {
    var v = (c.v || [3, 4]).slice(),
      t = c.t === undefined ? 0 : c.t;
    function pOf(u) {
      return u > 0.985 ? Infinity : 1 / (1 - u);
    }
    function norm(x, y, p) {
      x = Math.abs(x);
      y = Math.abs(y);
      var M = Math.max(x, y);
      if (M === 0 || p === Infinity) return M;
      return M * Math.pow(Math.pow(x / M, p) + Math.pow(y / M, p), 1 / p);
    }
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ From p = 1 to p = ∞",
      label: "p",
      max: 1,
      step: 0.005,
      value: t,
      ms: 6000,
      fmt: function (u) {
        return pOf(u) === Infinity ? "∞" : fmt(pOf(u), 2);
      },
      path: ease,
      show: function (u) {
        t = u;
        draw();
      },
    });
    [
      ["Manhattan (p = 1)", 0],
      ["Euclidean (p = 2)", 0.5],
      ["max (p = ∞)", 1],
    ].forEach(function (q) {
      H.button(mo.buttons, q[0], function () {
        mo.seek(q[1]);
      });
    });
    var Wd = 600,
      S = 340,
      R = 8;
    var svg = H.makeSvg(root, Wd, S + 20, "the set of points at the same p-norm distance as v, morphing from a diamond to a circle to a square");
    var out = H.readout(root);
    draggable(
      svg,
      Wd,
      S + 20,
      function (q) {
        return q.x < S + 14 ? "v" : null;
      },
      function (id, q) {
        var u = [((q.x - 10) / S) * 2 * R - R, R - ((q.y - 10) / S) * 2 * R].map(function (w) {
          return clamp(Math.round(w * 2) / 2, -5, 5);
        });
        if (u[0] === 0 && u[1] === 0) return;
        v = u;
        draw();
      }
    );
    function draw() {
      clear(svg);
      var P = plane(svg, 10, 10, S, -R, R),
        g = P.g,
        p = pOf(t),
        r = norm(v[0], v[1], p);
      var d = pathOf(360, function (u) {
        var x = Math.cos(2 * Math.PI * u),
          y = Math.sin(2 * Math.PI * u),
          k = r / norm(x, y, p);
        return [P.sx(k * x), P.sy(k * y)];
      });
      svgEl("path", { d: d + " Z", class: "f2", "fill-opacity": 0.12 }, g);
      svgEl("path", { d: d + " Z", class: "c2 thick" }, g);
      svgEl("line", { class: "cm dash", x1: P.sx(0), y1: P.sy(0), x2: P.sx(v[0]), y2: P.sy(0) }, g);
      svgEl("line", { class: "cm dash", x1: P.sx(v[0]), y1: P.sy(0), x2: P.sx(v[0]), y2: P.sy(v[1]) }, g);
      arrow(g, P.sx(0), P.sy(0), P.sx(v[0]), P.sy(v[1]), "c1 thick", "f1", 11);
      svgEl("circle", { cx: P.sx(v[0]), cy: P.sy(v[1]), r: 8, class: "f1", "fill-opacity": 0.25 }, svg);
      text(svg, 14, S + 4, "drag the arrow tip", "ts");
      var X = 372;
      text(svg, X, 40, "v = " + pair(v[0], v[1]), "f1", { "font-size": 13, "font-weight": 700 });
      text(svg, X, 74, T("distance for p = ") + (p === Infinity ? "∞" : fmt(p, 2)) + ": " + fmt(r, 2), "f2", { "font-size": 14, "font-weight": 700 });
      [
        [1, "p = 1, add the legs: "],
        [2, "p = 2, Pythagoras: "],
        [Infinity, "p = ∞, longest leg: "],
      ].forEach(function (q, i) {
        var y = 112 + i * 26;
        if (p === q[0] || Math.abs(p - q[0]) < 0.02) svgEl("rect", { x: X - 6, y: y - 17, width: 226, height: 24, rx: 4, class: "fm" }, svg);
        text(svg, X, y, T(q[1]) + fmt(norm(v[0], v[1], q[0]), 2), "t");
      });
      out.textContent = T("Every point of the orange curve is exactly as far from the centre as the tip of v, when distance is measured with this p. Nothing moved: only the ruler changed.");
    }
    draw();
  });

  // =====================================================================
  // jacobian: zoom into a curved map until it looks like a matrix
  // =====================================================================
  window.NBWidgets.register("jacobian", function (root, c) {
    var p = c.p || [-2, 1],
      t = 0,
      MAXZ = 50;
    function f(x, y) {
      return [x + Math.sin(y), y + Math.sin(x)];
    }
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Zoom in",
      label: "zoom",
      max: 1,
      step: 0.005,
      value: 0,
      ms: 6000,
      fmt: function (u) {
        return "×" + fmt(Math.pow(MAXZ, u), 1);
      },
      path: ease,
      show: function (u) {
        t = u;
        draw();
      },
    });
    [
      [-2, 1],
      [0, 0],
      [1.5, 2.5],
    ].forEach(function (q) {
      H.button(mo.buttons, T("point ") + "(" + q.join(", ").replace(/-/g, "−") + ")", function () {
        p = q;
        mo.seek(0);
      });
    });
    var Wd = 640,
      S = 270,
      TT = 30,
      X2 = 360;
    var svg = H.makeSvg(root, Wd, 330, "a small grid around a point and its image under a curved map; zooming in makes the image straight");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var w = 2 / Math.pow(MAXZ, t),
        W2 = w * 2.1,
        q = f(p[0], p[1]),
        J = [1, Math.cos(p[1]), Math.cos(p[0]), 1];
      svgEl("rect", { x: 10, y: TT, width: S, height: S, class: "ax", fill: "none", "stroke-opacity": 0.3 }, svg);
      svgEl("rect", { x: X2, y: TT, width: S, height: S, class: "ax", fill: "none", "stroke-opacity": 0.3 }, svg);
      var gi = svgEl("g", { "clip-path": clipRect(svg, 10, TT, S, S) }, svg),
        go = svgEl("g", { "clip-path": clipRect(svg, X2, TT, S, S) }, svg);
      function pi(u, v) {
        return [10 + S / 2 + (u * S) / 2.3, TT + S / 2 - (v * S) / 2.3];
      }
      function po(dx, dy) {
        return [X2 + S / 2 + ((dx / W2) * S) / 2, TT + S / 2 - ((dy / W2) * S) / 2];
      }
      var worst = 0;
      for (var k = -4; k <= 4; k++) {
        [0, 1].forEach(function (vert) {
          function uv(s) {
            var r = -1 + 2 * s;
            return vert ? [k / 4, r] : [r, k / 4];
          }
          var cls = vert ? "c1" : "c3";
          svgEl("path", { class: cls + (k ? " thin" : ""), d: pathOf(1, function (s) {
            var a = uv(s);
            return pi(a[0], a[1]);
          }) }, gi);
          svgEl("path", { class: "c2 thin dash", d: pathOf(1, function (s) {
            var a = uv(s);
            return po(w * (J[0] * a[0] + J[1] * a[1]), w * (J[2] * a[0] + J[3] * a[1]));
          }) }, go);
          svgEl("path", { class: cls + (k ? " thin" : ""), d: pathOf(40, function (s) {
            var a = uv(s),
              z = f(p[0] + w * a[0], p[1] + w * a[1]),
              dx = z[0] - q[0],
              dy = z[1] - q[1];
            worst = Math.max(worst, Math.hypot(dx - w * (J[0] * a[0] + J[1] * a[1]), dy - w * (J[2] * a[0] + J[3] * a[1])) / w);
            return po(dx, dy);
          }) }, go);
        });
      }
      [pi(0, 0), po(0, 0)].forEach(function (z, i) {
        svgEl("circle", { cx: z[0], cy: z[1], r: 5, class: "f2" }, i ? go : gi);
      });
      text(svg, 10, 18, T("a small square around ") + pair(p[0], p[1], 1), "tb", { "font-size": 12 });
      text(svg, X2, 18, "where the map sends it", "tb", { "font-size": 12 });
      text(svg, 320, TT + S / 2 + 5, "f →", "tb tc");
      text(svg, 10, 320, T("square: ") + short(2 * w, 3) + T(" wide"), "ts");
      text(svg, X2, 320, "J = [1 " + fmt(J[1], 2) + "; " + fmt(J[2], 2) + " 1],  det J = " + fmt(1 - J[1] * J[2], 2), "t");
      out.textContent =
        T("The map is f(x, y) = (x + sin y, y + sin x). Dashed orange: the grid moved by the matrix J alone. The largest gap between the two is ") +
        fmt(100 * worst, worst < 0.095 ? 1 : 0) +
        T("% of the half-width of the square") +
        (worst < 0.03 ? T(": this close, the curved map and the matrix look the same.") : T(". Zoom in and it shrinks."));
    }
    draw();
  });

  // =====================================================================
  // constrained: walk along x + y = 10 and watch the two gradients line up
  // =====================================================================
  window.NBWidgets.register("constrained", function (root, c) {
    var x = c.x === undefined ? 1 : c.x,
      x0 = x;
    var box = H.controls(root);
    motion(box, {
      play: "▶ Walk along the constraint",
      label: "side x (then y = 10 − x)",
      min: 0.5,
      max: 9.5,
      step: 0.05,
      value: x,
      ms: 7000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: function (u) {
        return u < 0.55 ? x0 + (8 - x0) * ease(u / 0.55) : 8 - 3 * ease((u - 0.55) / 0.45);
      },
      show: function (v) {
        x = v;
        draw();
      },
    });
    var Wd = 620,
      S = 340;
    var svg = H.makeSvg(root, Wd, S + 20, "a point walking on the line x + y = 10 across the level curves of the area xy");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var y = 10 - x,
        f = x * y,
        P = plane(svg, 10, 10, S, 0, 12),
        g = P.g;
      function level(k, cls) {
        svgEl("path", { class: cls, d: pathOf(120, function (u) {
          var xx = (k / 12.5) * Math.pow((12.5 * 12.5) / k, u);
          return [P.sx(xx), P.sy(k / xx)];
        }) }, g);
      }
      [9, 16, 25, 36, 49].forEach(function (k) {
        level(k, "c1 thin");
        text(g, P.sx(9.9), P.sy(k / 9.6) - 4, String(k), "ts", { "font-size": 10, "text-anchor": "end" });
      });
      level(f, "c1 thick");
      svgEl("line", { class: "c2 thick", x1: P.sx(0), y1: P.sy(10), x2: P.sx(10), y2: P.sy(0) }, g);
      var push = (y - x) / 2,
        best = Math.abs(push) < 0.03;
      arrow(g, P.sx(x), P.sy(y), P.sx(x + 0.3 * y), P.sy(y + 0.3 * x), "c1 thick", "f1", 10);
      arrow(g, P.sx(x), P.sy(y), P.sx(x + 1.1), P.sy(y + 1.1), "c2 thick", "f2", 10);
      if (!best) arrow(g, P.sx(x), P.sy(y), P.sx(x + 0.45 * push), P.sy(y - 0.45 * push), "c3 thick", "f3", 10);
      svgEl("circle", { cx: P.sx(x), cy: P.sy(y), r: 6, class: best ? "f3" : "f1" }, g);
      var X = 372,
        u = 17;
      svgEl("rect", { x: X, y: 34, width: x * u, height: y * u, class: "f1", "fill-opacity": 0.18 }, svg);
      svgEl("rect", { x: X, y: 34, width: x * u, height: y * u, class: "c1 thick", fill: "none" }, svg);
      text(svg, X, 24, T("the pen: ") + fmt(x, 2) + " × " + fmt(y, 2) + " = " + fmt(f, 2) + " m²", "tb");
      text(svg, X, 232, "∇f = (y, x) = (" + fmt(y, 2) + ", " + fmt(x, 2) + ")", "f1", { "font-size": 13 });
      text(svg, X, 254, "∇g = (1, 1)", "f2", { "font-size": 13 });
      var ang = (Math.abs(Math.atan2(x, y) - Math.PI / 4) * 180) / Math.PI;
      text(svg, X, 278, T("angle between them: ") + fmt(ang, 1) + "°", "t");
      text(svg, X, 304, best ? "nowhere left to go: the best pen" : "green: the way to more area", "f3", { "font-size": 13, "font-weight": 700 });
      out.textContent = best
        ? T("The two gradients point the same way, ∇f = 5 ∇g, and the area curve only touches the line. No step along the line can add area.")
        : T("∇f still has a part along the line (green), so sliding that way makes the pen larger. The area curve through this point crosses the line.");
    }
    draw();
  });

  // =====================================================================
  // slope-dial: stand on a hill, turn, and read the slope in every direction
  // =====================================================================
  window.NBWidgets.register("slope-dial", function (root, c) {
    var a = c.angle || 0,
      G = [2, 6],
      N = Math.sqrt(40),
      ga = (Math.atan2(6, 2) * 180) / Math.PI;
    var box = H.controls(root);
    motion(box, {
      play: "▶ Turn all the way round",
      label: "walking direction",
      max: 360,
      step: 1,
      value: a,
      ms: 9000,
      fmt: deg,
      path: function (u) {
        return 360 * u;
      },
      show: function (v) {
        a = v;
        draw();
      },
    });
    var Wd = 640,
      S = 300;
    var svg = H.makeSvg(root, Wd, S + 20, "contours of a hill, a turning direction arrow, and the slope felt in each direction");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var P = plane(svg, 10, 10, S, -2.6, 2.6),
        g = P.g;
      [1, 4, 9, 16].forEach(function (k) {
        svgEl("ellipse", { cx: P.sx(0), cy: P.sy(0), rx: P.sx(Math.sqrt(k)) - P.sx(0), ry: P.sy(0) - P.sy(Math.sqrt(k / 3)), class: k === 4 ? "c1 thick" : "c1 thin", fill: "none" }, g);
      });
      var r = (a * Math.PI) / 180,
        u = [Math.cos(r), Math.sin(r)],
        s = G[0] * u[0] + G[1] * u[1];
      var cls = Math.abs(s) < 0.12 ? "m" : s > 0 ? "2" : "3";
      arrow(g, P.sx(1), P.sy(1), P.sx(1 + 0.2 * G[0]), P.sy(1 + 0.2 * G[1]), "c2 dash", "f2", 10);
      text(svg, P.sx(1.45), P.sy(2.25), "∇f", "f2", { "font-size": 13, "font-weight": 700 });
      arrow(g, P.sx(1), P.sy(1), P.sx(1 + u[0]), P.sy(1 + u[1]), "c1 thick", "f1", 11);
      svgEl("circle", { cx: P.sx(1), cy: P.sy(1), r: 5.5, class: "f1" }, g);
      // slope against direction
      var X0 = 362,
        X1 = 622,
        Y0 = 150,
        K = 14;
      function gx(d) {
        return X0 + (d / 360) * (X1 - X0);
      }
      svgEl("line", { class: "ax", x1: X0, y1: Y0, x2: X1, y2: Y0 }, svg);
      [0, 90, 180, 270, 360].forEach(function (d) {
        svgEl("line", { class: "grid", x1: gx(d), y1: Y0 - 100, x2: gx(d), y2: Y0 + 100 }, svg);
        text(svg, gx(d), Y0 + 116, d + "°", "ts tc");
      });
      svgEl("path", { class: "c1", d: pathOf(120, function (q) {
        return [gx(360 * q), Y0 - K * N * Math.cos(((360 * q - ga) * Math.PI) / 180)];
      }) }, svg);
      svgEl("line", { class: "c" + cls + " thick", x1: gx(a), y1: Y0, x2: gx(a), y2: Y0 - K * s }, svg);
      svgEl("circle", { cx: gx(a), cy: Y0 - K * s, r: 5.5, class: "f1" }, svg);
      text(svg, X0, 24, T("slope in this direction: ") + fmt(s, 2), "tb");
      text(svg, X0, Y0 + 142, T("steepest: ") + fmt(N, 2) + T(" when you face ") + fmt(ga, 1) + "°, " + T("along ∇f"), "ts");
      var d = Math.abs(((a - ga + 540) % 360) - 180);
      out.textContent =
        d < 4
          ? T("You face along ∇f: this is the steepest way up.")
          : d > 176
            ? T("You face against ∇f: this is the steepest way down, the step of gradient descent.")
            : Math.abs(d - 90) < 2
              ? T("You walk along the contour: the height does not change, so the slope is 0.")
              : s > 0
                ? T("Uphill, but not the steepest way: the slope is ‖∇f‖ cos θ, with θ = ") + fmt(d, 0) + T("° between you and ∇f.")
                : T("Downhill: the slope is ‖∇f‖ cos θ, with θ = ") + fmt(d, 0) + T("° between you and ∇f.");
    }
    draw();
  });

  // =====================================================================
  // dice: roll n dice many times; the pile takes the shape of the distribution
  // =====================================================================
  window.NBWidgets.register("dice", function (root, c) {
    var n = c.n || 2,
      mean = c.mode === "mean",
      bell = !!c.bell,
      R = 5000,
      t = 0,
      pmf,
      rolls,
      last;
    function setup() {
      pmf = [1];
      for (var d = 0; d < n; d++) {
        var q = [];
        for (var i = 0; i < pmf.length + 5; i++) {
          q[i] = 0;
          for (var f = 0; f < 6; f++) if (i - f >= 0 && i - f < pmf.length) q[i] += pmf[i - f] / 6;
        }
        pmf = q;
      }
      var rnd = H.rng(7 + n);
      rolls = [];
      last = [];
      for (var r = 0; r < R; r++) {
        var one = [],
          s = 0;
        for (d = 0; d < n; d++) {
          var v = 1 + Math.floor(rnd() * 6);
          one.push(v);
          s += v;
        }
        rolls.push(s);
        last.push(one);
      }
    }
    setup();
    var box = H.controls(root);
    function count(u) {
      return Math.round(Math.pow(R + 1, u) - 1);
    }
    var mo = motion(box, {
      play: "▶ Roll the dice",
      label: "rolls",
      max: 1,
      step: 0.002,
      value: 0,
      ms: 8000,
      fmt: function (u) {
        return String(count(u));
      },
      path: function (u) {
        return u;
      },
      show: function (u) {
        t = u;
        draw();
      },
    });
    (c.choices || [1, 2, 4, 10]).forEach(function (k) {
      H.button(mo.buttons, k === 1 ? "1 die" : k + T(" dice"), function () {
        n = k;
        setup();
        mo.seek(t);
      });
    });
    H.toggle(box, "show the bell curve with the same mean and spread", bell, function (v) {
      bell = v;
      draw();
    });
    var Wd = 600,
      Hd = 300,
      L0 = 44,
      R0 = 586,
      T0 = 44,
      B0 = 236;
    var svg = H.makeSvg(root, Wd, Hd, "bars that grow as dice are rolled, against the exact probabilities");
    var out = H.readout(root);
    function draw() {
      clear(svg);
      var k = count(t),
        K = pmf.length,
        cnt = [],
        sum = 0,
        i;
      for (i = 0; i < K; i++) cnt[i] = 0;
      for (i = 0; i < k; i++) {
        cnt[rolls[i] - n]++;
        sum += rolls[i];
      }
      var div = mean ? n : 1,
        lo = mean ? 0.5 : n - 0.6,
        hi = mean ? 6.5 : 6 * n + 0.6,
        top = Math.max.apply(null, pmf) * 1.3;
      function gx(v) {
        return L0 + ((v - lo) / (hi - lo)) * (R0 - L0);
      }
      function gy(v) {
        return B0 - Math.min(1, v / top) * (B0 - T0);
      }
      var bw = Math.max(1.5, ((R0 - L0) / (hi - lo) / div) * 0.82);
      var g = svgEl("g", {}, svg);
      var tick = top > 0.25 ? 0.1 : top > 0.1 ? 0.05 : 0.02;
      for (var y = 0; y < top; y += tick) {
        svgEl("line", { class: "grid", x1: L0, y1: gy(y), x2: R0, y2: gy(y) }, g);
        text(g, L0 - 6, gy(y) + 4, Math.round(100 * y) + "%", "ts", { "text-anchor": "end", "font-size": 10 });
      }
      for (i = 0; i < K; i++) {
        var x = gx((n + i) / div),
          sh = k ? cnt[i] / k : 0;
        if (sh > 0) svgEl("rect", { x: x - bw / 2, y: gy(sh), width: bw, height: B0 - gy(sh), class: "f1", "fill-opacity": 0.75, rx: 1 }, g);
        svgEl("line", { class: "c2 thick", x1: x - bw / 2 - 1, x2: x + bw / 2 + 1, y1: gy(pmf[i]), y2: gy(pmf[i]) }, g);
      }
      svgEl("line", { class: "ax", x1: L0, y1: B0, x2: R0, y2: B0 }, g);
      var stp = mean ? 1 : Math.max(1, Math.ceil((5 * n) / 12));
      for (i = mean ? 1 : n; i <= (mean ? 6 : 6 * n); i += stp) text(g, gx(i), B0 + 16, String(i), "ts tc");
      var mu = (mean ? 1 : n) * 3.5,
        sd = Math.sqrt(35 / 12) * (mean ? 1 / Math.sqrt(n) : Math.sqrt(n));
      if (bell)
        svgEl("path", { class: "c3 thick", d: pathOf(200, function (u) {
          var v = lo + (hi - lo) * u;
          return [gx(v), gy(Math.exp((-(v - mu) * (v - mu)) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI)) / div)];
        }) }, g);
      var by = B0 + 30;
      svgEl("line", { class: "c3 thick", x1: gx(mu - sd), x2: gx(mu + sd), y1: by, y2: by }, g);
      svgEl("polygon", { class: "f3", points: gx(mu) + "," + (B0 + 21) + " " + (gx(mu) - 6) + "," + (by + 4) + " " + (gx(mu) + 6) + "," + (by + 4) }, g);
      text(g, L0, Hd - 12, T("green: mean ") + short(mu, 1) + T(" and one standard deviation each side, σ = ") + fmt(sd, 2), "ts");
      text(svg, L0, 16, mean ? "average of the dice" : "sum of the dice", "tb");
      svgEl("rect", { x: 236, y: 7, width: 10, height: 10, class: "f1" }, svg);
      text(svg, 251, 16, "share of the rolls so far", "ts");
      svgEl("line", { class: "c2 thick", x1: 424, y1: 12, x2: 438, y2: 12 }, svg);
      text(svg, 444, 16, "exact probability", "ts");
      if (!k) out.textContent = T("No rolls yet. The orange marks are the exact probabilities.");
      else {
        var l = last[k - 1],
          s = rolls[k - 1];
        out.textContent =
          T("Roll ") + k + ": " + l.join(" + ") + (n > 1 ? " = " + s : "") + (mean && n > 1 ? T(", average ") + fmt(s / n, 2) : "") +
          T(". Mean of all rolls so far: ") + fmt(sum / k / div, 3) + T(" (exact: ") + short(mu, 1) + "). " +
          (k < 100 ? T("With few rolls the bars jump around.") : k < 1500 ? T("The bars begin to settle.") : T("The bars have settled on the exact probabilities."));
      }
    }
    draw();
  });

  // =====================================================================
  // simpson: two treatments, two kinds of patient; make the patient mix equal
  // =====================================================================
  window.NBWidgets.register("simpson", function (root) {
    var t = 0;
    var D = [
      { n: "A", s: 81 / 87, l: 192 / 263, w: 87 / 350 },
      { n: "B", s: 234 / 270, l: 55 / 80, w: 270 / 350 },
    ];
    var W = 357 / 700;
    var box = H.controls(root);
    motion(box, {
      play: "▶ Give both the same patients",
      label: "patient mix (0 = as treated, 1 = equal)",
      max: 1,
      step: 0.01,
      value: 0,
      ms: 4500,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: ease,
      show: function (v) {
        t = v;
        draw();
      },
    });
    var Wd = 620,
      Hd = 320,
      T0 = 48,
      B0 = 258,
      BW = 250;
    var svg = H.makeSvg(root, Wd, Hd, "success rates of two treatments, with bar widths showing how many patients had small or large stones");
    var out = H.readout(root);
    function pc(v, d) {
      return fmt(100 * v, d || 0) + "%";
    }
    function gy(v) {
      return B0 - v * (B0 - T0);
    }
    function draw() {
      clear(svg);
      var all = [];
      D.forEach(function (q, i) {
        var X = 40 + i * 300,
          w = q.w + t * (W - q.w),
          a = w * q.s + (1 - w) * q.l;
        all.push(a);
        [0, 0.5, 1].forEach(function (v) {
          svgEl("line", { class: "grid", x1: X, y1: gy(v), x2: X + BW, y2: gy(v) }, svg);
          if (!i) text(svg, X - 6, gy(v) + 4, pc(v), "ts", { "text-anchor": "end", "font-size": 10 });
        });
        var m = X + w * BW;
        svgEl("rect", { x: X, y: gy(q.s), width: w * BW - 1, height: B0 - gy(q.s), class: "f1", "fill-opacity": 0.55 }, svg);
        svgEl("rect", { x: m + 1, y: gy(q.l), width: (1 - w) * BW - 1, height: B0 - gy(q.l), class: "f2", "fill-opacity": 0.55 }, svg);
        text(svg, X + (w * BW) / 2, B0 - 70, pc(q.s), "tb tc");
        text(svg, m + ((1 - w) * BW) / 2, B0 - 70, pc(q.l), "tb tc");
        text(svg, X + (w * BW) / 2, B0 + 16, "small", "ts tc");
        text(svg, m + ((1 - w) * BW) / 2, B0 + 16, "large", "ts tc");
        svgEl("line", { class: "c3 thick dash", x1: X, y1: gy(a), x2: X + BW, y2: gy(a) }, svg);
        text(svg, X, 20, T("treatment ") + q.n, "tb");
        text(svg, X + BW, 20, T("all patients: ") + pc(a, 1), "f3", { "font-size": 14, "font-weight": 700, "text-anchor": "end" });
        text(svg, X, B0 + 36, pc(w) + T(" of its patients had small stones"), "ts");
      });
      text(svg, 40, Hd - 8, "bar height = success rate, bar width = share of patients", "ts");
      out.textContent =
        Math.abs(all[0] - all[1]) < 0.003
          ? T("At this mix the two totals are equal.")
          : all[0] < all[1]
            ? T("B looks better overall, although A is better for small stones and for large stones: A was given mostly to the hard cases.")
            : T("Now both treat a similar mix of patients, and A is ahead overall too. The success rates inside each group never changed.");
    }
    draw();
  });

  // =====================================================================
  // darts: estimate π by counting random points in a quarter circle
  // =====================================================================
  window.NBWidgets.register("darts", function (root) {
    var R = 5000,
      t = 0,
      seed = 3,
      X,
      Y,
      E;
    function setup() {
      var rnd = H.rng(seed),
        k = 0;
      X = [];
      Y = [];
      E = [];
      for (var i = 0; i < R; i++) {
        X[i] = rnd();
        Y[i] = rnd();
        if (X[i] * X[i] + Y[i] * Y[i] <= 1) k++;
        E[i] = k;
      }
    }
    setup();
    function count(u) {
      return Math.round(Math.pow(R + 1, u) - 1);
    }
    var box = H.controls(root);
    var mo = motion(box, {
      play: "▶ Throw darts",
      label: "darts",
      max: 1,
      step: 0.002,
      value: 0,
      ms: 8000,
      fmt: function (u) {
        return String(count(u));
      },
      path: function (u) {
        return u;
      },
      show: function (u) {
        t = u;
        draw();
      },
    });
    H.button(mo.buttons, "new random darts", function () {
      seed++;
      setup();
      mo.play();
    });
    var S = 270,
      T0 = 14,
      L1 = 340,
      R1 = 630;
    var svg = H.makeSvg(root, 640, 316, "random darts in a square with a quarter circle, and the running estimate of pi");
    var out = H.readout(root);
    function gx(n) {
      return L1 + (Math.log(n) / Math.log(R)) * (R1 - L1);
    }
    function gy(v) {
      return clamp(T0 + S / 2 - ((v - Math.PI) / 1.2) * (S / 2), T0, T0 + S);
    }
    function draw() {
      clear(svg);
      var k = count(t),
        din = "",
        dout = "",
        i;
      svgEl("path", { class: "f1", "fill-opacity": 0.1, d: "M10," + (T0 + S) + " L10," + T0 + " A" + S + "," + S + " 0 0 1 " + (10 + S) + "," + (T0 + S) + " Z" }, svg);
      for (i = 0; i < k; i++) {
        var s = "M" + (10 + X[i] * S).toFixed(1) + "," + (T0 + S - Y[i] * S).toFixed(1) + "h0.01";
        if (X[i] * X[i] + Y[i] * Y[i] <= 1) din += s;
        else dout += s;
      }
      var sty = "stroke-linecap:round;stroke-width:" + (k > 1200 ? 2.2 : k > 200 ? 3.2 : 5);
      if (din) svgEl("path", { class: "c1", style: sty, d: din }, svg);
      if (dout) svgEl("path", { class: "c2", style: sty, d: dout }, svg);
      svgEl("rect", { x: 10, y: T0, width: S, height: S, class: "ax", fill: "none" }, svg);
      svgEl("path", { class: "c1 thick", d: "M10," + T0 + " A" + S + "," + S + " 0 0 1 " + (10 + S) + "," + (T0 + S) }, svg);
      // the running estimate, with the ±2 standard error band
      var band = pathOf(80, function (u) {
        var n = Math.pow(R, u);
        return [gx(n), gy(Math.PI + (2 * 1.642) / Math.sqrt(n))];
      });
      for (i = 80; i >= 0; i--) {
        var n = Math.pow(R, i / 80);
        band += " L" + gx(n).toFixed(1) + "," + gy(Math.PI - (2 * 1.642) / Math.sqrt(n)).toFixed(1);
      }
      svgEl("path", { class: "fm", d: band + " Z" }, svg);
      svgEl("line", { class: "c3 dash", x1: L1, y1: gy(Math.PI), x2: R1, y2: gy(Math.PI) }, svg);
      text(svg, L1 - 6, gy(Math.PI) + 5, "π", "f3", { "text-anchor": "end", "font-weight": 700 });
      [2, 2.5, 3.5, 4].forEach(function (v) {
        text(svg, L1 - 6, gy(v) + 4, String(v), "ts", { "text-anchor": "end", "font-size": 10 });
      });
      svgEl("line", { class: "ax", x1: L1, y1: T0 + S, x2: R1, y2: T0 + S }, svg);
      svgEl("line", { class: "ax", x1: L1, y1: T0, x2: L1, y2: T0 + S }, svg);
      [1, 10, 100, 1000].forEach(function (q) {
        text(svg, gx(q), T0 + S + 16, String(q), "ts tc");
      });
      text(svg, R1, T0 + S + 16, "darts", "ts", { "text-anchor": "end" });
      if (k) {
        var d = "";
        for (i = 1; i <= k; i = Math.max(i + 1, Math.floor(i * 1.01))) d += (d ? " L" : "M") + gx(i).toFixed(1) + "," + gy((4 * E[i - 1]) / i).toFixed(1);
        svgEl("path", { class: "c1 thick", d: d }, svg);
        svgEl("circle", { cx: gx(k), cy: gy((4 * E[k - 1]) / k), r: 5, class: "f1" }, svg);
      }
      out.textContent = k
        ? E[k - 1] + T(" of ") + k + T(" darts are inside, so π ≈ 4 × ") + E[k - 1] + " / " + k + " = " + fmt((4 * E[k - 1]) / k, 3) + T(". Expected size of the error with this many darts: about ") + fmt(1.642 / Math.sqrt(k), 3) + T(". The grey band shows twice that.")
        : T("No darts yet. The square has area 1 and the blue quarter circle has area π/4.");
    }
    draw();
  });

  // =====================================================================
  // mutual: from an independent table to a dependent one
  // =====================================================================
  window.NBWidgets.register("mutual", function (root) {
    var t = 0;
    var box = H.controls(root);
    motion(box, {
      play: "▶ Let the weather matter",
      label: "strength of the link (1 = the table below)",
      max: 1.4,
      step: 0.01,
      value: 0,
      ms: 5000,
      fmt: function (v) {
        return fmt(v, 2);
      },
      path: ease,
      show: function (v) {
        t = v;
        draw();
      },
    });
    var Wd = 620,
      Hd = 300,
      S = 240,
      L0 = 56,
      T0 = 34;
    var svg = H.makeSvg(root, Wd, Hd, "a square split by weather and umbrella, and the entropy of the weather split into the part explained and the part that remains");
    var out = H.readout(root);
    function lg(v) {
      return v > 0 ? -v * (Math.log(v) / Math.LN2) : 0;
    }
    function draw() {
      clear(svg);
      var ru = 0.093 + 0.147 * t,
        P = [ru, 0.3 - ru, 0.31 - ru, 0.39 + ru];
      var HW = lg(0.3) + lg(0.7),
        I = HW + lg(0.31) + lg(0.69) - P.reduce(function (a, v) {
          return a + lg(v);
        }, 0);
      I = Math.max(0, I);
      [
        [0, 0.3, "rain"],
        [0.3, 0.7, "dry"],
      ].forEach(function (r, i) {
        var y = T0 + r[0] * S,
          h = r[1] * S - (i ? 0 : 2),
          w = (P[2 * i] / r[1]) * S;
        svgEl("rect", { x: L0, y: y, width: Math.max(0, w - 1), height: h, class: "f1", "fill-opacity": 0.65 }, svg);
        svgEl("rect", { x: L0 + w + 1, y: y, width: Math.max(0, S - w - 1), height: h, class: "fm" }, svg);
        text(svg, L0 - 6, y + h / 2 + 4, r[2], "t", { "text-anchor": "end" });
        text(svg, L0 + S + 6, y + h / 2 + 4, Math.round((100 * P[2 * i]) / r[1]) + "%", "f1", { "font-size": 12, "font-weight": 700 });
      });
      svgEl("line", { class: "c2 thick dash", x1: L0 + 0.31 * S, y1: T0 - 6, x2: L0 + 0.31 * S, y2: T0 + S + 6 }, svg);
      text(svg, L0 + 0.31 * S + 6, T0 - 10, "umbrella overall: 31%", "f2", { "font-size": 12 });
      text(svg, L0, T0 + S + 18, "blue: carries an umbrella", "ts");
      var X = 372,
        BW = 230,
        k = BW / HW;
      text(svg, X, 58, "uncertainty about the weather", "tb");
      text(svg, X, 76, "H(W) = " + fmt(HW, 3) + T(" bits"), "ts");
      svgEl("rect", { x: X, y: 86, width: BW, height: 30, class: "fm", rx: 2 }, svg);
      if (I > 0.0005) svgEl("rect", { x: X, y: 86, width: I * k, height: 30, class: "f3", rx: 2 }, svg);
      text(svg, X, 138, T("removed by seeing the umbrella: ") + fmt(I, 3), "f3", { "font-size": 13, "font-weight": 700 });
      text(svg, X, 158, T("still unknown: ") + fmt(HW - I, 3), "ts");
      text(svg, X, 200, T("chance of rain: ") + "30%", "t");
      text(svg, X, 222, T("after seeing an umbrella: ") + Math.round((100 * P[0]) / 0.31) + "%", "t");
      text(svg, X, 244, T("after seeing no umbrella: ") + Math.round((100 * P[1]) / 0.69) + "%", "t");
      out.textContent =
        I < 0.0005
          ? T("Independent: the same share carries an umbrella in both rows, so an umbrella says nothing about the weather. Mutual information is 0.")
          : T("The two rows now split at different places, so an umbrella is a clue about the weather, worth I(W; U) = ") + fmt(I, 3) + T(" bits on average.");
    }
    draw();
  });
})();
