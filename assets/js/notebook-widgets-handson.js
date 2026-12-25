// Interactive figures: hands-on widgets (Part V). Registered with the core in notebook-widgets.js.
// Widgets: vim-motions, seed-variance
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var svgEl = H.svgEl,
    htmlEl = H.htmlEl,
    text = H.text,
    clear = H.clear;
  var T = H.T;

  // ---------- vim-motions ----------
  // A tiny Vim: a few lines of text with a cursor. Click it (or Tab to it), then type Normal-mode keys.
  // Supported: h j k l w b e 0 ^ $ gg G, counts (3w), x, dd, d/c + motion (dw d2w de db d$ cw ce c$), cc,
  // i a A o, Esc, u, Ctrl-r, and the dot command. Keys are read only while the widget has keyboard focus.
  // config: lines (array of strings, ≤ 44 characters each), keys (show on-screen key buttons, default true)
  window.NBWidgets.register("vim-motions", function (root, c) {
    var MAXLEN = 44;
    var START = (c.lines && c.lines.length ? c.lines : [
      "import torch",
      "lr = 3e-4  # learning rate",
      "for step in range(1000):",
      "    loss = model(x, y).mean()",
      "    loss.backward()",
    ]).map(function (s) {
      return String(s).replace(/\t/g, "    ").slice(0, MAXLEN);
    });

    // ----- editor state -----
    var lines, r, col, want, mode, undo, redo, pend, last, msg, lastChange, rec, replaying;
    function reset() {
      lines = START.slice();
      r = 0;
      col = 0;
      want = 0;
      mode = "normal";
      undo = [];
      redo = [];
      pend = newPend();
      last = "";
      msg = T("Click the text (or Tab to it), then type. Try w, then 2w, then dw, then u.");
      lastChange = null;
      rec = null;
      replaying = false;
    }
    function newPend() {
      return { n1: "", op: "", n2: "", g: false, keys: [] };
    }

    // ----- character classes, as Vim's "word" motions see them -----
    // 0 = blank, 1 = punctuation, 2 = keyword character (letter, digit, underscore)
    function cls(ch) {
      if (ch === " " || ch === "\t") return 0;
      return /\w/.test(ch) ? 2 : 1;
    }
    function isWordStart(i, j) {
      var s = lines[i];
      if (s.length === 0) return j === 0; // an empty line counts as a word for w and b
      if (j >= s.length || cls(s[j]) === 0) return false;
      return j === 0 || cls(s[j - 1]) !== cls(s[j]);
    }
    function isWordEnd(i, j) {
      var s = lines[i];
      if (j >= s.length || cls(s[j]) === 0) return false;
      return j === s.length - 1 || cls(s[j + 1]) !== cls(s[j]);
    }
    function before(a, b) {
      return a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]);
    }
    // the first position after p (or before it, dir = -1) where test holds; null if none
    function scan(p, dir, test) {
      var i = p[0],
        j = p[1] + dir;
      while (i >= 0 && i < lines.length) {
        var len = lines[i].length;
        if (dir > 0) {
          for (; j < Math.max(len, 1); j++) if (test(i, j)) return [i, j];
          i++;
          j = 0;
        } else {
          if (j > Math.max(len - 1, 0)) j = Math.max(len - 1, 0);
          for (; j >= 0; j--) if (test(i, j)) return [i, j];
          i--;
          if (i >= 0) j = Math.max(lines[i].length - 1, 0);
        }
      }
      return null;
    }
    function firstNonBlank(i) {
      var m = lines[i].search(/\S/);
      return m < 0 ? 0 : m;
    }
    function lastCol(i) {
      return Math.max(lines[i].length - 1, 0);
    }
    // the number of blanks at the start of a line
    function indent(i) {
      return lines[i].match(/^\s*/)[0].length;
    }

    // ----- motions: return {p: [row, col], incl: inclusive?, line: linewise?} or null when it cannot move -----
    function motion(k, n, forOp) {
      var p = [r, col],
        q,
        k2,
        len = lines[r].length;
      if (k === "h") return col === 0 ? null : { p: [r, Math.max(0, col - n)] };
      if (k === "l") {
        var lim = forOp ? len : lastCol(r);
        return col >= lim ? null : { p: [r, Math.min(lim, col + n)] };
      }
      if (k === "0") return { p: [r, 0] };
      if (k === "^") return { p: [r, firstNonBlank(r)] };
      if (k === "$") {
        if (n > 1 && r === lines.length - 1) return null;
        var rr = Math.min(lines.length - 1, r + n - 1);
        return { p: [rr, lastCol(rr)], incl: true, eol: true };
      }
      if (k === "j" || k === "k") {
        // a count that is too large stops at the first or last line
        var t = Math.max(0, Math.min(lines.length - 1, r + (k === "j" ? n : -n)));
        if (t === r) return null;
        return { p: [t, Math.min(want, lastCol(t))], line: true, keepWant: true };
      }
      if (k === "gg" || k === "G") {
        var row = k === "gg" ? (pendCount() ? n - 1 : 0) : pendCount() ? n - 1 : lines.length - 1;
        row = Math.max(0, Math.min(lines.length - 1, row));
        return { p: [row, firstNonBlank(row)], line: true };
      }
      if (k === "w") {
        for (k2 = 0; k2 < n; k2++) {
          q = scan(p, 1, isWordStart);
          if (!q) {
            // no next word: Vim stops on the last character (or, under an operator, at the end of the text)
            var L = lines.length - 1;
            q = [L, forOp ? lines[L].length : lastCol(L)];
            if (!before(p, q)) return k2 ? { p: p } : null;
            p = q;
            break;
          }
          // under an operator, a w that would jump to the next line stops at the end of this line (an empty line goes whole)
          if (forOp && k2 === n - 1 && q[0] > p[0]) q = lines[p[0]].length ? [p[0], lines[p[0]].length] : [p[0] + 1, 0];
          p = q;
        }
        return { p: p };
      }
      if (k === "b") {
        for (k2 = 0; k2 < n; k2++) {
          q = scan(p, -1, isWordStart);
          if (!q) {
            if (p[0] === 0 && p[1] === 0) {
              if (!forOp || !k2 || lines[0].length) return k2 ? { p: p } : null;
              r = col = 0; // too few words, and the first line is empty: Vim goes there and cancels the operator
              return null;
            }
            q = [0, 0];
          }
          p = q;
        }
        return { p: p };
      }
      if (k === "e" || k === "E_cw") {
        for (k2 = 0; k2 < n; k2++) {
          // cw changes to the end of the current word, even when the cursor is already on its last letter
          if (k === "E_cw" && k2 === 0 && isWordEnd(p[0], p[1])) continue;
          q = scan(p, 1, isWordEnd);
          if (!q) {
            // no further word: Vim goes to the end of the text
            q = [lines.length - 1, lastCol(lines.length - 1)];
            if (!forOp && !before(p, q)) return k2 ? { p: p, incl: true } : null;
            p = q;
            break;
          }
          p = q;
        }
        return { p: p, incl: true };
      }
      return undefined; // not a motion
    }
    var pendCountValue = 0;
    function pendCount() {
      return pendCountValue;
    }

    // ----- changes -----
    function snapshot() {
      return { lines: lines.slice(), r: r, col: col };
    }
    function saveUndo() {
      undo.push(snapshot());
      if (undo.length > 100) undo.shift();
      redo = [];
    }
    function restore(s) {
      lines = s.lines.slice();
      r = Math.min(s.r, lines.length - 1);
      col = Math.min(s.col, lastCol(r));
      want = col;
    }
    // delete from a (inclusive) to b (exclusive), both [row, col]
    function delRange(a, b) {
      lines.splice(a[0], b[0] - a[0] + 1, lines[a[0]].slice(0, a[1]) + lines[b[0]].slice(b[1]));
      r = a[0];
      col = a[1];
    }
    function clampNormal() {
      r = Math.max(0, Math.min(r, lines.length - 1));
      col = Math.max(0, Math.min(col, lastCol(r)));
    }

    var NAMES = {
      h: "left",
      j: "down a line",
      k: "up a line",
      l: "right",
      w: "to the start of the next word",
      b: "back to the start of a word",
      e: "to the end of the word",
      "0": "to column 0",
      "^": "to the first non-blank character",
      $: "to the end of the line",
      gg: "to the first line (or line N with a count)",
      G: "to the last line (or line N with a count)",
    };
    var OPS = { d: "delete", c: "change = delete, then Insert mode" };
    function plural(n, word) {
      return n + " " + T(word + (n === 1 ? "" : "s"));
    }

    // run one complete Normal-mode command; returns true if it changed the text
    function runNormal(k, p) {
      var n1 = p.n1 ? parseInt(p.n1, 10) : 0,
        n2 = p.n2 ? parseInt(p.n2, 10) : 0;
      var counted = n1 || n2;
      var n = (n1 || 1) * (n2 || 1);
      pendCountValue = counted ? n : 0;
      var shown = p.keys.join("");
      var cnt = counted ? T(" + count ") + n : "";
      var m, len, i;

      if (p.op) {
        var opName = T(OPS[p.op]);
        if (k === p.op) {
          // dd / cc: whole lines
          saveUndo();
          var cntL = Math.min(n, lines.length - r);
          if (p.op === "d") {
            lines.splice(r, cntL);
            if (!lines.length) lines = [""];
            r = Math.min(r, lines.length - 1);
            col = firstNonBlank(r);
            want = col;
            last = shown + T(" = delete ") + plural(cntL, "line") + T(" (an operator typed twice acts on whole lines)");
          } else {
            lines.splice(r, cntL, "");
            col = 0;
            startInsert();
            last = shown + T(" = change ") + plural(cntL, "line") + T(": they are cleared and you are in Insert mode");
          }
          return true;
        }
        var mk = k;
        if (p.op === "c" && k === "w" && lines[r].length && cls(lines[r][col] || " ") !== 0) mk = "E_cw";
        if (k === "j" || k === "k" || k === "gg" || k === "G") {
          msg = T("Line-wise operator motions (dj, dG ...) are not in this small widget.");
          return false;
        }
        m = motion(mk, n, true);
        if (m === undefined) {
          msg = "‘" + k + T("’ is not a motion this widget knows; the operator was cancelled.");
          return false;
        }
        // ch in the first column and cl on an empty line delete nothing, but still start Insert mode
        if (m === null && p.op === "c" && (k === "h" || k === "l")) m = { p: [r, col] };
        if (m === null) {
          msg = shown + T(": the motion cannot move from here, so nothing was changed.");
          return false;
        }
        var a = [r, col],
          b = m.p.slice();
        if (before(b, a)) {
          var tmp = a;
          a = b;
          b = tmp;
        } else if (m.incl) b[1] += 1;
        if (m.eol && lines[b[0]].length === 0) b[1] = 0;
        // Two rules of Vim for ranges that cross lines. An exclusive motion that ends in the first column takes in only the
        // line before (:help exclusive-linewise), and d acts on whole lines if only blanks are left around the range (:help d-special).
        var whole = false;
        if (!m.incl && b[0] > a[0] && b[1] === 0) {
          b = [b[0] - 1, lines[b[0] - 1].length];
          whole = a[1] <= indent(a[0]);
        }
        if (p.op === "d" && b[0] > a[0] && a[1] <= indent(a[0]) && !/\S/.test(lines[b[0]].slice(b[1]))) whole = true;
        r = a[0]; // u later puts the cursor at the start of the range, also after a backward motion
        col = a[1];
        saveUndo();
        if (whole) {
          lines.splice(a[0], b[0] - a[0] + 1);
          if (p.op === "c" || !lines.length) lines.splice(a[0], 0, "");
          r = Math.min(a[0], lines.length - 1);
          col = firstNonBlank(r);
        } else delRange(a, b);
        var mName = mk === "E_cw" ? T("w (cw changes to the end of the word, like ce)") : k + " (" + T(NAMES[k]) + ")";
        last = shown + T(" = operator ") + p.op + " (" + opName + ")" + cnt + T(" + motion ") + mName;
        if (p.op === "c") startInsert();
        else clampNormal();
        want = col;
        return true;
      }

      if (k === "x") {
        len = lines[r].length;
        if (!len) {
          msg = T("x: the line is empty, nothing to delete.");
          return false;
        }
        saveUndo();
        var cx = Math.min(n, len - col);
        lines[r] = lines[r].slice(0, col) + lines[r].slice(col + cx);
        clampNormal();
        want = col;
        last = shown + T(" = delete ") + plural(cx, "character") + T(" under the cursor");
        return true;
      }
      if (k === "i" || k === "a" || k === "A" || k === "o" || k === "I") {
        saveUndo();
        if (k === "a" && lines[r].length) col += 1;
        if (k === "A") col = lines[r].length;
        if (k === "I") col = firstNonBlank(r);
        if (k === "o") {
          lines.splice(r + 1, 0, "");
          r += 1;
          col = 0;
        }
        startInsert();
        last =
          shown +
          " = " +
          T(
            {
              i: "insert before the cursor",
              a: "append after the cursor",
              A: "append at the end of the line",
              I: "insert before the first non-blank",
              o: "open a new line below",
            }[k]
          ) +
          T(". Type, then Esc");
        return true;
      }

      m = motion(k, n, false);
      if (m === undefined) {
        msg =
          "‘" + k + T("’ is not in this small widget. It knows h j k l w b e 0 ^ $ gg G, counts, x, dd, d/c + motion, cc, i a A I o, Esc, u, Ctrl-r and the dot.");
        return false;
      }
      if (m === null) {
        msg = shown + T(": cannot move further that way.");
        last = shown + " = " + T(NAMES[k]);
        return false;
      }
      r = m.p[0];
      col = Math.max(0, m.p[1]);
      clampNormal();
      if (k === "$") want = Infinity;
      else if (!m.keepWant) want = col;
      last = shown + " = " + (counted && k !== "gg" && k !== "G" ? T("count ") + n + " + " : "") + T("motion ") + k + ": " + T(NAMES[k]) + (counted && k !== "gg" && k !== "G" ? ", " + n + T(" times") : "");
      return false;
    }

    function startInsert() {
      mode = "insert";
      if (!replaying) msg = T("-- INSERT -- type text, Backspace, Enter; Esc returns to Normal mode.");
    }

    // ----- key dispatch -----
    function key(k) {
      msg = "";
      if (mode === "insert") return insertKey(k);
      if (k === "Escape") {
        if (pend.keys.length) msg = T("Esc cancelled ‘") + pend.keys.join("") + "’.";
        else last = T("Esc = already in Normal mode (Vim just beeps)");
        pend = newPend();
        return;
      }
      if (k === "u" && !pend.keys.length) {
        if (!undo.length) msg = T("u: already at the oldest change.");
        else {
          redo.push(snapshot());
          restore(undo.pop());
          last = T("u = undo the last change");
        }
        return;
      }
      if (k === "Ctrl-r" && !pend.keys.length) {
        if (!redo.length) msg = T("Ctrl-r: nothing to redo.");
        else {
          undo.push(snapshot());
          restore(redo.pop());
          last = T("Ctrl-r = redo");
        }
        return;
      }
      if (k === "." && !pend.op) {
        if (!lastChange) {
          msg = T(".: no change to repeat yet.");
          pend = newPend();
          return;
        }
        var count = pend.n1;
        var seq = (count ? count.split("") : lastChange.count ? String(lastChange.count).split("") : []).concat(
          lastChange.body
        );
        pend = newPend();
        replaying = true;
        seq.forEach(key);
        replaying = false;
        last = T(". = repeat the last change (") + seq.join("").replace("Escape", "") + ")";
        msg = "";
        return;
      }
      pend.keys.push(k);
      if (/^[0-9]$/.test(k) && !pend.g && (k !== "0" || (pend.op ? pend.n2 : pend.n1))) {
        if (pend.op) pend.n2 += k;
        else pend.n1 += k;
        return;
      }
      if (k === "g") {
        if (!pend.g) {
          pend.g = true;
          return;
        }
        k = "gg";
      } else if (pend.g) {
        msg = "‘g" + k + T("’ is not in this widget (only gg).");
        pend = newPend();
        return;
      }
      if (!pend.op && (k === "d" || k === "c")) {
        pend.op = k;
        return;
      }
      var p = pend;
      pend = newPend();
      // the keys without their counts, for the dot command
      var body = p.keys.slice(p.n1.length);
      if (p.op) body = [p.op].concat(p.keys.slice(p.n1.length + 1 + p.n2.length));
      var changed = runNormal(k, p);
      if (changed) {
        var tot = (p.n1 ? parseInt(p.n1, 10) : 1) * (p.n2 ? parseInt(p.n2, 10) : 1);
        rec = { count: p.n1 || p.n2 ? tot : 0, body: body };
        if (mode === "normal") {
          lastChange = rec;
          rec = null;
        }
      }
    }

    function insertKey(k) {
      var s = lines[r];
      if (k === "Escape") {
        mode = "normal";
        col = Math.max(0, col - 1);
        clampNormal();
        want = col;
        if (rec) {
          rec.body = rec.body.concat(["Escape"]);
          lastChange = rec;
          rec = null;
        }
        last = T("Esc = back to Normal mode (the cursor steps back one character, as in Vim)");
        return;
      }
      if (k === "Backspace") {
        if (col > 0) {
          lines[r] = s.slice(0, col - 1) + s.slice(col);
          col -= 1;
        }
      } else if (k === "Enter") {
        if (lines.length >= 9) {
          msg = T("This small widget keeps at most 9 lines.");
          return;
        }
        lines.splice(r, 1, s.slice(0, col), s.slice(col));
        r += 1;
        col = 0;
      } else if (k.length === 1) {
        if (s.length >= MAXLEN) {
          msg = T("This small widget keeps lines under ") + MAXLEN + T(" characters.");
          return;
        }
        lines[r] = s.slice(0, col) + k + s.slice(col);
        col += 1;
      } else return;
      if (rec) rec.body = rec.body.concat([k]);
    }

    // ----- drawing -----
    var CW = 11,
      LH = 24,
      X0 = 34,
      Y0 = 12,
      W = 540;
    var pad = htmlEl("div", { tabindex: "0", role: "textbox", "aria-label": T("A tiny Vim editor: focus it and type Vim keys"), style: "outline-offset: 2px; border-radius: 0.3rem;" }, root);
    var svg = H.makeSvg(pad, W, 200, "Lines of text with a Vim cursor");
    var keysBox = null;
    if (c.keys !== false) {
      keysBox = H.controls(root);
      keysBox.className += " nbw-buttons";
      [
        ["h", ["h"]],
        ["j", ["j"]],
        ["k", ["k"]],
        ["l", ["l"]],
        ["w", ["w"]],
        ["b", ["b"]],
        ["e", ["e"]],
        ["0", ["0"]],
        ["$", ["$"]],
        ["x", ["x"]],
        ["dd", ["d", "d"]],
        ["dw", ["d", "w"]],
        ["cw", ["c", "w"]],
        ["i", ["i"]],
        ["Esc", ["Escape"]],
        ["u", ["u"]],
        [".", ["."]],
      ].forEach(function (kb) {
        H.button(keysBox, kb[0], function () {
          kb[1].forEach(key);
          draw();
          try {
            pad.focus();
          } catch (e) {}
        });
      });
    }
    var tools = H.controls(root);
    tools.className += " nbw-buttons";
    H.button(tools, "Reset", function () {
      reset();
      draw();
    });
    var out = H.readout(root);
    var focused = false;

    function draw() {
      clear(svg);
      var nl = lines.length;
      var Hh = Y0 + nl * LH + 34;
      svg.setAttribute("viewBox", "0 0 " + W + " " + Hh);
      svg.setAttribute("height", Hh);
      svgEl("rect", { class: focused ? "c1" : "cm dash", x: 2, y: 2, width: W - 4, height: Hh - 4, rx: 6 }, svg);
      var mono = "font-family: var(--global-code-font, monospace); font-size: 15px;";
      for (var i = 0; i < nl; i++) {
        var y = Y0 + i * LH;
        text(svg, X0 - 10, y + 17, String(i + 1), "ts", { "text-anchor": "end" });
        if (i === r) {
          var cx = X0 + col * CW;
          if (mode === "insert") svgEl("rect", { class: "f2", x: cx - 1, y: y + 2, width: 2.5, height: LH - 4 }, svg);
          else svgEl("rect", { class: "f1", x: cx, y: y + 2, width: CW, height: LH - 4, "fill-opacity": focused ? 0.45 : 0.25 }, svg);
        }
        var s = lines[i];
        for (var j = 0; j < s.length; j++) {
          if (s[j] === " ") continue;
          text(svg, X0 + j * CW + CW / 2, y + 17, s[j], "t tc", { style: mono });
        }
      }
      var yb = Y0 + nl * LH + 20;
      svgEl("line", { class: "grid", x1: 8, y1: yb - 16, x2: W - 8, y2: yb - 16 }, svg);
      text(svg, 12, yb, mode === "insert" ? "-- INSERT --" : focused ? "NORMAL" : "click here to type", mode === "insert" ? "tb" : "ts");
      text(svg, W - 120, yb, pend.keys.join(""), "tb", { style: mono });
      text(svg, W - 12, yb, r + 1 + "," + (col + 1), "ts", { "text-anchor": "end" });
      out.textContent = (last ? T("Last command: ") + last + ". " : "") + (msg || "");
    }

    var KEYMAP = { Esc: "Escape" };
    pad.addEventListener("keydown", function (e) {
      if (e.altKey || e.metaKey) return;
      var k = KEYMAP[e.key] || e.key;
      if (e.ctrlKey) {
        if (k === "r" || k === "R") k = "Ctrl-r";
        else if (k === "[") k = "Escape";
        else return;
      }
      if (k === "Tab") return; // keep Tab for moving focus
      if (k.length !== 1 && ["Escape", "Backspace", "Enter", "Ctrl-r"].indexOf(k) < 0) return;
      e.preventDefault();
      key(k);
      draw();
    });
    pad.addEventListener("focus", function () {
      focused = true;
      draw();
    });
    pad.addEventListener("blur", function () {
      focused = false;
      draw();
    });
    pad.addEventListener("mousedown", function () {
      try {
        pad.focus();
      } catch (e) {}
    });

    reset();
    draw();
    // for tests: feed keys programmatically
    root.nbVimKeys = function (ks) {
      ks.forEach(key);
      draw();
      return { lines: lines.slice(), r: r, col: col, mode: mode };
    };
  });
  // ---------- seed-variance: two methods, a true gap and seed noise ----------
  // Student t and normal tails for the tests and intervals.
  function lgamma(x) {
    var cof = [
      0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012,
      9.9843695780195716e-6, 1.5056327351493116e-7,
    ];
    if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lgamma(1 - x);
    x -= 1;
    var a = cof[0],
      t = x + 7.5;
    for (var i = 1; i < 9; i++) a += cof[i] / (x + i);
    return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
  }
  // continued fraction of the regularized incomplete beta function (Numerical Recipes, betacf)
  function betacf(a, b, x) {
    var qab = a + b,
      qap = a + 1,
      qam = a - 1,
      c = 1,
      d = 1 - (qab * x) / qap;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    d = 1 / d;
    var h = d;
    for (var m = 1; m <= 300; m++) {
      var m2 = 2 * m,
        aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
      d = 1 + aa * d;
      if (Math.abs(d) < 1e-300) d = 1e-300;
      c = 1 + aa / c;
      if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      h *= d * c;
      aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
      d = 1 + aa * d;
      if (Math.abs(d) < 1e-300) d = 1e-300;
      c = 1 + aa / c;
      if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d;
      var del = d * c;
      h *= del;
      if (Math.abs(del - 1) < 3e-12) break;
    }
    return h;
  }
  function ibeta(a, b, x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    var bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    return x < (a + 1) / (a + b + 2) ? (bt * betacf(a, b, x)) / a : 1 - (bt * betacf(b, a, 1 - x)) / b;
  }
  // two-sided p-value of a t statistic with df degrees of freedom
  function tP2(t, df) {
    return ibeta(df / 2, 0.5, df / (df + t * t));
  }
  // t quantile for a 95% interval, t_{df, 0.975}
  function tCrit(df) {
    var lo = 0,
      hi = 200;
    for (var i = 0; i < 60; i++) {
      var mid = (lo + hi) / 2;
      if (tP2(mid, df) > 0.05) lo = mid;
      else hi = mid;
    }
    return (lo + hi) / 2;
  }
  function Phi(x) {
    // Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7
    var z = Math.abs(x) / Math.SQRT2,
      t = 1 / (1 + 0.3275911 * z);
    var erfc = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
    return x >= 0 ? 1 - erfc / 2 : erfc / 2;
  }
  function gauss(r) {
    var u = 1 - r(),
      v = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  function meanSd(x) {
    var n = x.length,
      m = 0,
      s = 0;
    x.forEach(function (v) {
      m += v;
    });
    m /= n;
    x.forEach(function (v) {
      s += (v - m) * (v - m);
    });
    return { m: m, v: n > 1 ? s / (n - 1) : NaN };
  }

  // config: gap (true B − A in points), sd (seed-to-seed standard deviation), seeds (per method), rho (correlation of A and B on the same seed)
  window.NBWidgets.register("seed-variance", function (root, c) {
    var gap = c.gap >= 0 ? c.gap : 0.4,
      sd = c.sd > 0 ? c.sd : 0.35,
      n = c.seeds >= 1 ? Math.min(30, Math.round(c.seeds)) : 3,
      rho = c.rho >= 0 ? Math.min(0.95, c.rho) : 0,
      run = 0;
    var MU = 85,
      EXPS = 2000;
    var box = H.controls(root);
    function f2(v) {
      return v.toFixed(2);
    }
    H.slider(box, {
      label: "true gap B − A (points)",
      min: 0,
      max: 1.5,
      step: 0.05,
      value: gap,
      fmt: f2,
      oninput: function (v) {
        gap = v;
        draw();
      },
    });
    H.slider(box, {
      label: "seed-to-seed s.d. σ",
      min: 0.05,
      max: 1.5,
      step: 0.05,
      value: sd,
      fmt: f2,
      oninput: function (v) {
        sd = v;
        draw();
      },
    });
    H.slider(box, {
      label: "seeds per method",
      min: 1,
      max: 30,
      step: 1,
      value: n,
      oninput: function (v) {
        n = v;
        draw();
      },
    });
    H.slider(box, {
      label: "correlation of A and B on the same seed ρ",
      min: 0,
      max: 0.95,
      step: 0.05,
      value: rho,
      fmt: f2,
      oninput: function (v) {
        rho = v;
        draw();
      },
    });
    var btns = htmlEl("div", { class: "nbw-ctl nbw-buttons" }, box);
    H.button(btns, "Run the experiment again", function () {
      run++;
      draw();
    });
    var Wd = 540,
      Hd = 270;
    var svg = H.makeSvg(root, Wd, Hd, "seeds of two methods, and the difference of their means over many repeated experiments");
    var out = H.readout(root);
    // one experiment: n seeds of A and of B
    function experiment(r) {
      var a = [],
        b = [],
        sr = Math.sqrt(rho),
        si = Math.sqrt(1 - rho);
      for (var i = 0; i < n; i++) {
        var u = gauss(r);
        a.push(MU + sd * (sr * u + si * gauss(r)));
        b.push(MU + gap + sd * (sr * u + si * gauss(r)));
      }
      return { a: a, b: b };
    }
    function draw() {
      clear(svg);
      var ex = experiment(H.rng(9001 + 7 * run)),
        A = meanSd(ex.a),
        B = meanSd(ex.b);
      var tc = n > 1 ? tCrit(n - 1) : NaN;
      // ----- left: this experiment -----
      var lo = MU - 3.2 * sd,
        hi = MU + gap + 3.2 * sd,
        py0 = 30,
        py1 = 220;
      function Y(v) {
        return py1 - ((v - lo) / (hi - lo)) * (py1 - py0);
      }
      text(svg, 125, 16, "one experiment (accuracy, %)", "tb tc", { "font-size": 12 });
      var step = Math.pow(10, Math.floor(Math.log(hi - lo) / Math.LN10)) / 2;
      if ((hi - lo) / step > 8) step *= 2;
      for (var g = Math.ceil(lo / step) * step; g <= hi; g += step) {
        svgEl("line", { class: "grid", x1: 46, y1: Y(g), x2: 220, y2: Y(g) }, svg);
        text(svg, 40, Y(g) + 4, g.toFixed(step < 0.1 ? 2 : 1), "ts", { "text-anchor": "end" });
      }
      var xa = 80,
        xb = 182,
        jw = Math.min(5, 36 / Math.max(1, n - 1));
      for (var i = 0; i < n; i++) {
        var dx = (i - (n - 1) / 2) * jw;
        if (rho > 0) svgEl("line", { class: "cm thin", x1: xa + dx, y1: Y(ex.a[i]), x2: xb + dx, y2: Y(ex.b[i]) }, svg);
      }
      for (i = 0; i < n; i++) {
        dx = (i - (n - 1) / 2) * jw;
        svgEl("circle", { cx: xa + dx, cy: Y(ex.a[i]), r: 3, class: "f1", "fill-opacity": 0.75 }, svg);
        svgEl("circle", { cx: xb + dx, cy: Y(ex.b[i]), r: 3, class: "f2", "fill-opacity": 0.75 }, svg);
      }
      [
        [xa, A, "c1"],
        [xb, B, "c2"],
      ].forEach(function (it) {
        var x = it[0] + 30,
          s = it[1];
        svgEl("line", { class: it[2] + " thick", x1: x - 7, y1: Y(s.m), x2: x + 7, y2: Y(s.m) }, svg);
        if (n > 1) {
          var h = (tc * Math.sqrt(s.v)) / Math.sqrt(n);
          svgEl("line", { class: it[2], x1: x, y1: Y(Math.min(hi + 10, s.m + h)), x2: x, y2: Y(Math.max(lo - 10, s.m - h)) }, svg);
        }
      });
      text(svg, xa + 12, 240, "method A", "t tc");
      text(svg, xb + 12, 240, "method B", "t tc");
      text(svg, xa + 12, 256, A.m.toFixed(2), "ts tc");
      text(svg, xb + 12, 256, B.m.toFixed(2), "ts tc");
      // ----- right: many repeated experiments -----
      var rs = H.rng(424242),
        dms = [],
        worse = 0,
        sigU = 0,
        sigP = 0;
      var tcP = tc;
      for (var k = 0; k < EXPS; k++) {
        var e = experiment(rs),
          a = meanSd(e.a),
          b = meanSd(e.b),
          dm = b.m - a.m;
        dms.push(dm);
        if (dm < 0) worse++;
        if (n > 1) {
          var va = a.v / n,
            vb = b.v / n,
            se = Math.sqrt(va + vb);
          var df = ((va + vb) * (va + vb)) / ((va * va + vb * vb) / (n - 1));
          if (se > 0 && dm > 0 && tP2(dm / se, df) < 0.05) sigU++;
          var d = e.b.map(function (v, j) {
            return v - e.a[j];
          });
          var ds = meanSd(d),
            sed = Math.sqrt(ds.v / n);
          if (sed > 0 && ds.m > 0 && ds.m / sed > tcP) sigP++;
        }
      }
      var half = 3.5 * sd * Math.SQRT2,
        hx0 = Math.min(gap - half, -0.1 * half),
        hx1 = gap + half,
        nb = 40,
        bw = (hx1 - hx0) / nb;
      hx0 = Math.floor(hx0 / bw) * bw;
      var bins = [];
      for (k = 0; k < nb + 1; k++) bins.push(0);
      dms.forEach(function (v) {
        var j = Math.floor((v - hx0) / bw);
        if (j >= 0 && j <= nb) bins[j]++;
      });
      var gx0 = 268,
        gx1 = 530,
        gy1 = 220,
        gy0 = 36;
      function GX(v) {
        return gx0 + ((v - hx0) / (bw * (nb + 1))) * (gx1 - gx0);
      }
      var sdm = sd * Math.sqrt((2 * (1 - rho)) / n);
      var peak = Math.max(Math.max.apply(null, bins), (EXPS * bw) / (sdm * Math.sqrt(2 * Math.PI)));
      function GY(cnt) {
        return gy1 - (cnt / peak) * (gy1 - gy0);
      }
      text(svg, 399, 16, tr2(EXPS), "tb tc", { "font-size": 12 });
      bins.forEach(function (cnt, j) {
        var x = hx0 + j * bw;
        if (cnt > 0)
          svgEl(
            "rect",
            {
              x: GX(x) + 0.5,
              y: GY(cnt),
              width: Math.max(0.5, GX(x + bw) - GX(x) - 1),
              height: gy1 - GY(cnt),
              class: x + bw / 2 < 0 ? "f2" : "f1",
              "fill-opacity": 0.55,
            },
            svg
          );
      });
      var dpath = "";
      for (var xs = hx0; xs <= hx0 + bw * (nb + 1) + 1e-9; xs += bw / 4) {
        var dens = (EXPS * bw * Math.exp(-0.5 * Math.pow((xs - gap) / sdm, 2))) / (sdm * Math.sqrt(2 * Math.PI));
        dpath += (dpath ? " L" : "M") + GX(xs).toFixed(1) + "," + Math.max(gy0 - 4, GY(dens)).toFixed(1);
      }
      svgEl("path", { d: dpath, class: "cm dash" }, svg);
      svgEl("line", { class: "ax", x1: gx0, y1: gy1, x2: gx1, y2: gy1 }, svg);
      svgEl("line", { class: "c2 thick", x1: GX(0), y1: gy0 - 15, x2: GX(0), y2: gy1 }, svg);
      text(svg, GX(0) - 4, gy0 - 6, "A ahead", "ts", { "text-anchor": "end" });
      text(svg, GX(0) + 4, gy0 - 6, "B ahead", "ts");
      var tstep = Math.pow(10, Math.floor(Math.log(hx1 - hx0) / Math.LN10));
      if ((hx1 - hx0) / tstep < 4) tstep /= 2;
      for (var tv = Math.ceil(hx0 / tstep) * tstep; tv <= hx0 + bw * (nb + 1); tv += tstep) {
        svgEl("line", { class: "ax", x1: GX(tv), y1: gy1, x2: GX(tv), y2: gy1 + 4 }, svg);
        text(
          svg,
          GX(tv),
          gy1 + 16,
          (tv > 1e-9 ? "+" : "") + (Math.abs(tv) < 1e-9 ? "0" : tv.toFixed(tstep < 0.1 ? 2 : 1)).replace("-", "−"),
          "ts tc"
        );
      }
      text(svg, (gx0 + gx1) / 2, 248, "difference of the means, B − A (points)", "ts tc");
      // ----- readout -----
      var theory = Phi(-gap / sdm);
      var msg =
        T("This experiment (") +
        n +
        T(n === 1 ? " seed each" : " seeds each") +
        "): A " +
        A.m.toFixed(2) +
        (n > 1 ? " ± " + ((tc * Math.sqrt(A.v)) / Math.sqrt(n)).toFixed(2) : "") +
        ", B " +
        B.m.toFixed(2) +
        (n > 1 ? " ± " + ((tc * Math.sqrt(B.v)) / Math.sqrt(n)).toFixed(2) : "") +
        (n > 1 ? T(" (mean ± 95% confidence interval, t = ") + tc.toFixed(3) + ")" : T(" (one seed: no error bar is possible)")) +
        ". ";
      if (gap > 0)
        msg +=
          T("Over ") +
          commas(EXPS) +
          T(" repeated experiments the worse method A comes out ahead in ") +
          H.pct(worse / EXPS) +
          T(" of them (in theory Φ(−δ / (σ√(2(1 − ρ)/n))) = ") +
          H.pct(theory) +
          ")";
      else msg += T("There is no real difference, so each method comes out ahead in about half of the ") + commas(EXPS) + T(" repeated experiments");
      if (n > 1)
        msg +=
          T(gap > 0 ? "; a t-test at p < 0.05 finds B better in " : "; a t-test at p < 0.05 still declares B better in ") +
          H.pct(sigU / EXPS) +
          T(" unpaired (Welch) and ") +
          H.pct(sigP / EXPS) +
          T(" paired by seed") +
          (gap > 0 ? "" : T(", all false positives")) +
          ".";
      else msg += T("; with one seed per method no test is possible.");
      if (gap > 0) {
        var nU = (15.7 * sd * sd) / (gap * gap),
          nP = (7.84 * 2 * sd * sd * (1 - rho)) / (gap * gap);
        msg +=
          T(" For 80% power you need about 15.7σ²/δ² = ") +
          (nU < 1000 ? Math.ceil(nU) : "> 1000") +
          T(" seeds per method unpaired, or 7.8σ_d²/δ² = ") +
          (nP < 1000 ? Math.max(2, Math.ceil(nP)) : "> 1000") +
          T(
            " paired, where σ_d² = 2σ²(1 − ρ) is the variance of a per-seed difference (normal approximation, optimistic when only a few seeds are needed)."
          );
      }
      out.textContent = msg;
    }
    function commas(v) {
      return String(Math.round(v)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
    }
    function tr2(k) {
      return commas(k) + T(" repeated experiments");
    }
    draw();
  });
})();
