// Interactive figures: a practice terminal (Linux notes). Registered with the core in notebook-widgets.js.
// Widgets: terminal
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var htmlEl = H.htmlEl,
    clear = H.clear;

  // ---------- small utilities ----------
  function pad(s, n, right) {
    s = String(s);
    while (s.length < n) s = right ? s + " " : " " + s;
    return s;
  }
  function two(n) {
    return n < 10 ? "0" + n : String(n);
  }
  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  // The simulated clock: a fixed morning, so the widget looks the same on every visit.
  var T0 = Date.UTC(2026, 11, 6, 10, 20, 0);
  function lsTime(ms) {
    var d = new Date(ms);
    return MONTHS[d.getUTCMonth()] + " " + pad(d.getUTCDate(), 2) + " " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes());
  }
  function human(n) {
    if (n < 1024) return String(n);
    var u = ["K", "M", "G", "T"];
    var i = -1;
    while (n >= 1024 && i < u.length - 1) {
      n /= 1024;
      i++;
    }
    return (n < 10 ? (Math.ceil(n * 10) / 10).toFixed(1) : String(Math.ceil(n))) + u[i];
  }
  function lines(s) {
    // split text into lines, dropping the empty string after a final newline
    if (s === "" || s === null || s === undefined) return [];
    var a = s.split("\n");
    if (a[a.length - 1] === "") a.pop();
    return a;
  }
  function globRe(p) {
    var r = "^";
    for (var i = 0; i < p.length; i++) {
      var ch = p[i];
      if (ch === "*") r += "[^/]*";
      else if (ch === "?") r += "[^/]";
      else if (ch === "[") {
        var j = p.indexOf("]", i + 1);
        if (j > i) {
          var cls = p.slice(i + 1, j).replace(/^!/, "^").replace(/\\/g, "\\\\");
          r += "[" + cls + "]";
          i = j;
        } else r += "\\[";
      } else r += ch.replace(/[.+^${}()|\\\/]/g, "\\$&");
    }
    return new RegExp(r + "$");
  }

  // ---------- the in-memory filesystem ----------
  // A node is {type: "d" | "f" | "l", mode, owner, mtime, kids (dir), content (file), size (fake size), target (link)}.
  var HOME = "/home/alice";
  function mkNode(type, opts) {
    opts = opts || {};
    var n = { type: type, mode: opts.mode || (type === "d" ? "rwxr-xr-x" : type === "l" ? "rwxrwxrwx" : "rw-r--r--"), owner: opts.owner || "alice", mtime: opts.mtime || T0 - 3600 * 1000 };
    if (type === "d") n.kids = {};
    if (type === "f") {
      n.content = opts.content || "";
      if (opts.size !== undefined) n.size = opts.size;
    }
    if (type === "l") n.target = opts.target;
    return n;
  }
  function nodeSize(n) {
    if (n.type === "d") return 4096;
    if (n.type === "l") return n.target.length;
    return n.size !== undefined ? n.size : n.content.length;
  }

  function trainLog() {
    // 5 epochs of 5 training steps and one validation line; one step hits a NaN loss.
    var loss = [
      ["2.4176", "2.1135", "1.8403", "1.6164", "1.4920"],
      ["1.3503", "1.2304", "1.1433", "1.0445", "0.9921"],
      ["0.9618", "0.8894", "nan", "0.7916", "0.7616"],
      ["0.7204", "0.6984", "0.6659", "0.6348", "0.6102"],
      ["0.5981", "0.5733", "0.5520", "0.5398", "0.5214"],
    ];
    var val = [
      ["0.9820", "0.6412"],
      ["0.7714", "0.7290"],
      ["0.7031", "0.7521"],
      ["0.6810", "0.7703"],
      ["0.6955", "0.7688"],
    ];
    var lr = ["3.0e-04", "3.0e-04", "3.0e-04", "2.1e-04", "9.0e-05"];
    var t = Date.UTC(2026, 11, 6, 9, 0, 0);
    var out = [];
    function stamp(dt) {
      t += dt * 1000;
      var d = new Date(t);
      return "[2026-12-06 " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()) + "]";
    }
    var step = 0;
    for (var e = 0; e < 5; e++) {
      for (var s = 0; s < 5; s++) {
        step += 100;
        out.push(stamp(37) + " train epoch=" + (e + 1) + " step=" + step + " loss=" + loss[e][s] + " lr=" + lr[e]);
      }
      out.push(stamp(20) + " val epoch=" + (e + 1) + " loss=" + val[e][0] + " val_acc=" + val[e][1]);
    }
    return out.join("\n") + "\n";
  }

  var DEFAULT_FILES = {
    "/etc/hostname": "gpu01\n",
    "/etc/os-release": 'NAME="Ubuntu"\nVERSION="22.04.4 LTS (Jammy Jellyfish)"\nID=ubuntu\n',
    "/home/alice/.bashrc":
      "# ~/.bashrc: read by every interactive bash\n" +
      "export PATH=$HOME/.local/bin:$PATH\n" +
      "export HF_HOME=/mnt/shared/hf_cache\n" +
      "alias ll='ls -alh'\n" +
      "alias gpu='nvidia-smi'\n" +
      "PS1='\\u@\\h:\\w\\$ '\n",
    "/home/alice/notes.txt": "TODO\n- check why step 1300 loss went nan\n- try lr 1e-4 with warmup\n- ask about GPU 1 (who is using it?)\n- clean up old checkpoints\n",
    "/home/alice/projects/vit/train.py":
      "import yaml\nimport torch\nfrom model import VisionTransformer\n\n" +
      "cfg = yaml.safe_load(open('config.yaml'))\n" +
      "model = VisionTransformer(image_size=cfg['image_size']).cuda()\n" +
      "opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'])\n\n" +
      "for epoch in range(1, cfg['epochs'] + 1):\n" +
      "    for step, (x, y) in enumerate(loader):\n" +
      "        loss = torch.nn.functional.cross_entropy(model(x), y)\n" +
      "        opt.zero_grad()\n        loss.backward()\n        opt.step()\n" +
      "    torch.save(model.state_dict(), f'checkpoints/epoch_{epoch:02d}.pt')\n",
    "/home/alice/projects/vit/config.yaml":
      "model: vit_base_patch16\nimage_size: 224\nlr: 3e-4\nbatch_size: 128\nepochs: 5\nweight_decay: 0.05\nwarmup_steps: 500\ndata_dir: ~/data\ndebug: true\n",
    "/home/alice/projects/vit/README.md":
      "# vit\n\nTrain a small Vision Transformer on CIFAR-10.\n\n    python train.py            # reads config.yaml\n    tail -f logs/train.log     # watch progress\n\nCheckpoints go to checkpoints/, one per epoch.\n",
    "/home/alice/projects/vit/logs/train.log": trainLog(),
  };

  function buildFS(extra) {
    var root = mkNode("d", { owner: "root" });
    var fs = { root: root };
    function dir(p, opts) {
      var parts = p.split("/").filter(Boolean);
      var n = root;
      for (var i = 0; i < parts.length; i++) {
        if (!n.kids[parts[i]]) n.kids[parts[i]] = mkNode("d", opts);
        n = n.kids[parts[i]];
      }
      return n;
    }
    function put(p, node) {
      var i = p.lastIndexOf("/");
      dir(p.slice(0, i) || "/", {}).kids[p.slice(i + 1)] = node;
    }
    var r = { owner: "root" };
    ["/bin", "/dev", "/etc", "/usr", "/usr/bin", "/var", "/var/log", "/mnt", "/mnt/shared", "/mnt/shared/datasets", "/home"].forEach(function (d) {
      dir(d, r);
    });
    dir("/tmp", { owner: "root", mode: "rwxrwxrwt" });
    dir("/mnt/shared/datasets/cifar10/train", r);
    dir("/mnt/shared/datasets/cifar10/test", r);
    for (var b = 1; b <= 5; b++) put("/mnt/shared/datasets/cifar10/train/data_batch_" + b, mkNode("f", { owner: "root", size: 31035704 }));
    put("/mnt/shared/datasets/cifar10/test/test_batch", mkNode("f", { owner: "root", size: 31035526 }));
    put("/mnt/shared/datasets/cifar10/batches.meta", mkNode("f", { owner: "root", size: 158 }));
    dir(HOME);
    dir(HOME + "/projects/vit/logs");
    dir(HOME + "/projects/vit/checkpoints");
    var ck = [343255081, 343255081, 343255145, 343255145, 343255209];
    for (var e = 1; e <= 5; e++) put(HOME + "/projects/vit/checkpoints/epoch_0" + e + ".pt", mkNode("f", { size: ck[e - 1], mtime: T0 - (6 - e) * 410 * 1000 - 1800 * 1000 }));
    put("/dev/null", mkNode("f", { owner: "root", mode: "rw-rw-rw-" }));
    put(HOME + "/data", mkNode("l", { target: "/mnt/shared/datasets/cifar10" }));
    var files = {};
    var k;
    for (k in DEFAULT_FILES) files[k] = DEFAULT_FILES[k];
    for (k in extra || {}) files[k.replace(/^~(?=\/|$)/, HOME)] = String(extra[k]);
    for (k in files) {
      if (k.charAt(0) !== "/") continue;
      if (/\/$/.test(k)) dir(k);
      else put(k, mkNode("f", { content: files[k], owner: /^\/(etc|usr|bin)\//.test(k) ? "root" : "alice" }));
    }
    root.kids.dev.kids["null"].isNull = true;
    return fs;
  }

  // Path helpers. Paths here are absolute and lexically normalised ("." and ".." removed).
  function normPath(p, cwd) {
    if (p === "~" || p.indexOf("~/") === 0) p = HOME + p.slice(1);
    if (p.charAt(0) !== "/") p = (cwd === "/" ? "" : cwd) + "/" + p;
    var out = [];
    p.split("/").forEach(function (s) {
      if (s === "" || s === ".") return;
      if (s === "..") out.pop();
      else out.push(s);
    });
    return "/" + out.join("/");
  }
  function dirname(p) {
    var i = p.lastIndexOf("/");
    return i <= 0 ? "/" : p.slice(0, i);
  }
  function basename(p) {
    if (p === "/") return "/";
    return p.slice(p.lastIndexOf("/") + 1);
  }
  // Walk an absolute path. follow: resolve a symlink in the last component too.
  // Returns {node, parent, name, real} or null.
  function walk(fs, abs, follow, depth) {
    depth = depth || 0;
    if (depth > 8) return null;
    var parts = abs.split("/").filter(Boolean);
    var n = fs.root,
      real = "/",
      parent = null;
    for (var i = 0; i < parts.length; i++) {
      if (n.type !== "d") return null;
      var name = parts[i];
      if (name === "..") {
        real = dirname(real);
        n = walk(fs, real, true, depth + 1).node;
        continue;
      }
      var kid = n.kids[name];
      if (!kid) return null;
      parent = n;
      var last = i === parts.length - 1;
      if (kid.type === "l" && (!last || follow)) {
        var t = walk(fs, normPath(kid.target, real), true, depth + 1);
        if (!t) return null;
        n = t.node;
        real = t.real;
      } else {
        n = kid;
        real = (real === "/" ? "" : real) + "/" + name;
      }
    }
    return { node: n, parent: parent, name: parts.length ? parts[parts.length - 1] : "/", real: real };
  }

  // ---------- the command line: tokens, expansion, parsing ----------
  // tokenize -> [{op: "|"} | {word: [{s, q}]}]; q: 0 unquoted, 1 single, 2 double.
  function tokenize(line) {
    var toks = [];
    var cur = null;
    var i = 0;
    function push(s, q) {
      if (!cur) cur = { word: [] };
      cur.word.push({ s: s, q: q });
    }
    function end() {
      if (cur) toks.push(cur);
      cur = null;
    }
    while (i < line.length) {
      var ch = line[i];
      if (ch === " " || ch === "\t") {
        end();
        i++;
      } else if (ch === "#" && !cur) {
        break;
      } else if (ch === "'") {
        var j = line.indexOf("'", i + 1);
        if (j < 0) throw { msg: "bash: unexpected EOF while looking for matching `''" };
        push(line.slice(i + 1, j), 1);
        i = j + 1;
      } else if (ch === '"') {
        var s = "";
        i++;
        while (i < line.length && line[i] !== '"') {
          if (line[i] === "\\" && i + 1 < line.length && '"\\$`'.indexOf(line[i + 1]) >= 0) {
            s += line[i + 1];
            i += 2;
          } else s += line[i++];
        }
        if (i >= line.length) throw { msg: "bash: unexpected EOF while looking for matching `\"'" };
        push(s, 2);
        i++;
      } else if (ch === "\\") {
        if (i + 1 < line.length) push(line[i + 1], 1);
        i += 2;
      } else {
        var op = null;
        var rest = line.slice(i);
        var m = rest.match(/^(2>&1|&>|2>>|2>|>>|>|<|\|\||\||&&|;|&)/);
        if (m && (m[1].charAt(0) !== "2" || !cur)) op = m[1];
        if (op) {
          end();
          toks.push({ op: op });
          i += op.length;
        } else {
          push(ch, 0);
          i++;
        }
      }
    }
    end();
    return toks;
  }
  // Merge adjacent single-character pieces with the same quoting, for easier expansion.
  function pieces(word) {
    var out = [];
    word.forEach(function (p) {
      var last = out[out.length - 1];
      if (last && last.q === p.q) last.s += p.s;
      else out.push({ s: p.s, q: p.q });
    });
    return out;
  }
  // parse -> [{cmds: [{argv: [word], redir: [{op, word}]}], sep: "&&" | "||" | ";"}]
  function parse(toks) {
    var lists = [];
    var pipe = [];
    var cmd = { argv: [], redir: [] };
    function endCmd() {
      if (!cmd.argv.length && !cmd.redir.length) throw { msg: "bash: syntax error near unexpected token" };
      pipe.push(cmd);
      cmd = { argv: [], redir: [] };
    }
    for (var i = 0; i < toks.length; i++) {
      var t = toks[i];
      if (t.word) cmd.argv.push(t.word);
      else if (t.op === "|") endCmd();
      else if (t.op === "&&" || t.op === "||" || t.op === ";" || t.op === "&") {
        endCmd();
        lists.push({ cmds: pipe, sep: t.op });
        pipe = [];
      } else if (t.op === "2>&1") cmd.redir.push({ op: "2>&1" });
      else {
        var w = toks[i + 1];
        if (!w || !w.word) throw { msg: "bash: syntax error near unexpected token `" + (w ? w.op : "newline") + "'" };
        cmd.redir.push({ op: t.op, word: w.word });
        i++;
      }
    }
    if (cmd.argv.length || cmd.redir.length) endCmd();
    else if (pipe.length || lists.length) {
      if (lists.length && !pipe.length && lists[lists.length - 1].sep !== "&&" && lists[lists.length - 1].sep !== "||") return lists;
      throw { msg: "bash: syntax error: unexpected end of line" };
    }
    if (pipe.length) lists.push({ cmds: pipe, sep: ";" });
    return lists;
  }

  // ---------- commands ----------
  // COMMANDS[name] = {desc, flags: {letter: "phrase"}, run(args, io) -> exit code}
  // io: {sh, stdin (string or null), out(text), err(text), tty (stdout goes to the screen)}
  // A command may also take over the screen (a later stage adds an editor): io.sh.takeOver(app).
  var COMMANDS = {};
  function def(name, desc, flags, run) {
    COMMANDS[name] = { desc: desc, flags: flags || {}, run: run };
  }
  // Parse short options. spec: {bool: "lahR", arg: "nk"}. Returns {o: {}, rest: [], bad}.
  function getopts(args, spec, name) {
    var o = {},
      rest = [],
      bad = null;
    for (var i = 0; i < args.length; i++) {
      var a = args[i];
      if (a === "--") {
        rest = rest.concat(args.slice(i + 1));
        break;
      }
      var isOpt = a.length > 1 && a.charAt(0) === "-" && a.charAt(1) !== "-";
      if (isOpt && /^-\d/.test(a) && !spec.num && (spec.bool || "").indexOf(a.charAt(1)) < 0) isOpt = false;
      if (isOpt) {
        if (/^-\d+$/.test(a) && spec.num) {
          o[spec.num] = a.slice(1);
          continue;
        }
        for (var j = 1; j < a.length; j++) {
          var ch = a[j];
          if ((spec.arg || "").indexOf(ch) >= 0) {
            var v = a.slice(j + 1);
            if (v === "") v = args[++i];
            if (v === undefined) {
              bad = name + ": option requires an argument -- '" + ch + "'";
              break;
            }
            o[ch] = v;
            break;
          } else if ((spec.bool || "").indexOf(ch) >= 0) o[ch] = true;
          else {
            bad = name + ": invalid option -- '" + ch + "'";
            break;
          }
        }
      } else if (a.indexOf("--") === 0 && a.length > 2) {
        var eq = a.indexOf("=");
        o[eq > 0 ? a.slice(0, eq) : a] = eq > 0 ? a.slice(eq + 1) : true;
      } else rest.push(a);
      if (bad) break;
    }
    return { o: o, rest: rest, bad: bad };
  }
  function noent(cmd, p, verb) {
    return cmd + ": " + (verb ? verb + " " : "") + "'" + p + "': No such file or directory\n";
  }
  // Read a file argument (or stdin when there is none, or "-"). Returns text or null after printing the error.
  function readArg(io, cmd, p) {
    var sh = io.sh;
    var r = sh.lookup(p, true);
    if (!r) {
      io.err(cmd + ": " + p + ": No such file or directory\n");
      return null;
    }
    if (r.node.type === "d") {
      io.err(cmd + ": " + p + ": Is a directory\n");
      return null;
    }
    return r.node.content;
  }
  function inputs(io, cmd, files, fn) {
    // run fn(text, name) for each file, or for stdin when no files are given; returns exit code
    var code = 0;
    if (!files.length) {
      fn(io.stdin || "", "(standard input)");
      return 0;
    }
    files.forEach(function (f) {
      var t = f === "-" ? io.stdin || "" : readArg(io, cmd, f);
      if (t === null) code = 1;
      else fn(t, f);
    });
    return code;
  }

  def("pwd", "print the current (working) directory", {}, function (a, io) {
    io.out(io.sh.cwd + "\n");
  });
  def("cd", "change the current directory (no argument: go home, -: go back)", {}, function (a, io) {
    var sh = io.sh;
    var t = a[0];
    if (a.length > 1) {
      io.err("bash: cd: too many arguments\n");
      return 1;
    }
    if (t === undefined || t === "~") t = HOME;
    if (t === "-") {
      t = sh.env.OLDPWD || sh.cwd;
      io.out(t + "\n");
    }
    var p = normPath(t, sh.cwd);
    var r = walk(sh.fs, p, true);
    if (!r) {
      io.err("bash: cd: " + a[0] + ": No such file or directory\n");
      return 1;
    }
    if (r.node.type !== "d") {
      io.err("bash: cd: " + a[0] + ": Not a directory\n");
      return 1;
    }
    sh.env.OLDPWD = sh.cwd;
    sh.cwd = p;
    sh.env.PWD = p;
  });
  def("echo", "print its arguments (-n: no newline at the end)", { n: "no trailing newline" }, function (a, io) {
    var nl = true;
    if (a[0] === "-n") {
      nl = false;
      a = a.slice(1);
    } else if (a[0] === "-e") a = a.slice(1);
    io.out(a.join(" ") + (nl ? "\n" : ""));
  });
  def("cat", "print files one after another (concatenate)", { n: "number the lines" }, function (a, io) {
    var g = getopts(a, { bool: "n" }, "cat");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var k = 0;
    return inputs(io, "cat", g.rest, function (t) {
      if (g.o.n)
        lines(t).forEach(function (l) {
          io.out(pad(++k, 6) + "\t" + l + "\n");
        });
      else io.out(t);
    });
  });
  def("clear", "clear the screen (Ctrl-L does the same)", {}, function (a, io) {
    io.sh.clearScreen = true;
  });
  def("whoami", "print your user name", {}, function (a, io) {
    io.out("alice\n");
  });
  def("hostname", "print the machine's name", {}, function (a, io) {
    io.out("gpu01\n");
  });
  def("help", "list the commands this practice shell knows (help CMD: one command)", {}, function (a, io) {
    if (a.length) return COMMANDS.man.run(a, io);
    io.out("This practice shell knows these commands (help NAME for one line about each):\n");
    var names = Object.keys(COMMANDS).sort();
    var row = "";
    names.forEach(function (n) {
      if (row.length + n.length > 64) {
        io.out(row + "\n");
        row = "";
      }
      row += pad(n, 10, true);
    });
    if (row) io.out(row.replace(/\s+$/, "") + "\n");
    io.out("Pipes |, redirection > >> 2>/dev/null 2>&1, && and ; work; Up/Down recall, Tab completes.\n");
  });
  def("man", "show a one-line description of a command", {}, function (a, io) {
    if (!a.length) return io.err("What manual page do you want?\nFor example, try 'man ls'.\n"), 1;
    var code = 0;
    a.forEach(function (n) {
      var c = COMMANDS[n];
      if (!c) {
        io.err("No manual entry for " + n + "\n");
        code = 16;
        return;
      }
      var fl = Object.keys(c.flags)
        .map(function (f) {
          return (f.length > 1 ? f : "-" + f) + " " + c.flags[f];
        })
        .join("; ");
      io.out(n + ": " + c.desc + (fl ? ". Options: " + fl : "") + (c.more ? ". " + c.more : "") + "\n");
    });
    return code;
  });

  // ----- files and directories -----
  // alice may change things in her own directories and in /tmp; the rest belongs to root.
  function canWrite(dirNode) {
    return dirNode.owner === "alice" || dirNode.mode.charAt(7) === "w";
  }
  function sortNames(names) {
    return names.sort(function (x, y) {
      var a = x.replace(/^\.+/, "").toLowerCase(),
        b = y.replace(/^\.+/, "").toLowerCase();
      return a < b ? -1 : a > b ? 1 : x < y ? -1 : x > y ? 1 : 0;
    });
  }
  function copyNode(n, now) {
    var m = {};
    for (var k in n) m[k] = n[k];
    m.mtime = now;
    m.owner = "alice";
    if (n.type === "d") {
      m.kids = {};
      for (var c in n.kids) m.kids[c] = copyNode(n.kids[c], now);
    }
    return m;
  }
  function treeSize(n) {
    // disk usage in bytes, counted in 4 KB blocks like du
    if (n.type === "l") return 0;
    var s = n.type === "d" ? 4096 : Math.ceil(nodeSize(n) / 4096) * 4096;
    if (n.type === "d") for (var k in n.kids) s += treeSize(n.kids[k]);
    return s;
  }
  function modeStr(n) {
    return (n.type === "d" ? "d" : n.type === "l" ? "l" : "-") + n.mode;
  }

  def("ls", "list directory contents", { l: "long format: permissions, owner, size, date", a: "all entries, including hidden ones (names starting with .)", A: "show hidden entries except . and ..", h: "human-readable sizes (K, M, G)", t: "newest first", r: "reverse the order", S: "largest first", R: "recurse into subdirectories", d: "list a directory itself, not its contents", 1: "one name per line" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "laAhtrSRd1" }, "ls");
    if (g.bad) return io.err(g.bad + "\nTry 'ls --help' for more information.\n"), 2;
    var o = g.o;
    var code = 0;
    var paths = g.rest.length ? g.rest : ["."];
    var files = [],
      dirs = [];
    paths.forEach(function (p) {
      var follow = (!o.l && !o.d) || /\/$/.test(p);
      var r = sh.lookup(p, follow);
      if (!r) {
        io.err("ls: cannot access '" + p + "': No such file or directory\n");
        code = 2;
        return;
      }
      if (r.node.type === "d" && !o.d) dirs.push({ name: p, node: r.node, path: sh.abs(p) });
      else files.push({ name: p, node: r.node });
    });
    function order(list) {
      list.sort(function (x, y) {
        if (o.S && nodeSize(x.node) !== nodeSize(y.node)) return nodeSize(y.node) - nodeSize(x.node);
        if (o.t && x.node.mtime !== y.node.mtime) return y.node.mtime - x.node.mtime;
        var s = sortNames([x.name, y.name]);
        return s[0] === x.name ? -1 : 1;
      });
      if (o.r) list.reverse();
      return list;
    }
    function render(list, withTotal) {
      if (o.l) {
        var rows = list.map(function (e) {
          var n = e.node;
          var links = n.type === "d" ? 2 + Object.keys(n.kids).filter(function (k) { return n.kids[k].type === "d"; }).length : 1;
          var sz = nodeSize(n);
          return [modeStr(n), String(links), n.owner, n.owner, o.h ? human(sz) : String(sz), lsTime(n.mtime), e.name + (n.type === "l" ? " -> " + n.target : "")];
        });
        var wd = [0, 0, 0, 0, 0];
        rows.forEach(function (r) {
          for (var i = 0; i < 5; i++) wd[i] = Math.max(wd[i], r[i].length);
        });
        if (withTotal) {
          var tot = 0;
          list.forEach(function (e) {
            if (e.name !== "." && e.name !== "..") tot += e.node.type === "d" ? 4096 : e.node.type === "l" ? 0 : Math.ceil(nodeSize(e.node) / 4096) * 4096;
          });
          io.out("total " + (o.h ? human(tot) : String(tot / 1024)) + "\n");
        }
        rows.forEach(function (r) {
          io.out(r[0] + " " + pad(r[1], wd[1]) + " " + pad(r[2], wd[2], true) + " " + pad(r[3], wd[3], true) + " " + pad(r[4], wd[4]) + " " + r[5] + " " + r[6] + "\n");
        });
      } else if (io.tty && !o["1"]) {
        var row = "";
        list.forEach(function (e) {
          if (row && row.length + e.name.length + 2 > 72) {
            io.out(row + "\n");
            row = "";
          }
          row += (row ? "  " : "") + e.name;
        });
        if (row) io.out(row + "\n");
      } else
        list.forEach(function (e) {
          io.out(e.name + "\n");
        });
    }
    function entries(d) {
      var list = [];
      if (o.a) {
        list.push({ name: ".", node: d.node });
        var up = walk(sh.fs, dirname(d.path), true);
        list.push({ name: "..", node: up ? up.node : d.node });
      }
      Object.keys(d.node.kids).forEach(function (k) {
        if (k.charAt(0) === "." && !o.a && !o.A) return;
        list.push({ name: k, node: d.node.kids[k] });
      });
      return order(list);
    }
    if (files.length) render(order(files), false);
    var many = paths.length > 1 || o.R;
    var first = !files.length;
    function listDir(d) {
      if (!first) io.out("\n");
      first = false;
      if (many) io.out(d.name + ":\n");
      var es = entries(d);
      render(es, true);
      if (o.R)
        es.forEach(function (e) {
          if (e.node.type === "d" && e.name !== "." && e.name !== "..") listDir({ name: (d.name === "/" ? "" : d.name.replace(/\/$/, "")) + "/" + e.name, node: e.node, path: d.path + "/" + e.name });
        });
    }
    order(dirs).forEach(listDir);
    return code;
  });
  def("mkdir", "make directories", { p: "make parent directories as needed, no error if it exists" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "pv" }, "mkdir");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    if (!g.rest.length) return io.err("mkdir: missing operand\n"), 1;
    var code = 0;
    g.rest.forEach(function (p) {
      var abs = sh.abs(p);
      var parts = abs.split("/").filter(Boolean);
      var cur = "";
      for (var i = 0; i < parts.length; i++) {
        cur += "/" + parts[i];
        var last = i === parts.length - 1;
        var r = walk(sh.fs, cur, true);
        if (r) {
          if (r.node.type !== "d") {
            io.err("mkdir: cannot create directory '" + p + "': " + (last ? "File exists" : "Not a directory") + "\n");
            code = 1;
            return;
          }
          if (last && !g.o.p) {
            io.err("mkdir: cannot create directory '" + p + "': File exists\n");
            code = 1;
          }
          continue;
        }
        if (!last && !g.o.p) {
          io.err("mkdir: cannot create directory '" + p + "': No such file or directory\n");
          code = 1;
          return;
        }
        var par = walk(sh.fs, dirname(cur), true).node;
        if (!canWrite(par)) {
          io.err("mkdir: cannot create directory '" + p + "': Permission denied\n");
          code = 1;
          return;
        }
        par.kids[parts[i]] = mkNode("d", { mtime: sh.now() });
        if (g.o.v) io.out("mkdir: created directory '" + cur + "'\n");
      }
    });
    return code;
  });
  def("touch", "create an empty file, or update the time of an existing one", {}, function (a, io) {
    var sh = io.sh;
    if (!a.length) return io.err("touch: missing file operand\n"), 1;
    var code = 0;
    a.forEach(function (p) {
      if (p.charAt(0) === "-") return;
      var r = sh.lookup(p, true);
      if (r) {
        r.node.mtime = sh.now();
        return;
      }
      var par = sh.lookup(dirname(sh.abs(p)), true);
      if (!par || par.node.type !== "d") {
        io.err("touch: cannot touch '" + p + "': No such file or directory\n");
        code = 1;
      } else if (!canWrite(par.node)) {
        io.err("touch: cannot touch '" + p + "': Permission denied\n");
        code = 1;
      } else par.node.kids[basename(sh.abs(p))] = mkNode("f", { mtime: sh.now() });
    });
    return code;
  });
  def("rm", "remove files (and with -r, directories). There is no undo and no trash can", { r: "recursive: remove directories and everything inside", R: "same as -r", f: "force: ignore missing files, never ask", i: "ask before each removal (not simulated)", v: "print each removed name" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "rRfiv" }, "rm");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var rec = g.o.r || g.o.R;
    if (!g.rest.length) {
      if (g.o.f) return 0;
      return io.err("rm: missing operand\n"), 1;
    }
    var code = 0;
    g.rest.forEach(function (p) {
      var abs = sh.abs(p);
      if (abs === "/") {
        io.err("rm: it is dangerous to operate recursively on '/'\nrm: use --no-preserve-root to override this failsafe\n(This practice shell refuses anyway. On a real machine this would destroy the system: always read an rm -rf line twice.)\n");
        code = 1;
        return;
      }
      if (/(^|\/)\.\.?\/?$/.test(p)) {
        io.err("rm: refusing to remove '.' or '..' directory: skipping '" + p + "'\n");
        code = 1;
        return;
      }
      var r = walk(sh.fs, abs, false);
      if (!r) {
        if (!g.o.f) {
          io.err("rm: cannot remove '" + p + "': No such file or directory\n");
          code = 1;
        }
        return;
      }
      if (r.node.type === "d" && !rec) {
        io.err("rm: cannot remove '" + p + "': Is a directory\n");
        code = 1;
        return;
      }
      if (!canWrite(r.parent)) {
        io.err("rm: cannot remove '" + p + "': Permission denied\n");
        code = 1;
        return;
      }
      if (abs === HOME || HOME.indexOf(abs + "/") === 0) {
        io.err("rm: (practice shell) not removing '" + p + "': it holds your home directory. On a real machine this would wipe all your files.\n");
        code = 1;
        return;
      }
      delete r.parent.kids[r.name];
      if (g.o.v) io.out("removed '" + p + "'\n");
    });
    return code;
  });
  def("rmdir", "remove empty directories", {}, function (a, io) {
    var sh = io.sh;
    var code = 0;
    a.forEach(function (p) {
      var r = sh.lookup(p, false);
      if (!r) io.err("rmdir: failed to remove '" + p + "': No such file or directory\n"), (code = 1);
      else if (r.node.type !== "d") io.err("rmdir: failed to remove '" + p + "': Not a directory\n"), (code = 1);
      else if (Object.keys(r.node.kids).length) io.err("rmdir: failed to remove '" + p + "': Directory not empty\n"), (code = 1);
      else if (!canWrite(r.parent)) io.err("rmdir: failed to remove '" + p + "': Permission denied\n"), (code = 1);
      else delete r.parent.kids[r.name];
    });
    return code;
  });
  // shared by cp and mv: work out (source, destination) pairs
  function transfer(a, io, name, isMove) {
    var sh = io.sh;
    var g = getopts(a, { bool: isMove ? "fiv" : "rRafiv" }, name);
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var rest = g.rest;
    if (rest.length < 2) return io.err(name + ": missing " + (rest.length ? "destination file operand after '" + rest[0] + "'" : "file operand") + "\n"), 1;
    var dst = rest.pop();
    var dr = sh.lookup(dst, true);
    var intoDir = dr && dr.node.type === "d";
    if (rest.length > 1 && !intoDir) return io.err(name + ": target '" + dst + "' is not a directory\n"), 1;
    var code = 0;
    rest.forEach(function (src) {
      var sr = sh.lookup(src, !isMove);
      if (!sr) {
        io.err(name + ": cannot stat '" + src + "': No such file or directory\n");
        code = 1;
        return;
      }
      if (sr.node.type === "d" && !isMove && !(g.o.r || g.o.R || g.o.a)) {
        io.err("cp: -r not specified; omitting directory '" + src + "'\n");
        code = 1;
        return;
      }
      var target = intoDir ? sh.abs(dst) + "/" + basename(sh.abs(src)) : sh.abs(dst);
      target = normPath(target, "/");
      var sabs = sh.abs(src);
      if (target === sabs) {
        io.err(name + ": '" + src + "' and '" + dst + "' are the same file\n");
        code = 1;
        return;
      }
      if (sr.node.type === "d" && (target + "/").indexOf(sabs + "/") === 0) {
        io.err(name + ": cannot " + (isMove ? "move" : "copy") + " '" + src + "' to a subdirectory of itself\n");
        code = 1;
        return;
      }
      var pr = walk(sh.fs, dirname(target), true);
      if (!pr || pr.node.type !== "d") {
        io.err(name + ": cannot create regular file '" + dst + "': No such file or directory\n");
        code = 1;
        return;
      }
      var existing = pr.node.kids[basename(target)];
      if (existing && existing.type === "d" && sr.node.type !== "d") {
        io.err(name + ": cannot overwrite directory '" + dst + "' with non-directory\n");
        code = 1;
        return;
      }
      if (!canWrite(pr.node) || (isMove && !canWrite(sr.parent))) {
        io.err(name + ": cannot " + (isMove ? "move '" + src + "'" : "create regular file '" + dst + "'") + ": Permission denied\n");
        code = 1;
        return;
      }
      if (isMove) {
        delete sr.parent.kids[sr.name];
        pr.node.kids[basename(target)] = sr.node;
      } else pr.node.kids[basename(target)] = copyNode(sr.node, sh.now());
      if (g.o.v) io.out("'" + src + "' -> '" + target + "'\n");
    });
    return code;
  }
  def("cp", "copy files (and with -r, directories)", { r: "recursive: copy directories and their contents", R: "same as -r", a: "archive: recursive, keep attributes", v: "print each copy" }, function (a, io) {
    return transfer(a, io, "cp", false);
  });
  def("mv", "move or rename files and directories", { v: "print each move" }, function (a, io) {
    return transfer(a, io, "mv", true);
  });
  def("ln", "make links between files (ln -s TARGET NAME makes a symbolic link)", { s: "symbolic link: a small file holding a path", f: "replace an existing NAME" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "sfv" }, "ln");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var t = g.rest[0],
      nm = g.rest[1];
    if (!t) return io.err("ln: missing file operand\n"), 1;
    if (nm === undefined) nm = basename(t);
    var nr = sh.lookup(nm, true);
    var abs = nr && nr.node.type === "d" ? sh.abs(nm) + "/" + basename(t) : sh.abs(nm);
    var pr = walk(sh.fs, dirname(abs), true);
    if (!pr || pr.node.type !== "d") return io.err("ln: failed to create " + (g.o.s ? "symbolic " : "hard ") + "link '" + nm + "': No such file or directory\n"), 1;
    if (pr.node.kids[basename(abs)] && !g.o.f) return io.err("ln: failed to create " + (g.o.s ? "symbolic " : "hard ") + "link '" + nm + "': File exists\n"), 1;
    if (!canWrite(pr.node)) return io.err("ln: failed to create link '" + nm + "': Permission denied\n"), 1;
    if (g.o.s) pr.node.kids[basename(abs)] = mkNode("l", { target: t, mtime: sh.now() });
    else {
      var tr = sh.lookup(t, true);
      if (!tr) return io.err("ln: failed to access '" + t + "': No such file or directory\n"), 1;
      if (tr.node.type === "d") return io.err("ln: " + t + ": hard link not allowed for directory\n"), 1;
      pr.node.kids[basename(abs)] = tr.node; // a hard link is the same file under a second name
    }
    return 0;
  });
  def("readlink", "print where a symbolic link points (-f: the final real path)", { f: "follow every link and print the canonical path" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "fe" }, "readlink");
    var code = 0;
    g.rest.forEach(function (p) {
      if (g.o.f || g.o.e) {
        var r = sh.lookup(p, true);
        if (r) io.out(r.real + "\n");
        else code = 1;
        return;
      }
      var l = sh.lookup(p, false);
      if (l && l.node.type === "l") io.out(l.node.target + "\n");
      else code = 1;
    });
    return code;
  });
  def("tree", "draw a directory and everything below it as a tree", { L: "only descend N levels", a: "show hidden files", d: "directories only" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "ad", arg: "L" }, "tree");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var maxL = g.o.L ? parseInt(g.o.L, 10) : 99;
    var nd = 0,
      nf = 0;
    var start = g.rest[0] || ".";
    var r = sh.lookup(start, true);
    if (!r || r.node.type !== "d") return io.out(start + " [error opening dir]\n\n0 directories, 0 files\n"), 2;
    io.out(start + "\n");
    function rec(n, prefix, depth) {
      var names = sortNames(
        Object.keys(n.kids).filter(function (k) {
          return (g.o.a || k.charAt(0) !== ".") && (!g.o.d || n.kids[k].type === "d");
        })
      );
      names.forEach(function (k, i) {
        var kid = n.kids[k];
        var lastOne = i === names.length - 1;
        io.out(prefix + (lastOne ? "└── " : "├── ") + k + (kid.type === "l" ? " -> " + kid.target : "") + "\n");
        if (kid.type === "d") {
          nd++;
          if (depth < maxL) rec(kid, prefix + (lastOne ? "    " : "│   "), depth + 1);
        } else nf++;
      });
    }
    rec(r.node, "", 1);
    io.out("\n" + nd + " director" + (nd === 1 ? "y" : "ies") + (g.o.d ? "" : ", " + nf + " file" + (nf === 1 ? "" : "s")) + "\n");
  });
  def("find", "search a directory tree: find PATH -name 'GLOB' -type f|d", { "-name": "match the file name against a glob (quote it: '*.py')", "-iname": "like -name, ignoring case", "-type": "f for files, d for directories, l for links", "-maxdepth": "descend at most N levels", "-size": "size test, e.g. +100M" }, function (a, io) {
    var sh = io.sh;
    var starts = [];
    var i = 0;
    while (i < a.length && a[i].charAt(0) !== "-") starts.push(a[i++]);
    if (!starts.length) starts = ["."];
    var tests = [];
    var maxd = 99;
    for (; i < a.length; i++) {
      var t = a[i],
        v = a[i + 1];
      if (t === "-print") continue;
      if (["-name", "-iname", "-type", "-maxdepth", "-mindepth", "-size", "-path"].indexOf(t) < 0) return io.err("find: unknown predicate '" + t + "'\n"), 1;
      if (v === undefined) return io.err("find: missing argument to '" + t + "'\n"), 1;
      i++;
      if (t === "-maxdepth") maxd = parseInt(v, 10);
      else tests.push([t, v]);
    }
    function ok(name, n, path, depth) {
      return tests.every(function (tv) {
        var v = tv[1];
        if (tv[0] === "-name") return globRe(v).test(name);
        if (tv[0] === "-iname") return new RegExp(globRe(v).source, "i").test(name);
        if (tv[0] === "-path") return new RegExp(globRe(v).source.replace(/\[\^\/\]\*/g, ".*")).test(path);
        if (tv[0] === "-type") return n.type === v;
        if (tv[0] === "-mindepth") return depth >= parseInt(v, 10);
        if (tv[0] === "-size") {
          var m = v.match(/^([+-]?)(\d+)([kMG]?)$/);
          if (!m || n.type !== "f") return false;
          var lim = parseInt(m[2], 10) * ({ k: 1024, M: 1048576, G: 1073741824 }[m[3]] || 512);
          var s = nodeSize(n);
          return m[1] === "+" ? s > lim : m[1] === "-" ? s < lim : Math.abs(s - lim) < 1024;
        }
        return true;
      });
    }
    var code = 0;
    starts.forEach(function (s) {
      var r = sh.lookup(s, true);
      if (!r) {
        io.err("find: '" + s + "': No such file or directory\n");
        code = 1;
        return;
      }
      (function rec(n, path, depth) {
        if (ok(basename(path) || path, n, path, depth)) io.out(path + "\n");
        if (n.type === "d" && depth < maxd)
          sortNames(Object.keys(n.kids)).forEach(function (k) {
            rec(n.kids[k], (path === "/" ? "" : path.replace(/\/$/, "")) + "/" + k, depth + 1);
          });
      })(r.node, s, 0);
    });
    return code;
  });
  def("du", "disk usage of files and directories", { s: "summary: one total per argument", h: "human-readable sizes", c: "print a grand total" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "shca", arg: "d" }, "du");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var code = 0,
      grand = 0;
    function fmt(b) {
      return g.o.h ? human(b) : String(Math.ceil(b / 1024));
    }
    (g.rest.length ? g.rest : ["."]).forEach(function (p) {
      var r = sh.lookup(p, true);
      if (!r) {
        io.err("du: cannot access '" + p + "': No such file or directory\n");
        code = 1;
        return;
      }
      if (!g.o.s && r.node.type === "d")
        (function rec(n, path) {
          Object.keys(n.kids)
            .sort()
            .forEach(function (k) {
              if (n.kids[k].type === "d") {
                rec(n.kids[k], path + "/" + k);
                io.out(fmt(treeSize(n.kids[k])) + "\t" + path + "/" + k + "\n");
              }
            });
        })(r.node, p.replace(/\/$/, ""));
      var t = treeSize(r.node);
      grand += t;
      io.out(fmt(t) + "\t" + p + "\n");
    });
    if (g.o.c) io.out(fmt(grand) + "\ttotal\n");
    return code;
  });
  def("df", "free space on each mounted filesystem (simulated)", { h: "human-readable sizes" }, function (a, io) {
    if (a.indexOf("-h") >= 0)
      io.out(
        "Filesystem      Size  Used Avail Use% Mounted on\n" +
          "/dev/nvme0n1p2  1.8T  1.2T  540G  70% /\n" +
          "tmpfs            63G  1.1M   63G   1% /dev/shm\n" +
          "/dev/nvme1n1    3.5T  3.1T  412G  89% /home\n" +
          "nfs01:/shared    50T   41T  9.0T  82% /mnt/shared\n"
      );
    else
      io.out(
        "Filesystem       1K-blocks        Used   Available Use% Mounted on\n" +
          "/dev/nvme0n1p2  1921725720  1288656384   566228056  70% /\n" +
          "tmpfs             65921908        1088    65920820   1% /dev/shm\n" +
          "/dev/nvme1n1    3750735192  3328837632   432013496  89% /home\n" +
          "nfs01:/shared  53687091200 44023414784  9663676416  82% /mnt/shared\n"
      );
  });

  // ----- text tools -----
  function headTail(a, io, name) {
    var g = getopts(a, { bool: "qfF", arg: "nc", num: "n" }, name);
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var spec = g.o.n !== undefined ? String(g.o.n) : "10";
    var fromStart = name === "tail" && spec.charAt(0) === "+";
    var n = parseInt(spec.replace(/^[+]/, ""), 10);
    if (isNaN(n)) return io.err(name + ": invalid number of lines: '" + spec + "'\n"), 1;
    var many = g.rest.length > 1;
    var first = true;
    var code = inputs(io, name, g.rest, function (t, f) {
      var ls = lines(t);
      var pick;
      if (name === "head") pick = n < 0 ? ls.slice(0, Math.max(0, ls.length + n)) : ls.slice(0, n);
      else pick = fromStart ? ls.slice(Math.max(0, n - 1)) : n === 0 ? [] : ls.slice(-n);
      if (many) io.out((first ? "" : "\n") + "==> " + f + " <==\n");
      first = false;
      pick.forEach(function (l) {
        io.out(l + "\n");
      });
    });
    if (name === "tail" && (g.o.f || g.o.F)) io.err("(tail -f would now keep waiting for new lines; press Ctrl-C to stop it. Not simulated here.)\n");
    return code;
  }
  def("head", "print the first lines of a file (10 unless -n N)", { n: "number of lines (also written -N)" }, function (a, io) {
    return headTail(a, io, "head");
  });
  def("tail", "print the last lines of a file (10 unless -n N)", { n: "number of lines (also -N; -n +N starts at line N)", f: "follow: keep printing lines as they are added" }, function (a, io) {
    return headTail(a, io, "tail");
  });
  def("wc", "count lines, words and bytes", { l: "lines only", w: "words only", c: "bytes only", m: "characters only" }, function (a, io) {
    var g = getopts(a, { bool: "lwcm" }, "wc");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var o = g.o;
    var which = o.l || o.w || o.c || o.m ? ["l", "w", "c", "m"].filter(function (k) { return o[k]; }) : ["l", "w", "c"];
    var rows = [],
      tot = { l: 0, w: 0, c: 0, m: 0 };
    var code = inputs(io, "wc", g.rest, function (t, f) {
      var cnt = { l: (t.match(/\n/g) || []).length, w: (t.match(/\S+/g) || []).length, c: t.length, m: t.length };
      for (var k in tot) tot[k] += cnt[k];
      rows.push([cnt, g.rest.length ? f : ""]);
    });
    if (rows.length > 1) rows.push([tot, "total"]);
    var w = 1;
    if (which.length > 1 || rows.length > 1)
      rows.forEach(function (r) {
        which.forEach(function (k) {
          w = Math.max(w, String(r[0][k]).length);
        });
      });
    if (!g.rest.length && which.length > 1) w = 7;
    rows.forEach(function (r) {
      io.out(
        which
          .map(function (k) {
            return pad(r[0][k], w);
          })
          .join(" ") + (r[1] ? " " + r[1] : "") + "\n"
      );
    });
    return code;
  });
  // Basic regular expressions (grep without -E) treat + ? | ( ) { } as plain characters unless escaped.
  function breToJs(p) {
    var out = "";
    for (var i = 0; i < p.length; i++) {
      var ch = p[i];
      if (ch === "\\" && i + 1 < p.length) {
        var nx = p[i + 1];
        out += "+?|(){}".indexOf(nx) >= 0 ? nx : "\\" + nx;
        i++;
      } else if ("+?|(){}".indexOf(ch) >= 0) out += "\\" + ch;
      else out += ch;
    }
    return out;
  }
  function posixClasses(p) {
    return p.replace(/\[:(alpha|digit|alnum|upper|lower|space|punct):\]/g, function (m, k) {
      return { alpha: "A-Za-z", digit: "0-9", alnum: "A-Za-z0-9", upper: "A-Z", lower: "a-z", space: " \\t\\n", punct: "!-\\/:-@\\[-`{-~" }[k];
    });
  }
  def("grep", "print lines that match a pattern (a regular expression)", { i: "ignore case", n: "show line numbers", v: "invert: lines that do NOT match", c: "count matching lines", r: "recursive: search all files under a directory", R: "same as -r", l: "list only the names of files that match", E: "extended regex: + ? | ( ) work unescaped", w: "match whole words only", o: "print only the matching part", h: "never print file names", H: "always print file names", F: "fixed string, not a regex", q: "quiet: only the exit code" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "invcrRlEwohHFqs", arg: "e" }, "grep");
    if (g.bad) return io.err(g.bad + "\nUsage: grep [OPTION]... PATTERNS [FILE]...\n"), 2;
    var o = g.o;
    var rest = g.rest.slice();
    var pat = o.e !== undefined ? o.e : rest.shift();
    if (pat === undefined) return io.err("Usage: grep [OPTION]... PATTERNS [FILE]...\nTry 'grep --help' for more information.\n"), 2;
    var src = o.F ? pat.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&") : posixClasses(o.E ? pat : breToJs(pat));
    if (o.w) src = "(?:^|[^\\w])(" + src + ")(?=$|[^\\w])";
    var re;
    try {
      re = new RegExp(src, o.i ? "i" : "");
    } catch (e) {
      io.err("grep: invalid regular expression: " + pat + "\n");
      return 2;
    }
    var rec = o.r || o.R;
    var files = [];
    var code = 0;
    var implicit = rec && !rest.length;
    if (implicit) rest = ["."];
    rest.forEach(function (p) {
      var r = sh.lookup(p, true);
      if (!r) {
        if (!o.s) io.err("grep: " + p + ": No such file or directory\n");
        code = 2;
        return;
      }
      if (r.node.type === "d") {
        if (!rec) {
          io.err("grep: " + p + ": Is a directory\n");
          return;
        }
        (function walkd(n, path) {
          sortNames(Object.keys(n.kids)).forEach(function (k) {
            var kid = n.kids[k];
            var kp = implicit && path === "." ? k : path.replace(/\/$/, "") + "/" + k;
            if (kid.type === "d") walkd(kid, kp);
            else if (kid.type === "f" && !kid.isNull && kid.size === undefined) files.push([kp, kid.content]);
          });
        })(r.node, p);
      } else files.push([p, r.node.content]);
    });
    if (!rest.length && !implicit) files.push(["(standard input)", io.stdin || ""]);
    var showName = o.H || ((files.length > 1 || rec) && !o.h);
    var any = false;
    files.forEach(function (f) {
      var count = 0;
      lines(f[1]).forEach(function (l, i) {
        var m = re.test(l);
        if (m === !!o.v) return;
        count++;
        any = true;
        if (o.c || o.l || o.q) return;
        var pre = (showName ? f[0] + ":" : "") + (o.n ? i + 1 + ":" : "");
        if (o.o && !o.v) {
          var gre = new RegExp(re.source, "g" + (o.i ? "i" : ""));
          var mm;
          while ((mm = gre.exec(l))) {
            if (!mm[0].length) {
              gre.lastIndex++;
              continue;
            }
            io.out(pre + (o.w ? mm[1] : mm[0]) + "\n");
          }
        } else io.out(pre + l + "\n");
      });
      if (o.q) return;
      if (o.c) io.out((showName ? f[0] + ":" : "") + count + "\n");
      else if (o.l && count) io.out(f[0] + "\n");
    });
    return code === 2 && !any ? 2 : any ? 0 : 1;
  });
  // Split a line into sort/cut fields
  function sortKey(line, o) {
    if (!o.k) return line;
    var m = String(o.k).match(/^(\d+)(?:\.\d+)?[a-z]*(?:,(\d+)(?:\.\d+)?[a-z]*)?$/);
    if (!m) return line;
    var from = parseInt(m[1], 10),
      to = m[2] ? parseInt(m[2], 10) : 0;
    var f;
    if (o.t !== undefined) f = line.split(o.t);
    else f = line.replace(/^\s+/, "").split(/\s+/);
    var sel = to ? f.slice(from - 1, to) : f.slice(from - 1);
    return sel.join(o.t !== undefined ? o.t : " ");
  }
  function numVal(s, hum) {
    var m = String(s).match(/^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)([KMGTP]?)/);
    if (!m) return 0;
    var v = parseFloat(m[1]);
    if (hum && m[2]) v *= Math.pow(1024, "KMGTP".indexOf(m[2]) + 1);
    return v;
  }
  def("sort", "sort lines (alphabetically unless told otherwise)", { n: "numeric: 10 after 9, not after 1", r: "reverse: largest or last first", k: "sort by field N (-k 2, or -k 2,2 for only that field)", t: "field separator character (default: blanks)", u: "unique: drop repeated lines", h: "human sizes: 2K < 1M < 1G" }, function (a, io) {
    var g = getopts(a, { bool: "nruhfs", arg: "kt" }, "sort");
    if (g.bad) return io.err(g.bad + "\n"), 2;
    var o = g.o;
    var all = [];
    var code = inputs(io, "sort", g.rest, function (t) {
      all = all.concat(lines(t));
    });
    function cmp(x, y) {
      var kx = sortKey(x, o),
        ky = sortKey(y, o);
      var d = 0;
      if (o.n || o.h) d = numVal(kx, o.h) - numVal(ky, o.h);
      else {
        if (o.f) {
          kx = kx.toLowerCase();
          ky = ky.toLowerCase();
        }
        d = kx < ky ? -1 : kx > ky ? 1 : 0;
      }
      if (d === 0 && !o.s) d = x < y ? -1 : x > y ? 1 : 0;
      return o.r ? -d : d;
    }
    all.sort(cmp);
    if (o.u)
      all = all.filter(function (l, i) {
        return i === 0 || cmp(all[i - 1], l) !== 0 || sortKey(all[i - 1], o) !== sortKey(l, o);
      });
    all.forEach(function (l) {
      io.out(l + "\n");
    });
    return code;
  });
  def("uniq", "drop repeated ADJACENT lines (so sort first)", { c: "count: prefix each line with how often it repeats", d: "only lines that repeat", u: "only lines that do not repeat" }, function (a, io) {
    var g = getopts(a, { bool: "cdui" }, "uniq");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var groups = [];
    var code = inputs(io, "uniq", g.rest.slice(0, 1), function (t) {
      lines(t).forEach(function (l) {
        var last = groups[groups.length - 1];
        if (last && (g.o.i ? last[0].toLowerCase() === l.toLowerCase() : last[0] === l)) last[1]++;
        else groups.push([l, 1]);
      });
    });
    groups.forEach(function (gr) {
      if (g.o.d && gr[1] < 2) return;
      if (g.o.u && gr[1] > 1) return;
      io.out((g.o.c ? pad(gr[1], 7) + " " : "") + gr[0] + "\n");
    });
    return code;
  });
  function rangeList(spec) {
    // "1,3-5,7-" -> function(i) for 1-based i
    var parts = String(spec)
      .split(",")
      .map(function (r) {
        var m = r.match(/^(\d*)(-?)(\d*)$/);
        if (!m || (!m[1] && !m[3])) return null;
        var lo = m[1] ? parseInt(m[1], 10) : 1;
        var hi = m[2] ? (m[3] ? parseInt(m[3], 10) : Infinity) : lo;
        return [lo, hi];
      });
    if (parts.some(function (p) { return !p || p[0] < 1; })) return null;
    return function (i) {
      return parts.some(function (p) {
        return i >= p[0] && i <= p[1];
      });
    };
  }
  def("cut", "cut columns out of each line", { d: "field delimiter (one character; default Tab)", f: "which fields: 2, or 1,3, or 2-4", c: "which characters: 1-10", s: "skip lines without the delimiter" }, function (a, io) {
    var g = getopts(a, { bool: "s", arg: "dfc" }, "cut");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var o = g.o;
    if (o.f === undefined && o.c === undefined) return io.err("cut: you must specify a list of bytes, characters, or fields\nTry 'cut --help' for more information.\n"), 1;
    var d = o.d === undefined ? "\t" : o.d;
    if (d.length !== 1) return io.err("cut: the delimiter must be a single character\n"), 1;
    var sel = rangeList(o.f !== undefined ? o.f : o.c);
    if (!sel) return io.err("cut: invalid field range\n"), 1;
    return inputs(io, "cut", g.rest, function (t) {
      lines(t).forEach(function (l) {
        if (o.c !== undefined) {
          io.out(
            l
              .split("")
              .filter(function (ch, i) {
                return sel(i + 1);
              })
              .join("") + "\n"
          );
          return;
        }
        if (l.indexOf(d) < 0) {
          if (!o.s) io.out(l + "\n");
          return;
        }
        io.out(
          l
            .split(d)
            .filter(function (x, i) {
              return sel(i + 1);
            })
            .join(d) + "\n"
        );
      });
    });
  });
  function trSet(s) {
    s = s.replace(/\[:(alpha|digit|alnum|upper|lower|space|punct):\]/g, function (m, k) {
      return { alpha: "A-Za-z", digit: "0-9", alnum: "A-Za-z0-9", upper: "A-Z", lower: "a-z", space: " \t\n", punct: "!-/:-@[-`{-~" }[k];
    });
    s = s.replace(/\\n/g, "\n").replace(/\\t/g, "\t");
    var out = [];
    for (var i = 0; i < s.length; i++) {
      if (s[i + 1] === "-" && i + 2 < s.length) {
        for (var c = s.charCodeAt(i); c <= s.charCodeAt(i + 2); c++) out.push(String.fromCharCode(c));
        i += 2;
      } else out.push(s[i]);
    }
    return out;
  }
  def("tr", "translate or delete characters: tr 'a-z' 'A-Z', tr -d ',', tr -s ' '", { d: "delete the characters in SET1", s: "squeeze runs of a repeated character into one" }, function (a, io) {
    var g = getopts(a, { bool: "dsc" }, "tr");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var s1 = g.rest[0],
      s2 = g.rest[1];
    if (s1 === undefined || (!g.o.d && !g.o.s && s2 === undefined)) return io.err("tr: missing operand\nTry 'tr --help' for more information.\n"), 1;
    var A = trSet(s1),
      B = s2 !== undefined ? trSet(s2) : [];
    var t = io.stdin || "";
    var res = "";
    for (var i = 0; i < t.length; i++) {
      var ch = t[i];
      var k = A.indexOf(ch);
      if (g.o.d) {
        if (k >= 0) continue;
      } else if (k >= 0 && B.length) ch = B[Math.min(k, B.length - 1)];
      if (g.o.s && res.length && res[res.length - 1] === ch && (B.length ? B : A).indexOf(ch) >= 0) continue;
      res += ch;
    }
    io.out(res);
  });
  def("tee", "copy input to a file AND to the output", { a: "append to the file instead of replacing it" }, function (a, io) {
    var g = getopts(a, { bool: "a" }, "tee");
    var code = 0;
    g.rest.forEach(function (f) {
      var e = io.sh.writeFile(f, io.stdin || "", !!g.o.a);
      if (e) {
        io.err("tee: " + e + "\n");
        code = 1;
      }
    });
    io.out(io.stdin || "");
    return code;
  });
  def("seq", "print a sequence of numbers: seq 5, seq 2 10", {}, function (a, io) {
    var n = a.map(Number);
    var lo = n.length > 1 ? n[0] : 1,
      hi = n.length > 1 ? n[n.length - 1] : n[0],
      st = n.length > 2 ? n[1] : 1;
    if (n.some(isNaN) || !n.length || !st) return io.err("seq: invalid argument\n"), 1;
    for (var x = lo, k = 0; (st > 0 ? x <= hi : x >= hi) && k < 10000; x += st, k++) io.out(x + "\n");
  });
  def("less", "page through a file (here it just prints it; in a real terminal q quits)", {}, function (a, io) {
    return inputs(io, "less", a, function (t) {
      io.out(t);
    });
  });
  COMMANDS.more = { desc: "page through a file (here it just prints it)", flags: {}, run: COMMANDS.less.run };
  def("basename", "strip the directory part from a path", {}, function (a, io) {
    if (!a.length) return io.err("basename: missing operand\n"), 1;
    var b = basename(a[0].replace(/\/+$/, "") || "/");
    if (a[1] && b.slice(-a[1].length) === a[1] && b !== a[1]) b = b.slice(0, -a[1].length);
    io.out(b + "\n");
  });
  def("dirname", "strip the last part of a path", {}, function (a, io) {
    if (!a.length) return io.err("dirname: missing operand\n"), 1;
    var p = a[0].replace(/\/+$/, "");
    io.out((p.indexOf("/") < 0 ? "." : dirname(p)) + "\n");
  });

  // ----- the shell itself, users and the machine -----
  def("history", "list the commands typed so far (!N is not simulated)", { c: "clear the history" }, function (a, io) {
    var sh = io.sh;
    if (a[0] === "-c") {
      sh.history = [];
      return;
    }
    var h = sh.history;
    var n = a[0] ? parseInt(a[0], 10) : h.length;
    h.slice(-n).forEach(function (l, i) {
      io.out(pad(h.length - Math.min(n, h.length) + i + 1, 5) + "  " + l + "\n");
    });
  });
  def("date", "print the date and time (simulated clock); date +%F etc. formats it", {}, function (a, io) {
    var d = new Date(io.sh.now());
    var f = a[0] && a[0].charAt(0) === "+" ? a[0].slice(1) : "%a %b %e %H:%M:%S UTC %Y";
    var map = {
      a: DAYS[d.getUTCDay()],
      b: MONTHS[d.getUTCMonth()],
      d: two(d.getUTCDate()),
      e: pad(d.getUTCDate(), 2),
      H: two(d.getUTCHours()),
      M: two(d.getUTCMinutes()),
      S: two(d.getUTCSeconds()),
      Y: String(d.getUTCFullYear()),
      m: two(d.getUTCMonth() + 1),
      s: String(Math.floor(d.getTime() / 1000)),
      F: d.getUTCFullYear() + "-" + two(d.getUTCMonth() + 1) + "-" + two(d.getUTCDate()),
      T: two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()),
      "%": "%",
    };
    io.out(
      f.replace(/%(.)/g, function (m, k) {
        return map[k] !== undefined ? map[k] : m;
      }) + "\n"
    );
  });
  var BUILTINS = ["cd", "export", "unset", "history", "help", "alias", "exit", "type", "source"];
  def("which", "show which program a command name runs", {}, function (a, io) {
    var code = 0;
    a.forEach(function (n) {
      if (COMMANDS[n] && BUILTINS.indexOf(n) < 0) io.out((n === "nvidia-smi" ? "/usr/bin/" : n === "python" || n === "python3" ? "/usr/bin/" : "/usr/bin/") + n + "\n");
      else code = 1;
    });
    return code;
  });
  def("type", "say whether a name is a shell builtin, an alias or a program", {}, function (a, io) {
    var code = 0;
    a.forEach(function (n) {
      if (io.sh.aliases[n]) io.out(n + " is aliased to '" + io.sh.aliases[n] + "'\n");
      else if (BUILTINS.indexOf(n) >= 0) io.out(n + " is a shell builtin\n");
      else if (COMMANDS[n]) io.out(n + " is /usr/bin/" + n + "\n");
      else {
        io.err("bash: type: " + n + ": not found\n");
        code = 1;
      }
    });
    return code;
  });
  def("env", "print the environment: the exported variables that programs inherit", {}, function (a, io) {
    var sh = io.sh;
    Object.keys(sh.env).forEach(function (k) {
      if (sh.exported[k]) io.out(k + "=" + sh.env[k] + "\n");
    });
  });
  COMMANDS.printenv = { desc: "print environment variables (printenv NAME: one of them)", flags: {}, run: function (a, io) {
    if (!a.length) return COMMANDS.env.run(a, io);
    var v = io.sh.env[a[0]];
    if (v === undefined || !io.sh.exported[a[0]]) return 1;
    io.out(v + "\n");
  } };
  def("export", "make a variable visible to programs started from this shell: export NAME=value", {}, function (a, io) {
    var sh = io.sh;
    if (!a.length || a[0] === "-p") {
      Object.keys(sh.env).forEach(function (k) {
        if (sh.exported[k]) io.out("declare -x " + k + '="' + sh.env[k] + '"\n');
      });
      return;
    }
    var code = 0;
    a.forEach(function (x) {
      var m = x.match(/^([A-Za-z_]\w*)(?:=(.*))?$/);
      if (!m) {
        io.err("bash: export: '" + x + "': not a valid identifier\n");
        code = 1;
        return;
      }
      if (m[2] !== undefined) sh.env[m[1]] = m[2];
      sh.exported[m[1]] = 1;
    });
    return code;
  });
  def("unset", "remove a shell variable", {}, function (a, io) {
    a.forEach(function (k) {
      delete io.sh.env[k];
      delete io.sh.exported[k];
    });
  });
  def("alias", "show or define short names for commands: alias ll='ls -alh'", {}, function (a, io) {
    var sh = io.sh;
    if (!a.length)
      Object.keys(sh.aliases)
        .sort()
        .forEach(function (k) {
          io.out("alias " + k + "='" + sh.aliases[k] + "'\n");
        });
    a.forEach(function (x) {
      var m = x.match(/^([\w.-]+)=(.*)$/);
      if (m) sh.aliases[m[1]] = m[2];
      else if (sh.aliases[x]) io.out("alias " + x + "='" + sh.aliases[x] + "'\n");
      else io.err("bash: alias: " + x + ": not found\n");
    });
  });
  def("exit", "leave the shell (here it stays open; Reset starts over)", {}, function (a, io) {
    io.out("logout\n(This practice terminal stays open. Press Reset to start over.)\n");
  });
  def("true", "do nothing, successfully (exit code 0)", {}, function () {
    return 0;
  });
  def("false", "do nothing, unsuccessfully (exit code 1)", {}, function () {
    return 1;
  });
  ["python", "python3"].forEach(function (n) {
    def(n, "run a Python program (not possible in this practice shell)", {}, function (a, io) {
      if (a[0] === "--version" || a[0] === "-V") return io.out("Python 3.10.12\n"), 0;
      io.err(n + ": this practice shell cannot run programs. Read the code with cat" + (a[0] ? " " + a[0] : "") + " instead.\n");
      return 1;
    });
  });

  // ----- simulated machine: GPUs, processes, memory -----
  var GPUS = [
    { index: 0, name: "NVIDIA A100-SXM4-80GB", bus: "00000000:07:00.0", temp: 31, perf: "P0", pwr: 61, cap: 400, used: 4, total: 81920, util: 0 },
    { index: 1, name: "NVIDIA A100-SXM4-80GB", bus: "00000000:0F:00.0", temp: 67, perf: "P0", pwr: 352, cap: 400, used: 71236, total: 81920, util: 97 },
  ];
  var PROCS = [
    ["root", 1, 0.0, 0.0, 168048, 13140, "?", "Ss", "Dec01", "0:41", "/sbin/init"],
    ["root", 812, 0.0, 0.0, 15432, 9120, "?", "Ss", "Dec01", "0:00", "sshd: /usr/sbin/sshd -D"],
    ["root", 1405, 0.1, 0.0, 4511244, 61320, "?", "Ssl", "Dec01", "9:12", "/usr/bin/dockerd"],
    ["root", 2210, 0.3, 0.0, 1325560, 40912, "?", "Ssl", "Dec01", "21:47", "/usr/bin/nvidia-persistenced"],
    ["bob", 48190, 0.0, 0.0, 10036, 5384, "pts/1", "Ss", "07:58", "0:00", "-bash"],
    ["bob", 48213, 101, 6.3, 41385920, 16733184, "pts/1", "Rl+", "08:02", "142:31", "python train.py --config configs/llm.yaml"],
    ["bob", 48251, 23.4, 1.1, 30126544, 2936012, "pts/1", "Sl+", "08:02", "33:05", "python train.py --config configs/llm.yaml"],
    ["bob", 48252, 23.1, 1.1, 30126544, 2934880, "pts/1", "Sl+", "08:02", "32:51", "python train.py --config configs/llm.yaml"],
    ["alice", 51022, 0.0, 0.0, 10164, 5512, "pts/0", "Ss", "10:14", "0:00", "-bash"],
  ];
  var PSELF = ["alice", 51388, 0.0, 0.0, 10856, 3312, "pts/0", "R+", "10:20", "0:00", "ps aux"];
  def("nvidia-smi", "show the GPUs: memory, utilisation and the processes on each", { "--query-gpu": "pick fields, e.g. index,memory.used,utilization.gpu", "--format": "csv, csv,noheader or csv,nounits", L: "list the GPUs" }, function (a, io) {
    var g = getopts(a, { bool: "L" }, "nvidia-smi");
    if (g.o.L) {
      GPUS.forEach(function (x) {
        io.out("GPU " + x.index + ": " + x.name + " (UUID: GPU-5f3c" + x.index + "a1e-8b2d-4c7a-9e41-0d6b2c" + x.index + "f8e17)\n");
      });
      return;
    }
    var qa = g.o["--query-compute-apps"];
    if (qa) {
      var AF = { pid: ["pid", "", 48213], used_memory: ["used_gpu_memory [MiB]", " MiB", 71212], used_gpu_memory: ["used_gpu_memory [MiB]", " MiB", 71212], process_name: ["process_name", "", "python"], gpu_bus_id: ["gpu_bus_id", "", GPUS[1].bus], gpu_uuid: ["gpu_uuid", "", "GPU-5f3c1a1e-8b2d-4c7a-9e41-0d6b2c1f8e17"] };
      var af = qa.split(",");
      for (var j = 0; j < af.length; j++) if (!AF[af[j]]) return io.err('Field "' + af[j] + '" is not a valid field to query.\n'), 2;
      var fm = String(g.o["--format"] || "");
      if (fm.indexOf("csv") < 0) return io.err("Please specify --format=csv (optionally with noheader and nounits).\n"), 1;
      var nu = fm.indexOf("nounits") >= 0;
      if (fm.indexOf("noheader") < 0) io.out(af.map(function (f) { return nu ? AF[f][0].replace(/ \[.*\]$/, "") : AF[f][0]; }).join(", ") + "\n");
      io.out(af.map(function (f) { return AF[f][2] + (nu ? "" : AF[f][1]); }).join(", ") + "\n");
      return;
    }
    var q = g.o["--query-gpu"];
    if (q) {
      var fmt = String(g.o["--format"] || "");
      if (fmt.indexOf("csv") < 0) return io.err("Please specify --format=csv (optionally with noheader and nounits).\n"), 1;
      var F = {
        index: ["index", "", "index"],
        name: ["name", "", "name"],
        "memory.used": ["memory.used [MiB]", " MiB", "used"],
        "memory.total": ["memory.total [MiB]", " MiB", "total"],
        "memory.free": ["memory.free [MiB]", " MiB", "free"],
        "utilization.gpu": ["utilization.gpu [%]", " %", "util"],
        "temperature.gpu": ["temperature.gpu", "", "temp"],
        "power.draw": ["power.draw [W]", " W", "pwr"],
        "pci.bus_id": ["pci.bus_id", "", "bus"],
      };
      var fields = q.split(",");
      for (var i = 0; i < fields.length; i++) if (!F[fields[i]]) return io.err('Field "' + fields[i] + '" is not a valid field to query.\n'), 2;
      var nou = fmt.indexOf("nounits") >= 0;
      if (fmt.indexOf("noheader") < 0)
        io.out(
          fields
            .map(function (f) {
              return nou ? F[f][0].replace(/ \[.*\]$/, "") : F[f][0];
            })
            .join(", ") + "\n"
        );
      GPUS.forEach(function (x) {
        io.out(
          fields
            .map(function (f) {
              var k = F[f][2];
              var v = k === "free" ? x.total - x.used : k === "pwr" ? x.pwr.toFixed(2) : x[k];
              return v + (nou ? "" : F[f][1]);
            })
            .join(", ") + "\n"
        );
      });
      return;
    }
    var d = new Date(io.sh.now());
    var L = "+-----------------------------------------------------------------------------------------+\n";
    var s = DAYS[d.getUTCDay()] + " " + MONTHS[d.getUTCMonth()] + " " + pad(d.getUTCDate(), 2) + " " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()) + " 2026\n";
    s += L;
    s += "| NVIDIA-SMI 550.90.07              Driver Version: 550.90.07      CUDA Version: 12.4     |\n";
    s += "|-----------------------------------------+------------------------+----------------------+\n";
    s += "| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n";
    s += "| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n";
    s += "|                                         |                        |               MIG M. |\n";
    s += "|=========================================+========================+======================|\n";
    GPUS.forEach(function (x, i) {
      s += "|   " + x.index + "  " + pad(x.name, 25, true) + "      On  |   " + x.bus + " Off |                    0 |\n";
      s += "| N/A   " + x.temp + "C    " + x.perf + "            " + pad(x.pwr + "W", 4) + " /  " + x.cap + "W |  " + pad(x.used + "MiB", 9) + " /  " + x.total + "MiB |    " + pad(x.util + "%", 4) + "      Default |\n";
      s += "|                                         |                        |             Disabled |\n";
      s += (i === GPUS.length - 1 ? L : "+-----------------------------------------+------------------------+----------------------+\n");
    });
    s += "\n" + L;
    s += "| Processes:                                                                              |\n";
    s += "|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |\n";
    s += "|        ID   ID                                                               Usage      |\n";
    s += "|=========================================================================================|\n";
    s += "|    1   N/A  N/A     48213      C   python                                      71212MiB |\n";
    s += L;
    io.out(s);
  });
  def("ps", "list running processes (ps aux: everyone's, with CPU and memory use)", { aux: "all users' processes with owner, %CPU, %MEM, start time and command", "-ef": "all processes, with parent PID", "-u": "processes of one user" }, function (a, io) {
    var all = PROCS.concat([PSELF.slice(0, 10).concat(["ps " + a.join(" ")])]);
    var arg = a.join(" ");
    var po = arg.match(/-o\s*(\S+)/),
      pp = arg.match(/-p\s*(\d+)/);
    if (po || pp) {
      // ps -o col,col -p PID: chosen columns for chosen processes
      var cols = (po ? po[1] : "pid,tty,time,cmd").split(",");
      var C = { pid: ["PID", 7, 1], ppid: ["PPID", 7, -1], user: ["USER", -8, 0], etime: ["ELAPSED", 11, -2], cmd: ["CMD", 0, 10], command: ["COMMAND", 0, 10], args: ["COMMAND", 0, 10], comm: ["COMMAND", 0, -3], tty: ["TT", -8, 6], time: ["TIME", 8, 9], stat: ["STAT", -4, 7], "%cpu": ["%CPU", 4, 2], "%mem": ["%MEM", 4, 3], rss: ["RSS", 8, 5], vsz: ["VSZ", 8, 4] };
      for (var ci = 0; ci < cols.length; ci++) if (!C[cols[ci]]) return io.err("error: unknown user-defined format specifier \"" + cols[ci] + "\"\n"), 1;
      var rows = pp ? all.filter(function (p) { return String(p[1]) === pp[1]; }) : all.filter(function (p) { return p[6] === "pts/0"; });
      function cell(p, c) {
        var k = C[c][2];
        if (k === -1) return p[1] === 1 ? 0 : p[0] === "root" ? 1 : p[1] === 48251 || p[1] === 48252 ? 48213 : p[1] === 48213 ? 48190 : p[1] === 51388 ? 51022 : 812;
        if (k === -2) return p[0] === "root" ? "5-13:05:12" : p[0] === "bob" ? "02:18:07" : "06:02";
        if (k === -3) return p[10].replace(/^-/, "").split(" ")[0].replace(/^.*\//, "");
        return p[k];
      }
      var line = function (vals) {
        return vals.map(function (v, i) { var w = C[cols[i]][1]; return w === 0 ? String(v) : w < 0 ? pad(v, -w, true) : pad(v, w); }).join(" ").replace(/\s+$/, "") + "\n";
      };
      io.out(line(cols.map(function (c) { return C[c][0]; })));
      rows.forEach(function (p) { io.out(line(cols.map(function (c) { return cell(p, c); }))); });
      return rows.length ? 0 : 1;
    }
    if (/aux|-e|-A|ax/.test(arg) || /-u/.test(arg)) {
      var who = arg.match(/-u\s*(\w+)/);
      if (who)
        all = all.filter(function (p) {
          return p[0] === who[1];
        });
      if (/aux|-u/.test(arg) && !/-ef/.test(arg)) {
        io.out("USER         PID %CPU %MEM      VSZ      RSS TTY      STAT START   TIME COMMAND\n");
        all.forEach(function (p) {
          io.out(pad(p[0], 8, true) + " " + pad(p[1], 7) + " " + pad(p[2] >= 100 ? p[2].toFixed(0) : p[2].toFixed(1), 4) + " " + pad(p[3].toFixed(1), 4) + " " + pad(p[4], 8) + " " + pad(p[5], 8) + " " + pad(p[6], 8, true) + " " + pad(p[7], 4, true) + " " + pad(p[8], 5, true) + " " + pad(p[9], 6) + " " + p[10] + "\n");
        });
      } else {
        io.out("UID          PID    PPID  C STIME TTY          TIME CMD\n");
        all.forEach(function (p) {
          var ppid = p[1] === 1 ? 0 : p[0] === "root" ? 1 : p[1] === 48251 || p[1] === 48252 ? 48213 : p[1] === 48213 ? 48190 : p[1] === 51388 ? 51022 : 812;
          io.out(pad(p[0], 8, true) + " " + pad(p[1], 7) + " " + pad(ppid, 7) + " " + pad(Math.min(99, Math.round(p[2])), 2) + " " + pad(p[8], 5, true) + " " + pad(p[6], 8, true) + " " + pad(p[9], 8) + " " + p[10] + "\n");
        });
      }
      return;
    }
    io.out("    PID TTY          TIME CMD\n  51022 pts/0    00:00:00 bash\n  51388 pts/0    00:00:00 ps\n");
  });
  def("free", "show memory: total, used, free, and available RAM and swap", { h: "human-readable (Gi, Mi)", m: "in MiB", g: "in GiB" }, function (a, io) {
    var KB = [[528264720, 31734712, 404812400, 106660, 91717608, 492418804], [8388604, 0, 8388604]];
    var g = getopts(a, { bool: "hmgkw" }, "free");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    function f(k) {
      if (g.o.h) {
        var v = k / 1048576;
        return v >= 10 ? Math.round(v) + "Gi" : v >= 1 ? v.toFixed(1) + "Gi" : k === 0 ? "0B" : (k / 1024).toFixed(0) + "Mi";
      }
      if (g.o.m) return String(Math.floor(k / 1024));
      if (g.o.g) return String(Math.floor(k / 1048576));
      return String(k);
    }
    var w = 12;
    io.out(pad("", 8) + ["total", "used", "free", "shared", "buff/cache", "available"].map(function (h) { return pad(h, w); }).join("") + "\n");
    io.out("Mem:    " + KB[0].map(function (k) { return pad(f(k), w); }).join("") + "\n");
    io.out("Swap:   " + KB[1].map(function (k) { return pad(f(k), w); }).join("") + "\n");
  });
  def("nproc", "print the number of CPU cores available", {}, function (a, io) {
    io.out("64\n");
  });
  def("uptime", "how long the machine has been up, and the load average", {}, function (a, io) {
    io.out(" 10:20:07 up 5 days, 13:05,  2 users,  load average: 3.12, 3.05, 2.98\n");
  });
  def("top", "live view of busy processes (interactive; not simulated: try ps aux)", {}, function (a, io) {
    io.err("top: interactive programs are not simulated here. Try: ps aux --sort=-%cpu | head\n");
    return 1;
  });
  def("kill", "send a signal to a process (default TERM)", {}, function (a, io) {
    var pid = a[a.length - 1];
    var p = PROCS.filter(function (x) {
      return String(x[1]) === pid;
    })[0];
    if (!p) return io.err("bash: kill: (" + pid + ") - No such process\n"), 1;
    if (p[0] !== "alice") return io.err("bash: kill: (" + pid + ") - Operation not permitted\n"), 1;
    io.err("(practice shell: your own shell keeps running)\n");
    return 1;
  });

  // ----- awk: a small interpreter for the common one-liners -----
  // Supports BEGIN/END, /regex/ and expression patterns, fields ($N, $NF, NR, NF, FS, OFS), -F and -v,
  // variables and arrays (a[k]++, for (k in a), split), if/else, while, for, print (also > file), printf,
  // next, exit, and the functions length substr split int index tolower toupper sprintf sub gsub sqrt log exp.
  // Not supported: getline, user-defined functions, range patterns (p1, p2).
  var AWK_KW = { BEGIN: 1, END: 1, if: 1, else: 1, while: 1, for: 1, in: 1, print: 1, printf: 1, next: 1, exit: 1, delete: 1, getline: 1, function: 1, return: 1, do: 1 };
  var AWK_FN = { length: 1, substr: 1, split: 1, int: 1, index: 1, tolower: 1, toupper: 1, sprintf: 1, sub: 1, gsub: 1, sqrt: 1, log: 1, exp: 1, match: 1 };
  function awkErr(m) {
    return { awk: m };
  }
  function awkLex(src) {
    var toks = [];
    var i = 0;
    function operand() {
      var t = toks[toks.length - 1];
      return t && (t.t === "num" || t.t === "str" || t.t === "name" || t.v === ")" || t.v === "]" || t.v === "$" || t.v === "++" || t.v === "--");
    }
    while (i < src.length) {
      var ch = src[i];
      var m;
      if (ch === " " || ch === "\t" || ch === "\r") i++;
      else if (ch === "\\" && src[i + 1] === "\n") i += 2;
      else if (ch === "\n" || ch === ";") {
        toks.push({ t: "nl", v: ch });
        i++;
      } else if (ch === "#") {
        while (i < src.length && src[i] !== "\n") i++;
      } else if ((m = src.slice(i).match(/^(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?/))) {
        toks.push({ t: "num", v: parseFloat(m[0]) });
        i += m[0].length;
      } else if ((m = src.slice(i).match(/^[A-Za-z_]\w*/))) {
        var w = m[0];
        toks.push({ t: AWK_KW[w] ? "kw" : AWK_FN[w] ? "func" : "name", v: w });
        i += w.length;
      } else if (ch === '"') {
        var s = "";
        i++;
        while (i < src.length && src[i] !== '"') {
          if (src[i] === "\\" && i + 1 < src.length) {
            var e = src[i + 1];
            s += e === "n" ? "\n" : e === "t" ? "\t" : e === "r" ? "\r" : e === "/" ? "/" : e === "\\" ? "\\" : e === '"' ? '"' : "\\" + e;
            i += 2;
          } else s += src[i++];
        }
        if (i >= src.length) throw awkErr("non-terminated string");
        toks.push({ t: "str", v: s });
        i++;
      } else if (ch === "/" && !operand()) {
        var r = "";
        i++;
        while (i < src.length && src[i] !== "/") {
          if (src[i] === "\\" && src[i + 1] === "/") {
            r += "\\/";
            i += 2;
          } else if (src[i] === "\\" && i + 1 < src.length) {
            r += src[i] + src[i + 1];
            i += 2;
          } else r += src[i++];
        }
        if (i >= src.length) throw awkErr("non-terminated regular expression");
        i++;
        toks.push({ t: "re", v: r });
      } else {
        m = src.slice(i).match(/^(==|!=|<=|>=|&&|\|\||\+\+|--|\+=|-=|\*=|\/=|%=|\^=|!~|\*\*|>>|[{}()[\],<>!~+\-*\/%^?:$=|])/);
        if (!m) throw awkErr("syntax error at source line 1: unexpected character '" + ch + "'");
        toks.push({ t: "op", v: m[0] });
        i += m[0].length;
      }
    }
    return toks;
  }
  function awkParse(src) {
    var T = awkLex(src);
    var p = 0;
    var noGt = false;
    function peek(k) {
      return T[p + (k || 0)];
    }
    function is(v, k) {
      var t = peek(k);
      return !!t && t.v === v && t.t !== "str" && t.t !== "re" && t.t !== "num";
    }
    function next() {
      return T[p++];
    }
    function near() {
      var t = peek();
      return t ? " near '" + (t.t === "str" ? '"' + t.v + '"' : t.t === "nl" ? "newline" : t.v) + "'" : " at end of program";
    }
    function expect(v) {
      if (!is(v)) throw awkErr("syntax error: expected '" + v + "'" + near());
      return next();
    }
    function skipNl() {
      while (peek() && peek().t === "nl") p++;
    }
    function lval(e) {
      return e.k === "var" || e.k === "field" || e.k === "idx";
    }
    function program() {
      var items = [];
      skipNl();
      while (p < T.length) {
        if (is("BEGIN")) {
          next();
          skipNl();
          items.push({ when: "BEGIN", action: block() });
        } else if (is("END")) {
          next();
          skipNl();
          items.push({ when: "END", action: block() });
        } else if (is("function")) throw awkErr("user-defined functions are not supported in this practice awk");
        else if (is("{")) items.push({ when: "main", pattern: null, action: block() });
        else {
          var pat = expr();
          if (is(",")) throw awkErr("range patterns (p1, p2) are not supported in this practice awk");
          items.push({ when: "main", pattern: pat, action: is("{") ? block() : null });
        }
        skipNl();
      }
      return items;
    }
    function block() {
      expect("{");
      var body = [];
      for (;;) {
        skipNl();
        if (is("}")) break;
        if (!peek()) throw awkErr("syntax error: missing '}'");
        body.push(stmt());
      }
      next();
      return { k: "block", body: body };
    }
    function simple() {
      // an expression or print statement, used in for (;;) headers too
      if (is("print") || is("printf")) {
        var kind = next().v;
        var args = [];
        var paren = false;
        var saved = noGt;
        noGt = true;
        if (!(peek() === undefined || peek().t === "nl" || is("}") || is(">") || is(">>") || is("|"))) {
          args.push(expr());
          while (is(",")) {
            next();
            skipNl();
            args.push(expr());
          }
        }
        noGt = saved;
        if (args.length === 1 && args[0].k === "group" && args[0].list) args = args[0].list;
        var dest = null,
          app = false;
        if (is(">") || is(">>")) {
          app = next().v === ">>";
          dest = concat();
        } else if (is("|")) throw awkErr("print | command is not supported here");
        return { k: kind, args: args, dest: dest, append: app, paren: paren };
      }
      return { k: "expr", e: expr() };
    }
    function stmt() {
      var s;
      if (is("{")) return block();
      if (is("if")) {
        next();
        expect("(");
        var c = expr();
        expect(")");
        skipNl();
        var th = stmt();
        var save = p;
        skipNl();
        if (is("else")) {
          next();
          skipNl();
          return { k: "if", c: c, th: th, el: stmt() };
        }
        p = save;
        return { k: "if", c: c, th: th };
      }
      if (is("while")) {
        next();
        expect("(");
        var wc = expr();
        expect(")");
        skipNl();
        return { k: "while", c: wc, body: stmt() };
      }
      if (is("for")) {
        next();
        expect("(");
        if (peek().t === "name" && is("in", 1) && peek(2) && peek(2).t === "name" && is(")", 3)) {
          var v = next().v;
          next();
          var arr = next().v;
          next();
          skipNl();
          return { k: "forin", v: v, arr: arr, body: stmt() };
        }
        var init = is(";") ? null : simple();
        expect(";");
        var cond = is(";") ? null : expr();
        expect(";");
        var inc = is(")") ? null : simple();
        expect(")");
        skipNl();
        return { k: "for", init: init, c: cond, inc: inc, body: stmt() };
      }
      if (is("next")) {
        next();
        s = { k: "next" };
      } else if (is("exit")) {
        next();
        s = { k: "exit", e: peek() && peek().t !== "nl" && !is("}") ? expr() : null };
      } else if (is("delete")) {
        next();
        var nm = next();
        if (!nm || nm.t !== "name") throw awkErr("syntax error in delete");
        var key = null;
        if (is("[")) {
          next();
          key = expr();
          expect("]");
        }
        s = { k: "delete", name: nm.v, key: key };
      } else if (is("getline")) throw awkErr("getline is not supported in this practice awk");
      else s = simple();
      if (peek() && peek().t !== "nl" && !is("}")) throw awkErr("syntax error" + near());
      return s;
    }
    function expr() {
      var l = ternary();
      var t = peek();
      if (t && t.t === "op" && /^(=|\+=|-=|\*=|\/=|%=|\^=)$/.test(t.v) && lval(l)) {
        next();
        skipNl();
        return { k: "assign", op: t.v, to: l, e: expr() };
      }
      return l;
    }
    function ternary() {
      var c = or();
      if (is("?")) {
        next();
        skipNl();
        var a = expr();
        skipNl();
        expect(":");
        skipNl();
        return { k: "cond", c: c, a: a, b: expr() };
      }
      return c;
    }
    function or() {
      var l = and();
      while (is("||")) {
        next();
        skipNl();
        l = { k: "or", l: l, r: and() };
      }
      return l;
    }
    function and() {
      var l = inop();
      while (is("&&")) {
        next();
        skipNl();
        l = { k: "and", l: l, r: inop() };
      }
      return l;
    }
    function inop() {
      var l = match();
      while (is("in") && peek(1) && peek(1).t === "name") {
        next();
        l = { k: "in", key: l, arr: next().v };
      }
      return l;
    }
    function match() {
      var l = cmp();
      while (is("~") || is("!~")) {
        var neg = next().v === "!~";
        l = { k: "match", l: l, r: cmp(), neg: neg };
      }
      return l;
    }
    function cmp() {
      var l = concat();
      var t = peek();
      if (t && t.t === "op" && /^(<|<=|>|>=|==|!=)$/.test(t.v) && !(noGt && t.v === ">")) {
        next();
        return { k: "cmp", op: t.v, l: l, r: concat() };
      }
      return l;
    }
    function startsOperand() {
      var t = peek();
      if (!t) return false;
      if (t.t === "num" || t.t === "str" || t.t === "name" || t.t === "func") return true;
      return t.t === "op" && (t.v === "$" || t.v === "(" || t.v === "!" || t.v === "++" || t.v === "--" || t.v === "-");
    }
    function concat() {
      var l = add();
      while (startsOperand() && !is("in") && !is("-") && !is("!")) l = { k: "cat", l: l, r: add() };
      return l;
    }
    function add() {
      var l = mul();
      while (is("+") || is("-")) {
        var op = next().v;
        l = { k: "bin", op: op, l: l, r: mul() };
      }
      return l;
    }
    function mul() {
      var l = unary();
      while (is("*") || is("/") || is("%")) {
        var op = next().v;
        l = { k: "bin", op: op, l: l, r: unary() };
      }
      return l;
    }
    function unary() {
      if (is("!")) {
        next();
        return { k: "not", e: unary() };
      }
      if (is("-")) {
        next();
        return { k: "neg", e: unary() };
      }
      if (is("+")) {
        next();
        return { k: "pos", e: unary() };
      }
      return pow();
    }
    function pow() {
      var b = post();
      if (is("^") || is("**")) {
        next();
        return { k: "bin", op: "^", l: b, r: unary() };
      }
      return b;
    }
    function post() {
      if (is("++") || is("--")) {
        var op = next().v;
        var e = post();
        if (!lval(e)) throw awkErr("syntax error: ++ or -- needs a variable");
        return { k: "incr", op: op, pre: true, e: e };
      }
      var x = primary();
      if ((is("++") || is("--")) && lval(x)) return { k: "incr", op: next().v, pre: false, e: x };
      return x;
    }
    function primary() {
      var t = next();
      if (!t) throw awkErr("syntax error: unexpected end of program");
      if (t.t === "num") return { k: "num", v: t.v };
      if (t.t === "str") return { k: "str", v: t.v };
      if (t.t === "re") return { k: "re", v: t.v };
      if (t.v === "$" && t.t === "op") {
        var f;
        if (is("++") || is("--") || is("-")) f = unary();
        else f = primary();
        return { k: "field", e: f };
      }
      if (t.v === "(" && t.t === "op") {
        var saved = noGt;
        noGt = false;
        var e = expr();
        var list = null;
        if (is(",")) {
          list = [e];
          while (is(",")) {
            next();
            list.push(expr());
          }
        }
        expect(")");
        noGt = saved;
        return { k: "group", e: e, list: list };
      }
      if (t.t === "func") {
        var args = [];
        if (t.v === "length" && !is("(")) return { k: "call", f: "length", args: [] };
        expect("(");
        var sv = noGt;
        noGt = false;
        if (!is(")")) {
          args.push(expr());
          while (is(",")) {
            next();
            args.push(expr());
          }
        }
        expect(")");
        noGt = sv;
        return { k: "call", f: t.v, args: args };
      }
      if (t.t === "name") {
        if (is("[")) {
          next();
          var keys = [expr()];
          while (is(",")) {
            next();
            keys.push(expr());
          }
          expect("]");
          return { k: "idx", name: t.v, keys: keys };
        }
        if (is("(")) throw awkErr("calling undefined function " + t.v);
        return { k: "var", name: t.v };
      }
      p--;
      throw awkErr("syntax error" + near());
    }
    return program();
  }
  function looksNum(s) {
    return /^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*$/.test(s);
  }
  function awkNum(v) {
    if (typeof v === "number") return v;
    if (v === undefined || v === null) return 0;
    var m = String(v).match(/^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?/);
    return m ? parseFloat(m[0]) : 0;
  }
  function fmtG(x, prec, upper) {
    var pr = prec === undefined ? 6 : prec || 1;
    if (x === 0) return "0";
    if (!isFinite(x)) return x > 0 ? "inf" : x < 0 ? "-inf" : "nan";
    var ex = Math.floor(Math.log(Math.abs(x)) / Math.LN10);
    var s;
    if (Math.abs(+x.toPrecision(pr)) >= Math.pow(10, ex + 1)) ex++;
    if (ex < -4 || ex >= pr) {
      s = x.toExponential(pr - 1).replace(/\.?0+e/, "e");
      s = s.replace(/e([+-])(\d)$/, "e$10$2");
    } else s = x.toFixed(Math.max(0, pr - 1 - ex)).replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
    return upper ? s.toUpperCase() : s;
  }
  function awkStr(v) {
    if (v === undefined || v === null) return "";
    if (typeof v === "number") return v === Math.floor(v) && Math.abs(v) < 1e16 ? String(v) : fmtG(v, 6);
    return String(v);
  }
  function awkFormat(fmt, args) {
    var k = 0;
    return String(fmt).replace(/%([-+ 0#]*)(\*|\d+)?(?:\.(\*|\d*))?([diouxXeEfgGcs%])/g, function (m, flags, w, prec, conv) {
      if (conv === "%") return "%";
      if (w === "*") w = String(awkNum(args[k++]));
      if (prec === "*") prec = String(awkNum(args[k++]));
      var v = args[k++];
      var pr = prec === undefined ? undefined : parseInt(prec || "0", 10);
      var s;
      var num = awkNum(v);
      var numeric = true;
      switch (conv) {
        case "d":
        case "i":
        case "u":
          s = String(Math.abs(num < 0 ? Math.ceil(num) : Math.floor(num)));
          break;
        case "o":
          s = Math.floor(Math.abs(num)).toString(8);
          break;
        case "x":
        case "X":
          s = Math.floor(Math.abs(num)).toString(16);
          if (conv === "X") s = s.toUpperCase();
          break;
        case "e":
        case "E":
          s = Math.abs(num)
            .toExponential(pr === undefined ? 6 : pr)
            .replace(/e([+-])(\d)$/, "e$10$2");
          if (conv === "E") s = s.toUpperCase();
          break;
        case "f":
          s = Math.abs(num).toFixed(pr === undefined ? 6 : pr);
          break;
        case "g":
        case "G":
          s = fmtG(Math.abs(num), pr, conv === "G");
          break;
        case "c":
          numeric = false;
          s = typeof v === "number" ? String.fromCharCode(v) : awkStr(v).charAt(0);
          break;
        default:
          numeric = false;
          s = awkStr(v);
          if (pr !== undefined) s = s.slice(0, pr);
      }
      if (numeric) {
        var sign = num < 0 && /[^0.]/.test(s) ? "-" : flags.indexOf("+") >= 0 ? "+" : flags.indexOf(" ") >= 0 ? " " : "";
        var width = w ? parseInt(w, 10) : 0;
        if (flags.indexOf("0") >= 0 && flags.indexOf("-") < 0) while (sign.length + s.length < width) s = "0" + s;
        s = sign + s;
      }
      if (w) s = flags.indexOf("-") >= 0 ? pad(s, parseInt(w, 10), true) : pad(s, parseInt(w, 10));
      return s;
    });
  }
  function awkRun(items, io, opts, files) {
    var sh = io.sh;
    var V = { FS: opts.FS, OFS: " ", ORS: "\n", NR: 0, NF: 0, FNR: 0, FILENAME: "", SUBSEP: "\u001c", RSTART: 0, RLENGTH: -1 };
    for (var vk in opts.vars) V[vk] = opts.vars[vk];
    var A = {}; // arrays
    var rec = "",
      F = [];
    var steps = 0;
    var written = {};
    var NEXT = {},
      EXIT = { code: 0 };
    function split(s, fs) {
      if (fs === " ") {
        s = s.replace(/^[ \t\n]+|[ \t\n]+$/g, "");
        return s === "" ? [] : s.split(/[ \t\n]+/);
      }
      if (s === "") return [];
      if (fs.length === 1 && fs !== "\\") return s.split(fs);
      return s.split(new RegExp(fs));
    }
    function setRec(s) {
      rec = s;
      F = split(s, awkStr(V.FS));
      V.NF = F.length;
    }
    function getField(i) {
      i = Math.floor(awkNum(i));
      if (i < 0) throw awkErr("trying to access out of range field " + i);
      if (i === 0) return rec;
      return i <= F.length ? F[i - 1] : "";
    }
    function setField(i, v) {
      i = Math.floor(awkNum(i));
      if (i === 0) return setRec(awkStr(v));
      while (F.length < i) F.push("");
      F[i - 1] = awkStr(v);
      V.NF = F.length;
      rec = F.join(awkStr(V.OFS));
    }
    function arr(name) {
      if (V[name] !== undefined && typeof V[name] !== "object") throw awkErr("can't use scalar " + name + " as array");
      if (!A[name]) A[name] = {};
      return A[name];
    }
    function keyOf(n) {
      return n.keys
        .map(function (k) {
          return awkStr(ev(k));
        })
        .join(V.SUBSEP);
    }
    function get(n) {
      if (n.k === "var") return A[n.name] ? (function () { throw awkErr("can't use array " + n.name + " in scalar context"); })() : V[n.name];
      if (n.k === "field") return getField(ev(n.e));
      return arr(n.name)[keyOf(n)];
    }
    function set(n, v) {
      if (n.k === "var") {
        V[n.name] = v;
        if (n.name === "NF") {
          F = F.slice(0, awkNum(v));
          rec = F.join(awkStr(V.OFS));
        }
      } else if (n.k === "field") setField(ev(n.e), v);
      else arr(n.name)[keyOf(n)] = v;
      return v;
    }
    function truth(v) {
      if (typeof v === "number") return v !== 0;
      if (v === undefined) return false;
      return looksNum(v) ? awkNum(v) !== 0 : v !== "";
    }
    function numLike(v) {
      return typeof v === "number" || v === undefined || looksNum(v);
    }
    function toRe(n) {
      var src = n.k === "re" ? n.v : awkStr(ev(n));
      try {
        return new RegExp(posixClasses(src));
      } catch (e) {
        throw awkErr("invalid regular expression /" + src + "/");
      }
    }
    function ev(n) {
      var a, b;
      switch (n.k) {
        case "num":
          return n.v;
        case "str":
          return n.v;
        case "re":
          return toRe(n).test(rec) ? 1 : 0;
        case "var":
        case "field":
        case "idx":
          return get(n);
        case "group":
          return ev(n.e);
        case "assign":
          if (n.op === "=") return set(n.to, ev(n.e));
          b = awkNum(ev(n.e));
          a = awkNum(get(n.to));
          return set(n.to, arith(n.op.charAt(0), a, b));
        case "cond":
          return truth(ev(n.c)) ? ev(n.a) : ev(n.b);
        case "or":
          return truth(ev(n.l)) || truth(ev(n.r)) ? 1 : 0;
        case "and":
          return truth(ev(n.l)) && truth(ev(n.r)) ? 1 : 0;
        case "not":
          return truth(ev(n.e)) ? 0 : 1;
        case "neg":
          return -awkNum(ev(n.e));
        case "pos":
          return awkNum(ev(n.e));
        case "in":
          return Object.prototype.hasOwnProperty.call(arr(n.arr), awkStr(ev(n.key))) ? 1 : 0;
        case "match":
          var hit = toRe(n.r).test(awkStr(ev(n.l)));
          return hit !== n.neg ? 1 : 0;
        case "cmp":
          a = ev(n.l);
          b = ev(n.r);
          var d;
          if (numLike(a) && numLike(b)) d = awkNum(a) - awkNum(b);
          else {
            a = awkStr(a);
            b = awkStr(b);
            d = a < b ? -1 : a > b ? 1 : 0;
          }
          return { "<": d < 0, "<=": d <= 0, ">": d > 0, ">=": d >= 0, "==": d === 0, "!=": d !== 0 }[n.op] ? 1 : 0;
        case "cat":
          return awkStr(ev(n.l)) + awkStr(ev(n.r));
        case "bin":
          return arith(n.op, awkNum(ev(n.l)), awkNum(ev(n.r)));
        case "incr":
          a = awkNum(get(n.e));
          set(n.e, n.op === "++" ? a + 1 : a - 1);
          return n.pre ? (n.op === "++" ? a + 1 : a - 1) : a;
        case "call":
          return call(n);
      }
      throw awkErr("internal: unknown node");
    }
    function arith(op, a, b) {
      if (op === "+") return a + b;
      if (op === "-") return a - b;
      if (op === "*") return a * b;
      if (op === "^") return Math.pow(a, b);
      if (b === 0) throw awkErr(op === "/" ? "division by zero" : "division by zero in %");
      if (op === "/") return a / b;
      return a % b;
    }
    function call(n) {
      var g = n.args;
      var s;
      switch (n.f) {
        case "length":
          if (!g.length) return rec.length;
          if (g[0].k === "var" && A[g[0].name]) return Object.keys(A[g[0].name]).length;
          return awkStr(ev(g[0])).length;
        case "substr":
          s = awkStr(ev(g[0]));
          var st = Math.round(awkNum(ev(g[1])));
          var ln = g[2] ? Math.round(awkNum(ev(g[2]))) : Infinity;
          var from = Math.max(st, 1),
            to = Math.min(st + ln, s.length + 1);
          return to > from ? s.slice(from - 1, to - 1) : "";
        case "index":
          return awkStr(ev(g[0])).indexOf(awkStr(ev(g[1]))) + 1;
        case "split":
          if (!g[1] || g[1].k !== "var") throw awkErr("split: second argument must be an array name");
          var parts = split(awkStr(ev(g[0])), g[2] ? (g[2].k === "re" ? g[2].v : awkStr(ev(g[2]))) : awkStr(V.FS));
          var target = (A[g[1].name] = {});
          parts.forEach(function (x, i) {
            target[i + 1] = x;
          });
          return parts.length;
        case "int":
          var x = awkNum(ev(g[0]));
          return x < 0 ? Math.ceil(x) : Math.floor(x);
        case "tolower":
          return awkStr(ev(g[0])).toLowerCase();
        case "toupper":
          return awkStr(ev(g[0])).toUpperCase();
        case "sprintf":
          return awkFormat(
            awkStr(ev(g[0])),
            g.slice(1).map(function (e) {
              return ev(e);
            })
          );
        case "sqrt":
          return Math.sqrt(awkNum(ev(g[0])));
        case "log":
          return Math.log(awkNum(ev(g[0])));
        case "exp":
          return Math.exp(awkNum(ev(g[0])));
        case "match":
          var mm = toRe(g[1]).exec(awkStr(ev(g[0])));
          V.RSTART = mm ? mm.index + 1 : 0;
          V.RLENGTH = mm ? mm[0].length : -1;
          return V.RSTART;
        case "sub":
        case "gsub":
          var re = toRe(g[0]);
          var tgt = g[2] || { k: "field", e: { k: "num", v: 0 } };
          s = awkStr(get(tgt));
          var rep = awkStr(ev(g[1]));
          var count = 0;
          var res = s.replace(new RegExp(re.source, n.f === "gsub" ? "g" : ""), function (m0) {
            count++;
            return rep.replace(/\\&|&/g, function (z) {
              return z === "&" ? m0 : "&";
            });
          });
          if (count) set(tgt, res);
          return count;
      }
      throw awkErr("function " + n.f + " is not supported");
    }
    function out(text, st) {
      if (!st.dest) return io.out(text);
      var f = awkStr(ev(st.dest));
      var e = sh.writeFile(f, text, st.append || !!written[f]);
      written[f] = 1;
      if (e) throw awkErr("can't redirect to " + f + " (" + e + ")");
    }
    function exec(st) {
      if (++steps > 200000) throw awkErr("stopped: the program ran too long (a loop that never ends?)");
      var i;
      switch (st.k) {
        case "block":
          for (i = 0; i < st.body.length; i++) exec(st.body[i]);
          return;
        case "expr":
          ev(st.e);
          return;
        case "print":
          var vals = st.args.length
            ? st.args.map(function (e) {
                var v = ev(e);
                return typeof v === "number" ? awkStr(v) : awkStr(v);
              })
            : [rec];
          out(vals.join(awkStr(V.OFS)) + awkStr(V.ORS), st);
          return;
        case "printf":
          if (!st.args.length) throw awkErr("printf: no format");
          out(
            awkFormat(
              awkStr(ev(st.args[0])),
              st.args.slice(1).map(function (e) {
                return ev(e);
              })
            ),
            st
          );
          return;
        case "if":
          if (truth(ev(st.c))) exec(st.th);
          else if (st.el) exec(st.el);
          return;
        case "while":
          while (truth(ev(st.c))) {
            if (++steps > 200000) throw awkErr("stopped: the loop ran too long");
            exec(st.body);
          }
          return;
        case "for":
          if (st.init) exec(st.init);
          while (!st.c || truth(ev(st.c))) {
            if (++steps > 200000) throw awkErr("stopped: the loop ran too long");
            exec(st.body);
            if (st.inc) exec(st.inc);
          }
          return;
        case "forin":
          Object.keys(arr(st.arr)).forEach(function (k) {
            V[st.v] = k;
            exec(st.body);
          });
          return;
        case "next":
          throw NEXT;
        case "exit":
          EXIT.code = st.e ? awkNum(ev(st.e)) : 0;
          throw EXIT;
        case "delete":
          if (st.key) delete arr(st.name)[awkStr(ev(st.key))];
          else A[st.name] = {};
          return;
      }
    }
    function phase(when) {
      items.forEach(function (it) {
        if (it.when === when) exec(it.action);
      });
    }
    var exited = false;
    try {
      phase("BEGIN");
    } catch (e) {
      if (e === EXIT) exited = true;
      else throw e;
    }
    var hasMain = items.some(function (it) {
      return it.when !== "BEGIN";
    });
    var code = 0;
    if (!exited && hasMain) {
      var srcs = files.length ? files : ["-"];
      for (var fi = 0; fi < srcs.length && !exited; fi++) {
        var text = srcs[fi] === "-" ? io.stdin || "" : readArg(io, "awk", srcs[fi]);
        if (text === null) {
          code = 2;
          continue;
        }
        V.FILENAME = srcs[fi] === "-" ? "" : srcs[fi];
        V.FNR = 0;
        var ls = lines(text);
        for (var li = 0; li < ls.length; li++) {
          V.NR++;
          V.FNR++;
          setRec(ls[li]);
          try {
            for (var k = 0; k < items.length; k++) {
              var it = items[k];
              if (it.when !== "main") continue;
              if (it.pattern && !truth(ev(it.pattern))) continue;
              if (it.action) exec(it.action);
              else io.out(rec + awkStr(V.ORS));
            }
          } catch (e) {
            if (e === NEXT) continue;
            if (e === EXIT) {
              exited = true;
              break;
            }
            throw e;
          }
        }
      }
    }
    try {
      phase("END");
    } catch (e) {
      if (e !== EXIT) throw e;
    }
    return EXIT.code || code;
  }
  def("awk", "a small language for columns: awk '{print $2}' prints the 2nd field of each line", { F: "field separator, e.g. -F, or -F: or -F=", v: "set a variable first: -v n=3" }, function (a, io) {
    var opts = { FS: " ", vars: {} };
    var i = 0;
    for (; i < a.length; i++) {
      var x = a[i];
      if (x === "--") {
        i++;
        break;
      }
      if (x.indexOf("-F") === 0) {
        var fs = x.length > 2 ? x.slice(2) : a[++i];
        if (fs === undefined) return io.err("awk: option requires an argument -- F\n"), 2;
        opts.FS = fs === "t" || fs === "\\t" ? "\t" : fs;
      } else if (x.indexOf("-v") === 0) {
        var asg = x.length > 2 ? x.slice(2) : a[++i];
        var m = asg && asg.match(/^([A-Za-z_]\w*)=(.*)$/);
        if (!m) return io.err("awk: invalid -v argument\n"), 2;
        opts.vars[m[1]] = m[2];
      } else if (x === "-f") return io.err("awk: -f (program from a file) is not supported here\n"), 2;
      else break;
    }
    var src = a[i];
    if (src === undefined) return io.err("usage: awk [-F fs][-v var=value] 'prog' [file ...]\n"), 2;
    try {
      return awkRun(awkParse(src), io, opts, a.slice(i + 1));
    } catch (e) {
      if (e && e.awk) {
        io.err("awk: " + e.awk + "\n");
        return 2;
      }
      throw e;
    }
  });
  COMMANDS.awk.more = "This practice awk understands '{print $1, $3}', -F, -v, patterns (/re/, $3 == \"val\", NR > 1), BEGIN/END, variables and arrays (s += $2; c[$1]++), if/for/while, printf, split, substr, length and friends. Not supported: getline, user-defined functions, range patterns";

  // ----- sed: substitutions and line selection -----
  def("sed", "stream editor: sed 's/old/new/g' replaces text; sed -n '5p' prints line 5", { n: "print only lines the script asks for (with p)", E: "extended regular expressions", i: "edit the file in place" }, function (a, io) {
    var g = getopts(a, { bool: "nErI", arg: "e" }, "sed");
    var inPlace = false;
    a = a.filter(function (x) {
      if (x === "-i") {
        inPlace = true;
        return false;
      }
      return true;
    });
    g = getopts(a, { bool: "nEr", arg: "e" }, "sed");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var rest = g.rest.slice();
    var script = g.o.e !== undefined ? g.o.e : rest.shift();
    if (script === undefined) return io.err("Usage: sed [OPTION]... {script} [input-file]...\n"), 1;
    var ere = g.o.E || g.o.r;
    function rx(s, flags) {
      return new RegExp(posixClasses(ere ? s : breToJs(s)), flags || "");
    }
    // parse "addr[,addr]cmd" pieces separated by ; or newlines
    var cmds = [];
    var i = 0;
    function addr() {
      var m;
      var s = script.slice(i);
      if ((m = s.match(/^\d+/))) {
        i += m[0].length;
        return { n: parseInt(m[0], 10) };
      }
      if (s.charAt(0) === "$") {
        i++;
        return { last: true };
      }
      if (s.charAt(0) === "/") {
        var j = i + 1,
          r = "";
        while (j < script.length && script[j] !== "/") {
          if (script[j] === "\\" && script[j + 1] === "/") {
            r += "/";
            j += 2;
          } else r += script[j++];
        }
        i = j + 1;
        return { re: rx(r) };
      }
      return null;
    }
    try {
      while (i < script.length) {
        while (i < script.length && /[\s;]/.test(script[i])) i++;
        if (i >= script.length) break;
        var c = { a1: addr(), a2: null };
        if (c.a1 && script[i] === ",") {
          i++;
          c.a2 = addr();
        }
        var ch = script[i++];
        c.cmd = ch;
        if (ch === "s") {
          var dl = script[i++];
          var parts = [],
            cur = "";
          while (i < script.length && parts.length < 2) {
            if (script[i] === "\\" && script[i + 1] === dl) {
              cur += dl;
              i += 2;
            } else if (script[i] === dl) {
              parts.push(cur);
              cur = "";
              i++;
            } else cur += script[i++];
          }
          if (parts.length < 2) throw { msg: "sed: -e expression #1, char " + i + ": unterminated `s' command" };
          var fl = "";
          while (i < script.length && /[gpiI0-9]/.test(script[i])) fl += script[i++];
          c.re = rx(parts[0], (fl.indexOf("g") >= 0 ? "g" : "") + (/[iI]/.test(fl) ? "i" : ""));
          c.rep = parts[1].replace(/\$/g, "$$$$").replace(/\\(\d)/g, "$$$1").replace(/\\&/g, "\u0000").replace(/&/g, "$$&").replace(/\u0000/g, "&").replace(/\\n/g, "\n");
          c.p = fl.indexOf("p") >= 0;
        } else if ("pdq=".indexOf(ch) < 0 || !ch) throw { msg: "sed: -e expression #1, char " + i + ": unknown command: `" + (ch || "") + "'" };
        cmds.push(c);
      }
    } catch (e) {
      if (e.msg) return io.err(e.msg + "\n"), 1;
      return io.err("sed: invalid regular expression\n"), 1;
    }
    function edit(text) {
      var ls = lines(text);
      var res = "";
      var ranges = cmds.map(function () {
        return false;
      });
      for (var n = 0; n < ls.length; n++) {
        var line = ls[n];
        var del = false,
          quit = false;
        for (var k = 0; k < cmds.length && !del; k++) {
          var c = cmds[k];
          var hit = function (ad) {
            return ad.n ? ad.n === n + 1 : ad.last ? n === ls.length - 1 : ad.re.test(line);
          };
          var on = true;
          if (c.a1 && !c.a2) on = hit(c.a1);
          else if (c.a1 && c.a2) {
            if (ranges[k]) {
              on = true;
              if (hit(c.a2) || (c.a2.n && n + 1 >= c.a2.n)) ranges[k] = false;
            } else if (hit(c.a1)) {
              on = true;
              ranges[k] = !(c.a2.n && c.a2.n <= n + 1) && !(c.a2.re && false);
            } else on = false;
          }
          if (!on) continue;
          if (c.cmd === "p") res += line + "\n";
          else if (c.cmd === "d") del = true;
          else if (c.cmd === "=") res += n + 1 + "\n";
          else if (c.cmd === "q") quit = true;
          else if (c.cmd === "s") {
            c.re.lastIndex = 0;
            if (c.re.test(line)) {
              c.re.lastIndex = 0;
              line = line.replace(c.re, c.rep);
              if (c.p) res += line + "\n";
            }
          }
        }
        if (!del && !g.o.n) res += line + "\n";
        if (quit) break;
      }
      return res;
    }
    if (inPlace) {
      var code = 0;
      rest.forEach(function (f) {
        var t = readArg(io, "sed", f);
        if (t === null) {
          code = 2;
          return;
        }
        var e = io.sh.writeFile(f, edit(t), false);
        if (e) {
          io.err("sed: couldn't edit " + f + ": " + e + "\n");
          code = 4;
        }
      });
      return code;
    }
    var all = "";
    var rc = inputs(io, "sed", rest, function (t) {
      all += t;
    });
    io.out(edit(all));
    return rc;
  });

  def("printf", "print formatted text: printf '%s has %d lines\\n' name 30", {}, function (a, io) {
    if (!a.length) return io.err("printf: usage: printf format [arguments]\n"), 2;
    var fmt = a[0].replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\\\/g, "\\");
    var args = a.slice(1).map(function (x) {
      return looksNum(x) ? parseFloat(x) : x;
    });
    var n = (fmt.match(/%[^%]/g) || []).length;
    var k = 0;
    do {
      io.out(awkFormat(fmt, args.slice(k, k + Math.max(n, 1))));
      k += n;
    } while (n && k < args.length);
  });

  // ---------- the shell ----------
  function Shell(conf) {
    this.conf = conf || {};
    this.reset();
  }
  Shell.prototype.reset = function () {
    this.fs = buildFS(this.conf.files);
    this.env = { HOME: HOME, USER: "alice", LOGNAME: "alice", SHELL: "/bin/bash", PATH: "/home/alice/.local/bin:/usr/local/bin:/usr/bin:/bin", LANG: "C.UTF-8", TERM: "xterm-256color", HOSTNAME: "gpu01" };
    this.exported = { HOME: 1, USER: 1, LOGNAME: 1, SHELL: 1, PATH: 1, LANG: 1, TERM: 1, HOSTNAME: 1, PWD: 1, OLDPWD: 1 };
    var start = this.conf.cwd ? normPath(this.conf.cwd, HOME) : HOME;
    var r = walk(this.fs, start, true);
    this.cwd = r && r.node.type === "d" ? start : HOME;
    this.env.PWD = this.cwd;
    this.aliases = { ll: "ls -alh", la: "ls -A", gpu: "nvidia-smi" };
    this.history = [];
    this.status = 0;
    this.ticks = 0;
    this.lastOutput = "";
    this.lastLine = "";
    this.clearScreen = false;
  };
  Shell.prototype.now = function () {
    return T0 + this.ticks * 7000;
  };
  Shell.prototype.abs = function (p) {
    return normPath(p, this.cwd);
  };
  Shell.prototype.lookup = function (p, follow) {
    return walk(this.fs, this.abs(p), follow);
  };
  Shell.prototype.prompt = function () {
    var c = this.cwd;
    if (c === HOME) c = "~";
    else if (c.indexOf(HOME + "/") === 0) c = "~" + c.slice(HOME.length);
    return "alice@gpu01:" + c + "$ ";
  };
  // Write text to a file (create or replace, or append). Returns an error message or null.
  Shell.prototype.writeFile = function (p, text, append) {
    var abs = this.abs(p);
    var r = walk(this.fs, abs, true);
    if (r) {
      if (r.node.isNull) return null;
      if (r.node.type === "d") return p + ": Is a directory";
      if (r.node.owner !== "alice" && r.node.mode.charAt(7) !== "w") return p + ": Permission denied";
      r.node.content = append ? r.node.content + text : text;
      delete r.node.size;
      r.node.mtime = this.now();
      return null;
    }
    var pr = walk(this.fs, dirname(abs), true);
    if (!pr || pr.node.type !== "d") return p + ": No such file or directory";
    if (!canWrite(pr.node)) return p + ": Permission denied";
    pr.node.kids[basename(abs)] = mkNode("f", { content: text, mtime: this.now() });
    return null;
  };
  // Expand one word: $VARS, ~, then globs against the filesystem. Returns a list of strings.
  Shell.prototype.expand = function (word) {
    var self = this;
    var ps = pieces(word);
    var str = "",
      pat = "",
      glob = false;
    ps.forEach(function (p, idx) {
      var s = p.s;
      if (p.q === 0 && idx === 0 && (s === "~" || s.indexOf("~/") === 0)) s = HOME + s.slice(1);
      if (p.q !== 1)
        s = s.replace(/\$(\{(\w+)\}|(\w+)|\?)/g, function (m, a, b, c) {
          if (m === "$?") return String(self.status);
          var v = self.env[b || c];
          return v === undefined ? "" : v;
        });
      str += s;
      if (p.q === 0) {
        if (/[*?[]/.test(s)) glob = true;
        pat += s;
      } else pat += s.replace(/[*?[\]]/g, "\\$&");
    });
    if (glob) {
      var m = this.glob(pat);
      if (m.length) return m;
    }
    if (str === "" && ps.every(function (p) { return p.q === 0; })) return [];
    return [str];
  };
  Shell.prototype.glob = function (pat) {
    var self = this;
    var absolute = pat.charAt(0) === "/";
    var segs = pat.split("/").filter(Boolean);
    var res = [absolute ? "/" : ""];
    segs.forEach(function (seg) {
      var next = [];
      var wild = /(^|[^\\])[*?[]/.test(seg);
      var lit = seg.replace(/\\(.)/g, "$1");
      res.forEach(function (base) {
        var dirp = base === "" ? "." : base;
        var join = function (n) {
          return base === "" ? n : base === "/" ? "/" + n : base + "/" + n;
        };
        if (!wild) {
          if (self.lookup(join(lit), false)) next.push(join(lit));
          return;
        }
        var r = self.lookup(dirp, true);
        if (!r || r.node.type !== "d") return;
        var re = globRe(seg.replace(/\\(.)/g, "$1"));
        Object.keys(r.node.kids)
          .sort()
          .forEach(function (n) {
            if (n.charAt(0) === "." && seg.charAt(0) !== ".") return;
            if (re.test(n)) next.push(join(n));
          });
      });
      res = next;
    });
    return res.filter(function (x) {
      return x !== "" && x !== "/";
    });
  };
  // Run one line. Returns {out: [{text, err}], code}.
  Shell.prototype.run = function (line) {
    var self = this;
    var shown = [];
    this.ticks++;
    this.clearScreen = false;
    function show(text, err) {
      if (text) shown.push({ text: text, err: !!err });
    }
    if (/\S/.test(line)) {
      this.history.push(line);
      if (this.history.length > 500) this.history.shift();
    }
    this.lastLine = line;
    try {
      var lists = parse(tokenize(line));
      var skip = false;
      for (var i = 0; i < lists.length; i++) {
        if (!skip) this.status = this.runPipeline(lists[i].cmds, show);
        var sep = lists[i].sep;
        skip = (sep === "&&" && this.status !== 0) || (sep === "||" && this.status === 0);
      }
    } catch (e) {
      if (e && e.msg) {
        show(e.msg + "\n", true);
        this.status = 2;
      } else {
        show("bash: internal error\n", true);
        this.status = 1;
        if (window.console && console.error) console.error(e);
      }
    }
    this.lastOutput = shown
      .map(function (s) {
        return s.text;
      })
      .join("");
    return { out: shown, code: this.status };
  };
  Shell.prototype.runPipeline = function (cmds, show) {
    var self = this;
    var stdin = null;
    var code = 0;
    for (var i = 0; i < cmds.length; i++) {
      var c = cmds[i];
      var argv = [];
      c.argv.forEach(function (w) {
        argv = argv.concat(self.expand(w));
      });
      var outTo = null,
        errTo = "screen",
        inFrom = null;
      var redirErr = null;
      c.redir.forEach(function (r) {
        if (r.op === "2>&1") {
          errTo = "out";
          return;
        }
        var t = self.expand(r.word);
        if (t.length !== 1) {
          redirErr = "bash: " + pieces(r.word).map(function (p) { return p.s; }).join("") + ": ambiguous redirect";
          return;
        }
        if (r.op === "<") inFrom = t[0];
        else if (r.op === "2>" || r.op === "2>>") errTo = { path: t[0], append: r.op === "2>>" };
        else if (r.op === "&>") {
          outTo = { path: t[0], append: false };
          errTo = "out";
        } else outTo = { path: t[0], append: r.op === ">>" };
      });
      if (redirErr) {
        show(redirErr + "\n", true);
        stdin = "";
        code = 1;
        continue;
      }
      var outBuf = "",
        errBuf = "";
      var last = i === cmds.length - 1;
      var io = {
        sh: self,
        stdin: stdin,
        tty: last && !outTo,
        out: function (t) {
          outBuf += t;
        },
        err: function (t) {
          if (errTo === "out") outBuf += t;
          else errBuf += t;
        },
      };
      if (inFrom !== null) {
        var r = self.lookup(inFrom, true);
        if (!r || r.node.type !== "f") {
          show("bash: " + inFrom + ": No such file or directory\n", true);
          stdin = "";
          code = 1;
          continue;
        }
        io.stdin = r.node.content;
      }
      // create the output file first, as bash does (so "> x" makes an empty file even if the command fails)
      if (outTo && !outTo.append) {
        var e1 = self.writeFile(outTo.path, "", false);
        if (e1) {
          show("bash: " + e1 + "\n", true);
          stdin = "";
          code = 1;
          continue;
        }
      }
      if (!argv.length) code = 0;
      else code = self.runCommand(argv, io);
      if (outTo) {
        var e2 = self.writeFile(outTo.path, outBuf, true);
        if (e2) show("bash: " + e2 + "\n", true);
        outBuf = "";
      }
      if (errBuf) {
        if (errTo === "screen") show(errBuf, true);
        else if (errTo && errTo.path) self.writeFile(errTo.path, errBuf, errTo.append || false);
      }
      if (last) show(outBuf, false);
      stdin = outBuf;
    }
    return code;
  };
  Shell.prototype.runCommand = function (argv, io) {
    var name = argv[0];
    var m = name.match(/^([A-Za-z_]\w*)=(.*)$/);
    if (m) {
      if (argv.length === 1) {
        this.env[m[1]] = m[2];
        return 0;
      }
      return this.runCommand(argv.slice(1), io); // VAR=x cmd: run cmd (the variable is ignored here)
    }
    var al = this.aliases[name];
    if (al && !io.inAlias) {
      io.inAlias = true;
      return this.runCommand(al.split(/\s+/).concat(argv.slice(1)), io);
    }
    var c = COMMANDS[name];
    if (!c) {
      if (/\//.test(name)) {
        var r = this.lookup(name, true);
        io.err("bash: " + name + ": " + (r ? (r.node.type === "d" ? "Is a directory" : "Permission denied") : "No such file or directory") + "\n");
        return r ? 126 : 127;
      }
      io.err("bash: " + name + ": command not found\n");
      return 127;
    }
    var code;
    try {
      code = c.run(argv.slice(1), io);
    } catch (e) {
      if (window.console && console.error) console.error(e);
      io.err("bash: internal error\n");
      return 1;
    }
    return typeof code === "number" ? code : 0;
  };
  // One line explaining a command line, from the commands' descriptions and option phrases.
  Shell.prototype.explain = function (line) {
    var parts = [];
    var lists;
    try {
      lists = parse(tokenize(line));
    } catch (e) {
      return "";
    }
    lists.forEach(function (l) {
      l.cmds.forEach(function (c) {
        if (!c.argv.length) return;
        var w = c.argv.map(function (wd) {
          return pieces(wd)
            .map(function (p) {
              return p.s;
            })
            .join("");
        });
        var name = w[0];
        if (/^\w+=/.test(name)) {
          parts.push(name + ": set a shell variable");
          return;
        }
        var cm = COMMANDS[name];
        if (!cm) {
          parts.push(name + ": not a command this shell knows");
          return;
        }
        var fl = [];
        w.slice(1).forEach(function (a) {
          if (/^-[A-Za-z]+$/.test(a) && name !== "echo")
            a.slice(1)
              .split("")
              .forEach(function (ch) {
                if (cm.flags[ch] && fl.indexOf(cm.flags[ch]) < 0) fl.push("-" + ch + " " + cm.flags[ch]);
              });
          else if (/^--/.test(a) && cm.flags[a.split("=")[0]]) fl.push(a.split("=")[0] + " " + cm.flags[a.split("=")[0]]);
        });
        parts.push(w.join(" ") + ": " + cm.desc + (fl.length ? " (" + fl.join(", ") + ")" : ""));
      });
      l.cmds.forEach(function (c) {
        c.redir.forEach(function (r) {
          var t = r.word
            ? pieces(r.word)
                .map(function (p) {
                  return p.s;
                })
                .join("")
            : "";
          var d = { ">": "write output to " + t + " (replacing it)", ">>": "append output to " + t, "2>": t === "/dev/null" ? "throw error messages away" : "send errors to " + t, "2>&1": "send errors where the output goes", "<": "read input from " + t, "&>": "send output and errors to " + t }[r.op];
          if (d) parts.push(r.op + (r.word ? " " + t : "") + ": " + d);
        });
      });
    });
    if (lists.length > 1 && line.indexOf("&&") >= 0) parts.push("&&: run the next command only if the previous one succeeded");
    var s = parts.join("; ");
    if (line.indexOf("|") >= 0 && line.indexOf("||") < 0) s = "Pipeline, each output feeds the next command. " + s;
    return s;
  };

  // ---------- the widget ----------
  // config: files ({path: content}, adds or replaces files; a path ending in / makes a directory),
  // cwd (start directory), tasks ([{prompt, hint, check}]).
  // check: {type: "cwd", path} | {type: "exists", path, kind: "file"|"dir"} | {type: "output_contains", text} | {type: "output_not_contains", text} |
  //        {type: "command_matches", regex} | {type: "file_contains", path, text} | {type: "file_not_contains", path, text}
  //        or an array of checks that must all pass.
  window.NBWidgets.register("terminal", function (root, c) {
    var sh = new Shell({ files: c.files, cwd: c.cwd });
    var tasks = Array.isArray(c.tasks) ? c.tasks : [];
    var taskIdx = 0;
    var MAXLINES = 400;

    var taskBox = htmlEl("div", { class: "nbw-out", style: "text-align: left; margin: 0 0 0.4rem; font-size: 0.9rem;" }, root);
    var term = htmlEl("div", {
      class: "nbw-text",
      role: "log",
      "aria-label": "Practice terminal",
      style: "box-sizing: border-box; height: 320px; overflow-y: auto; text-align: left; white-space: pre-wrap; word-break: break-all; line-height: 1.35; font-size: 14px; cursor: text; margin: 0;",
    }, root);
    var scroll = htmlEl("div", {}, term);
    var inLine = htmlEl("div", { style: "display: flex; align-items: baseline;" }, term);
    var promptEl = htmlEl("span", { style: "white-space: pre; font-weight: 600;" }, inLine);
    var input = htmlEl("input", {
      type: "text",
      autocomplete: "off",
      autocapitalize: "off",
      autocorrect: "off",
      spellcheck: "false",
      "aria-label": "Command line",
      style: "flex: 1 1 auto; min-width: 4em; border: 0; outline: none; padding: 0; margin: 0; background: transparent; color: inherit; font-family: inherit; font-size: 16px; line-height: inherit;",
    }, inLine);
    var appBox = htmlEl("div", { style: "display: none;" }, term);
    var tools = H.controls(root);
    tools.className += " nbw-buttons";
    var hintBtn = null;
    if (tasks.length)
      hintBtn = H.button(tools, "Hint", function () {
        var t = tasks[taskIdx];
        if (t) say(t.hint ? "Hint: " + t.hint : "No hint for this task.");
        else say("All tasks are done.");
        focusInput();
      });
    H.button(tools, "Reset", function () {
      reset();
      focusInput();
    });
    var out = H.readout(root);

    function focusInput() {
      try {
        if (appBox.style.display === "none") input.focus();
      } catch (e) {}
    }
    function addLine(textStr, cls) {
      var d = htmlEl("div", cls ? { class: cls } : {}, scroll);
      d.textContent = textStr === "" ? "\u00a0" : textStr;
      while (scroll.childNodes.length > MAXLINES) scroll.removeChild(scroll.firstChild);
      return d;
    }
    function addText(t) {
      lines(t).forEach(function (l) {
        addLine(l);
      });
    }
    function scrollDown() {
      term.scrollTop = term.scrollHeight;
    }
    function say(msg) {
      out.textContent = msg;
    }
    function showPrompt() {
      promptEl.textContent = sh.prompt();
    }
    function drawTasks() {
      clear(taskBox);
      if (!tasks.length) {
        taskBox.textContent = "Type help to see the commands you can try.";
        return;
      }
      if (taskIdx >= tasks.length) {
        taskBox.textContent = "\u2713 All " + tasks.length + " tasks done. Keep exploring, or press Reset to start again.";
        return;
      }
      var b = htmlEl("b", {}, taskBox, "Task " + (taskIdx + 1) + " of " + tasks.length + ": ");
      taskBox.appendChild(document.createTextNode(tasks[taskIdx].prompt || ""));
      var done = htmlEl("div", { style: "font-size: 0.8rem;" }, taskBox);
      done.textContent = tasks
        .map(function (t, i) {
          return i < taskIdx ? "\u2713" : i === taskIdx ? "\u25b8" : "\u00b7";
        })
        .join(" ");
      return b;
    }
    function checkOne(ch) {
      if (!ch) return false;
      if (Array.isArray(ch))
        return ch.every(function (x) {
          return checkOne(x);
        });
      var r;
      switch (ch.type) {
        case "cwd":
          r = walk(sh.fs, normPath(ch.path, HOME), true);
          var here = walk(sh.fs, sh.cwd, true);
          return sh.cwd === normPath(ch.path, HOME) || !!(r && here && r.real === here.real);
        case "exists":
          r = walk(sh.fs, normPath(ch.path, HOME), true);
          if (!r) return false;
          return !ch.kind || (ch.kind === "dir" ? r.node.type === "d" : r.node.type === "f");
        case "output_contains":
          return sh.lastOutput.indexOf(ch.text) >= 0;
        case "output_not_contains":
          return sh.lastOutput.indexOf(ch.text) < 0;
        case "command_matches":
          try {
            return new RegExp(ch.regex).test(sh.lastLine);
          } catch (e) {
            return false;
          }
        case "file_contains":
        case "file_not_contains":
          r = walk(sh.fs, normPath(ch.path, HOME), true);
          var has = !!(r && r.node.type === "f" && r.node.content.indexOf(ch.text) >= 0);
          if (ch.type === "file_contains") return has;
          return !!(r && r.node.type === "f") && !has;
      }
      return false;
    }
    function checkTask() {
      var t = tasks[taskIdx];
      if (!t) return;
      var ok = false;
      try {
        ok = checkOne(t.check);
      } catch (e) {}
      if (ok) {
        taskIdx++;
        addLine("\u2713 Task " + taskIdx + " done" + (taskIdx < tasks.length ? ". Next: " + (tasks[taskIdx].prompt || "") : ". All tasks done!"), "nbw-c2");
        drawTasks();
      }
    }
    function runLine(line) {
      addLine(sh.prompt() + line);
      var res = sh.run(line);
      if (sh.clearScreen) clear(scroll);
      res.out.forEach(function (o) {
        addText(o.text);
      });
      if (/\S/.test(line)) {
        var ex = "";
        try {
          ex = sh.explain(line);
        } catch (e) {}
        say(ex);
        checkTask();
      }
      hpos = sh.history.length;
      draft = "";
      showPrompt();
      scrollDown();
      return res;
    }
    // Screen takeover for full-screen programs (an editor, a pager): app.mount(box, done), app.key(e) -> handled
    var app = null;
    sh.takeOver = function (a) {
      app = a;
      inLine.style.display = "none";
      scroll.style.display = "none";
      appBox.style.display = "";
      clear(appBox);
      appBox.setAttribute("tabindex", "0");
      a.mount(appBox, function () {
        app = null;
        clear(appBox);
        appBox.style.display = "none";
        inLine.style.display = "";
        scroll.style.display = "";
        showPrompt();
        scrollDown();
        focusInput();
      });
      try {
        appBox.focus();
      } catch (e) {}
    };
    appBox.addEventListener("keydown", function (e) {
      if (app && app.key && app.key(e) !== false) e.preventDefault();
    });

    var hpos = 0,
      draft = "";
    function complete() {
      var v = input.value;
      var caret = input.selectionStart === null || input.selectionStart === undefined ? v.length : input.selectionStart;
      var before = v.slice(0, caret);
      var m = before.match(/(\S*)$/);
      var word = m[1];
      var head = before.slice(0, before.length - word.length);
      var first = !/\S/.test(head) || /[|;&]\s*$/.test(head);
      var cands = [];
      if (first && word.indexOf("/") < 0) {
        cands = Object.keys(COMMANDS).filter(function (n) {
          return n.indexOf(word) === 0;
        });
        cands = cands.map(function (n) {
          return n + " ";
        });
      } else {
        var slash = word.lastIndexOf("/");
        var dpart = slash >= 0 ? word.slice(0, slash + 1) : "";
        var fpart = word.slice(slash + 1);
        var dabs = dpart === "" ? "." : dpart.replace(/^~(?=\/)/, HOME);
        var r = sh.lookup(dabs, true);
        if (r && r.node.type === "d")
          cands = Object.keys(r.node.kids)
            .sort()
            .filter(function (n) {
              return n.indexOf(fpart) === 0 && (fpart.charAt(0) === "." || n.charAt(0) !== ".");
            })
            .map(function (n) {
              var k = walk(sh.fs, normPath(dabs + "/" + n, sh.cwd), true);
              return dpart + n + (k && k.node.type === "d" ? "/" : " ");
            });
      }
      if (!cands.length) return;
      var common = cands[0];
      cands.forEach(function (x) {
        while (x.indexOf(common) !== 0) common = common.slice(0, -1);
      });
      if (common.length > word.length) {
        input.value = head + common + v.slice(caret);
        var pos = (head + common).length;
        try {
          input.setSelectionRange(pos, pos);
        } catch (e) {}
      } else if (cands.length > 1) {
        addLine(sh.prompt() + v);
        addLine(
          cands
            .map(function (x) {
              return x.replace(/ $/, "").replace(/^.*\/(?=.)/, "");
            })
            .join("  ")
        );
        scrollDown();
      }
    }
    input.addEventListener("keydown", function (e) {
      var k = e.key;
      if (e.ctrlKey && !e.altKey && !e.metaKey) {
        if (k === "l" || k === "L") {
          e.preventDefault();
          clear(scroll);
        } else if (k === "c" || k === "C") {
          if (input.selectionStart !== input.selectionEnd) return; // let the browser copy a selection
          e.preventDefault();
          addLine(sh.prompt() + input.value + "^C");
          input.value = "";
          hpos = sh.history.length;
          scrollDown();
        } else if (k === "u" || k === "U") {
          e.preventDefault();
          input.value = "";
        }
        return;
      }
      if (e.altKey || e.metaKey) return;
      if (k === "Enter") {
        e.preventDefault();
        var line = input.value;
        input.value = "";
        runLine(line);
      } else if (k === "ArrowUp") {
        e.preventDefault();
        if (hpos === sh.history.length) draft = input.value;
        if (hpos > 0) {
          hpos--;
          input.value = sh.history[hpos];
        }
      } else if (k === "ArrowDown") {
        e.preventDefault();
        if (hpos < sh.history.length) {
          hpos++;
          input.value = hpos === sh.history.length ? draft : sh.history[hpos];
        }
      } else if (k === "Tab") {
        if (!input.value) return; // an empty line keeps Tab for moving focus
        e.preventDefault();
        complete();
      }
    });
    term.addEventListener("mouseup", function () {
      // focus the command line on a click, unless the reader is selecting text to copy
      var sel = window.getSelection ? String(window.getSelection()) : "";
      if (!sel) focusInput();
    });

    function reset() {
      sh.reset();
      taskIdx = 0;
      hpos = 0;
      clear(scroll);
      input.value = "";
      drawTasks();
      showPrompt();
      say("Click the terminal and type a command, then press Enter. Up/Down recall earlier commands, Tab completes names.");
    }
    reset();
    // for tests: run lines programmatically
    root.nbTermRun = function (line) {
      var res = runLine(line);
      return { out: sh.lastOutput, code: res.code, cwd: sh.cwd, task: taskIdx, explain: out.textContent };
    };
    root.nbTermShell = sh;
  });
})();
