// Interactive figures: a practice terminal (Linux notes). Registered with the core in notebook-widgets.js.
// Widgets: terminal
(function () {
  if (!window.NBWidgets) return;
  var H = window.NBWidgets.helpers;
  var T = H.T;
  // Short phrases whose Vietnamese depends on this widget (vim motions, option phrases, joining words such as " of ")
  // are looked up as "terminal: " + text, so they cannot clash with the same English word in another widget's dictionary.
  function TT(s) {
    var k = "terminal: " + s,
      v = T(k);
    return v === k ? s : v;
  }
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
  // The laptop: a home directory with an empty ~/.ssh and a copy of the project, no GPUs.
  function buildLaptopFS(extra) {
    var root = mkNode("d", { owner: "root" });
    function dir(p, opts) {
      var n = root;
      p.split("/")
        .filter(Boolean)
        .forEach(function (s) {
          if (!n.kids[s]) n.kids[s] = mkNode("d", opts);
          n = n.kids[s];
        });
      return n;
    }
    function put(p, node) {
      var i = p.lastIndexOf("/");
      dir(p.slice(0, i) || "/", {}).kids[p.slice(i + 1)] = node;
    }
    ["/bin", "/dev", "/etc", "/usr", "/usr/bin", "/home"].forEach(function (d) {
      dir(d, { owner: "root" });
    });
    dir("/tmp", { owner: "root", mode: "rwxrwxrwt" });
    dir(HOME + "/.ssh", { mode: "rwx------" });
    dir(HOME + "/Downloads");
    var files = {
      "/etc/hostname": "laptop\n",
      "/home/alice/.bashrc": "# ~/.bashrc: read by every interactive bash\nalias ll='ls -alh'\n",
      "/home/alice/projects/vit/train.py": DEFAULT_FILES["/home/alice/projects/vit/train.py"],
      "/home/alice/projects/vit/config.yaml": DEFAULT_FILES["/home/alice/projects/vit/config.yaml"],
      "/home/alice/projects/vit/README.md": DEFAULT_FILES["/home/alice/projects/vit/README.md"],
    };
    var k;
    for (k in extra || {}) files[k.replace(/^~(?=\/|$)/, HOME)] = String(extra[k]);
    for (k in files) {
      if (k.charAt(0) !== "/") continue;
      if (/\/$/.test(k)) dir(k);
      else put(k, mkNode("f", { content: files[k], owner: /^\/(etc|usr|bin)\//.test(k) ? "root" : "alice", mode: /\/\.ssh\//.test(k) ? "rw-------" : undefined }));
    }
    put("/dev/null", mkNode("f", { owner: "root", mode: "rw-rw-rw-" }));
    root.kids.dev.kids["null"].isNull = true;
    return { root: root };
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
        var m = rest.match(/^(2>&1|&>|2>>|2>|>>|>|<|\|\||\|&|\||&&|;|&)/);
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
  // Brace expansion, which bash does before anything else: a{1,2} -> a1 a2, seed{0..4} -> seed0 ... seed4.
  // Works on a word as tokenize() makes it, so quoted braces stay as they are. Returns a list of words.
  function braces(word) {
    for (var i = 0; i < word.length; i++) {
      if (word[i].q || word[i].s !== "{" || (i && word[i - 1].s === "$" && word[i - 1].q !== 1)) continue; // ${x} is a variable
      var depth = 0,
        cuts = [i],
        end = -1;
      for (var j = i; j < word.length; j++) {
        if (word[j].q) continue;
        if (word[j].s === "{") depth++;
        else if (word[j].s === "," && depth === 1) cuts.push(j);
        else if (word[j].s === "}" && --depth === 0) {
          end = j;
          break;
        }
      }
      if (end < 0) continue;
      var mid = null;
      if (cuts.length > 1) {
        cuts.push(end);
        mid = cuts.slice(1).map(function (c, k) {
          return word.slice(cuts[k] + 1, c);
        });
      } else {
        var txt = word
          .slice(i + 1, end)
          .map(function (p) {
            return p.q ? '"' : p.s;
          })
          .join("");
        var m = txt.match(/^(-?\d+)\.\.(-?\d+)(?:\.\.(-?\d+))?$/);
        if (m) {
          var a = +m[1],
            b = +m[2],
            st = Math.abs(+(m[3] || 1)) || 1,
            wide = /^-?0\d/.test(m[1]) || /^-?0\d/.test(m[2]) ? Math.max(m[1].length, m[2].length) : 0;
          mid = [];
          for (var v = a; (a <= b ? v <= b : v >= b) && mid.length < 1000; v += a <= b ? st : -st) {
            var s = String(Math.abs(v));
            while (s.length < wide - (v < 0 ? 1 : 0)) s = "0" + s;
            mid.push([{ s: (v < 0 ? "-" : "") + s, q: 0 }]);
          }
        }
      }
      if (!mid) continue;
      var out = [],
        rest = braces(word.slice(end + 1));
      mid.forEach(function (w) {
        braces(w).forEach(function (x) {
          rest.forEach(function (y) {
            out.push(word.slice(0, i).concat(x, y));
          });
        });
      });
      return out;
    }
    return [word];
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
      else if (t.op === "|" || t.op === "|&") {
        if (t.op === "|&" && cmd.argv.length) cmd.redir.push({ op: "2>&1" }); // a |& b is short for a 2>&1 | b
        endCmd();
      }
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
  // Real programs and shell features that the notes use but this terminal does not imitate: say so, instead of "command not found"
  var REAL = (
    "[ apptainer apt bg bind column conda crontab curl dmesg disown docker eval fg fuser fusermount git htop ionice ip jobs journalctl jq jupyter lsof make " +
    "apropos mount nano ncdu nice nohup patch pip pstree renice sbatch scancel screen set sftp sha256sum sinfo sleep split squeue srun sshfs ssh-add ssh-agent strace " +
    "sudo systemctl tar tensorboard test time tldr torchrun tty umount uv view vimtutor whatis wait wget zip unzip"
  ).split(" ");
  function real(io, what) {
    io.err(what + ": " + T("works on a real machine, but is not simulated in this practice terminal") + "\n");
    return 1;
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
  def("hostname", "print the name of the machine this shell runs on", {}, function (a, io) {
    io.out(io.sh.host + "\n");
  });
  def("help", "list the commands this practice shell knows (help CMD: one command)", {}, function (a, io) {
    if (a.length) return COMMANDS.man.run(a, io);
    io.out(T("This practice shell knows these commands (help NAME for one line about each):") + "\n");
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
    io.out(T("Pipes |, redirection > >> 2>/dev/null 2>&1, && and ; work; Up/Down recall, Tab completes.") + "\n");
    io.out(T("Machines: the laptop and gpu01 (ssh, scp, rsync; exit or Ctrl-D comes back). tmux: Ctrl-b then d detaches.") + "\n" + T("Ctrl-C stops a running program (python train.py, watch, ssh -N).") + "\n");
  });
  def("man", "show a one-line description of a command", {}, function (a, io) {
    if (!a.length) return io.err("What manual page do you want?\nFor example, try 'man ls'.\n"), 1;
    if (a[0] === "-k") return real(io, "man -k");
    var code = 0;
    a.forEach(function (n) {
      var c = COMMANDS[n];
      if (!c) {
        if (REAL.indexOf(n) >= 0) real(io, "man " + n);
        else io.err("No manual entry for " + n + "\n");
        code = 16;
        return;
      }
      var fl = Object.keys(c.flags)
        .map(function (f) {
          return (f.length > 1 ? f : "-" + f) + " " + TT(c.flags[f]);
        })
        .join("; ");
      io.out(n + ": " + T(c.desc) + (fl ? T(". Options: ") + fl : "") + (c.more ? ". " + T(c.more) : "") + "\n");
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
  // Delete everything inside a directory; false if something had to stay.
  function emptyDir(node, shown, io) {
    var all = true;
    Object.keys(node.kids)
      .sort()
      .forEach(function (k) {
        var kid = node.kids[k];
        if (kid.type === "d" && !emptyDir(kid, shown + k + "/", io)) all = false;
        else if (canWrite(node)) delete node.kids[k];
        else {
          io.err("rm: cannot remove '" + shown + k + "': Permission denied\n");
          all = false;
        }
      });
    return all;
  }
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
        io.err("rm: it is dangerous to operate recursively on '/'\nrm: use --no-preserve-root to override this failsafe\n" + T("(This practice shell refuses anyway. On a real machine this would destroy the system: always read an rm -rf line twice.)") + "\n");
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
      var behind = r.node.type === "l" && /\/$/.test(p) ? walk(sh.fs, abs, true) : null;
      if (behind && behind.node.type === "d") {
        // "link/": rm follows the link, empties the directory behind it, and only then fails on the link itself
        if (!rec) io.err("rm: cannot remove '" + p + "': Is a directory\n");
        else {
          if (emptyDir(behind.node, p, io)) io.err("rm: cannot remove '" + p + "': Not a directory\n");
          sh.note = T("With the slash at the end, rm followed the link and went for the files of the dataset itself. To remove only the link, leave the slash out.");
        }
        code = 1;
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
        io.err("rm: " + T("(practice shell) not removing '") + p + T("': it holds your home directory. On a real machine this would wipe all your files.") + "\n");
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
  def("find", "search a directory tree: find PATH -name 'GLOB' -type f|d", { "-name": "match the file name against a glob (quote it: '*.py')", "-iname": "like -name, ignoring case", "-type": "f for files, d for directories, l for links", "-maxdepth": "descend at most N levels", "-size": "size test, e.g. +100M", "-mtime": "age in days: +30 means more than 30 days old", "-print0": "end each name with a NUL byte, for xargs -0", "-exec": "run a command on what was found ({} stands for the names)", "-delete": "delete what was found" }, function (a, io) {
    var sh = io.sh;
    var starts = [];
    var i = 0;
    while (i < a.length && a[i].charAt(0) !== "-") starts.push(a[i++]);
    if (!starts.length) starts = ["."];
    var tests = [];
    var maxd = 99;
    var act = "", // what to do with the matches: "" prints them
      exec = [],
      found = [];
    for (; i < a.length; i++) {
      var t = a[i],
        v = a[i + 1];
      if (t === "-print") continue;
      if (t === "-print0" || t === "-delete") {
        act = t;
        continue;
      }
      if (t === "-empty") {
        tests.push([t, ""]);
        continue;
      }
      if (t === "-exec") {
        for (exec = []; ++i < a.length && a[i] !== ";" && !(a[i] === "+" && a[i - 1] === "{}"); ) exec.push(a[i]);
        if (i >= a.length || !exec.length) return io.err("find: missing argument to '-exec'\n"), 1;
        act = a[i] === "+" ? "once" : "each";
        continue;
      }
      if (["!", "-not", "-o", "-or", "-a", "-and", "(", "-mmin", "-newer", "-user", "-perm", "-prune", "-printf", "-regex", "-inum", "-links"].indexOf(t) >= 0) return real(io, "find " + t);
      if (["-name", "-iname", "-type", "-maxdepth", "-mindepth", "-size", "-path", "-mtime"].indexOf(t) < 0) return io.err("find: unknown predicate '" + t + "'\n"), 1;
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
        if (tv[0] === "-empty") return n.type === "d" ? !Object.keys(n.kids).length : n.type === "f" && !nodeSize(n);
        if (tv[0] === "-mtime") {
          var days = Math.floor((sh.now() - n.mtime) / 86400000), // whole days, rounded down
            nd = parseInt(v.replace(/^[+-]/, ""), 10);
          return v.charAt(0) === "+" ? days > nd : v.charAt(0) === "-" ? days < nd : days === nd;
        }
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
        if (ok(basename(path) || path, n, path, depth)) {
          if (act === "" || act === "-print0") io.out(path + (act ? "\0" : "\n"));
          else found.push(path);
        }
        if (n.type === "d" && depth < maxd)
          sortNames(Object.keys(n.kids)).forEach(function (k) {
            rec(n.kids[k], (path === "/" ? "" : path.replace(/\/$/, "")) + "/" + k, depth + 1);
          });
      })(r.node, s, 0);
    });
    if (act === "-delete")
      found.reverse().forEach(function (f) {
        // like rm without questions, deepest names first; a directory must be empty by then
        var d = sh.lookup(f, false);
        if (!d) return;
        var c = COMMANDS[d.node.type === "d" ? "rmdir" : "rm"].run(d.node.type === "d" ? [f] : ["-f", f], {
          sh: sh,
          stdin: "",
          out: io.out,
          err: function (t) {
            io.err(t.replace(/^\w+: (cannot remove|failed to remove)/, "find: cannot delete"));
          },
        });
        if (c) code = 1;
      });
    else if (act === "once" || act === "each") {
      (act === "once" ? (found.length ? [found] : []) : found.map(function (f) { return [f]; })).forEach(function (names) {
        var argv = [];
        exec.forEach(function (w) {
          if (w === "{}") argv = argv.concat(names);
          else argv.push(w.split("{}").join(names[0]));
        });
        if (spawn(io, argv, "find") && act === "once") code = 1;
      });
    }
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
  // the simulated mounts: where, device, type, options, df -h columns, df columns, df -i columns
  var MOUNTS = [
    ["/", "/dev/nvme0n1p2", "ext4", "rw,relatime", ["1.8T", "1.2T", "540G", "70%"], ["1921725720", "1288656384", "566228056", "70%"], ["122101760", "1843275", "120258485", "2%"]],
    ["/dev/shm", "tmpfs", "tmpfs", "rw,nosuid,nodev", ["63G", "1.1M", "63G", "1%"], ["65921908", "1088", "65920820", "1%"], ["16480477", "9", "16480468", "1%"]],
    ["/home", "/dev/nvme1n1", "ext4", "rw,relatime", ["3.5T", "3.1T", "412G", "89%"], ["3750735192", "3328837632", "432013496", "89%"], ["234422272", "187204117", "47218155", "80%"]],
    ["/mnt/shared", "nfs01:/shared", "nfs4", "rw,relatime", ["50T", "41T", "9.0T", "82%"], ["53687091200", "44023414784", "9663676416", "82%"], ["1342177280", "214748364", "1127428916", "17%"]],
  ];
  function mountOf(real) {
    var hit = MOUNTS[0];
    MOUNTS.forEach(function (m) {
      if (real === m[0] || real.indexOf(m[0] + "/") === 0) hit = m;
    });
    return hit;
  }
  def("df", "free space on each mounted filesystem (simulated)", { h: "human-readable sizes", i: "inodes (how many files fit) instead of space" }, function (a, io) {
    var g = getopts(a, { bool: "hi" }, "df"),
      code = 0;
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var rows = g.rest.length ? [] : MOUNTS;
    g.rest.forEach(function (p) {
      var r = io.sh.lookup(p, true);
      if (r) rows.push(mountOf(r.real));
      else {
        io.err("df: " + p + ": No such file or directory\n");
        code = 1;
      }
    });
    if (!rows.length) return code;
    var hum = g.o.h && !g.o.i;
    io.out(hum ? "Filesystem      Size  Used Avail Use% Mounted on\n" : g.o.i ? "Filesystem          Inodes       IUsed       IFree IUse% Mounted on\n" : "Filesystem       1K-blocks        Used   Available Use% Mounted on\n");
    rows.forEach(function (m) {
      var c = m[hum ? 4 : g.o.i ? 6 : 5];
      io.out(
        hum
          ? pad(m[1], 15, true) + pad(c[0], 5) + pad(c[1], 6) + pad(c[2], 6) + pad(c[3], 5) + " " + m[0] + "\n"
          : pad(m[1], 14, true) + pad(c[0], 12) + pad(c[1], 12) + pad(c[2], 12) + pad(c[3], g.o.i ? 6 : 5) + " " + m[0] + "\n"
      );
    });
    return code;
  });
  def("lsblk", "the disks and their partitions (simulated)", {}, function (a, io) {
    if (a.length) return real(io, "lsblk " + a[0]);
    io.out(
      "NAME        MAJ:MIN RM  SIZE RO TYPE MOUNTPOINTS\n" +
        "nvme0n1     259:0    0  1.8T  0 disk \n" +
        "├─nvme0n1p1 259:1    0    1G  0 part /boot/efi\n" +
        "└─nvme0n1p2 259:2    0  1.8T  0 part /\n" +
        "nvme1n1     259:3    0  3.5T  0 disk /home\n"
    );
  });
  def("findmnt", "the mounted filesystems as a tree, with their types (simulated)", { T: "the filesystem that holds this path" }, function (a, io) {
    var g = getopts(a, { arg: "T" }, "findmnt");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    var rows = MOUNTS.map(function (m, i) {
      return [(i === 0 ? "" : i < MOUNTS.length - 1 ? "├─" : "└─") + m[0], m[1], m[2], m[3]];
    });
    if (g.o.T !== undefined || g.rest.length) {
      var r = io.sh.lookup(g.o.T !== undefined ? g.o.T : g.rest[0], true),
        m = r && mountOf(r.real);
      if (!r || (g.o.T === undefined && m[0] !== r.real)) return 1; // like findmnt: nothing found, no message
      rows = [m.slice(0, 4)];
    }
    rows.unshift(["TARGET", "SOURCE", "FSTYPE", "OPTIONS"]);
    var w = [0, 1, 2].map(function (i) {
      return Math.max.apply(
        null,
        rows.map(function (r) {
          return r[i].length;
        })
      );
    });
    rows.forEach(function (r) {
      io.out(pad(r[0], w[0], true) + " " + pad(r[1], w[1], true) + " " + pad(r[2], w[2], true) + " " + r[3] + "\n");
    });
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
    if (name === "tail" && (g.o.f || g.o.F)) io.err(T("(tail -f would now keep waiting for new lines; press Ctrl-C to stop it. Not simulated here.)") + "\n");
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
  def("grep", "print lines that match a pattern (a regular expression)", { i: "ignore case", n: "show line numbers", v: "invert: lines that do NOT match", c: "count matching lines", r: "recursive: search all files under a directory", R: "same as -r", l: "list only the names of files that match", E: "extended regex: + ? | ( ) work unescaped", w: "match whole words only", o: "print only the matching part", h: "never print file names", H: "always print file names", F: "fixed string, not a regex", q: "quiet: only the exit code", A: "also print N lines after each match", B: "also print N lines before each match", C: "also print N lines around each match", L: "list only the names of files without a match", m: "stop after N matching lines" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "invcrRlLEwohHFqs", arg: "eABCm" }, "grep");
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
          code = 2;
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
    var ctx = ["A", "B", "C", "m"].filter(function (k) { return o[k] !== undefined && !/^\d+$/.test(o[k]); });
    if (ctx.length) return io.err("grep: " + o[ctx[0]] + ": invalid " + (ctx[0] === "m" ? "max count" : "context length argument") + "\n"), 2;
    var aft = +(o.A !== undefined ? o.A : o.C || 0),
      bef = +(o.B !== undefined ? o.B : o.C || 0),
      most = o.m !== undefined ? +o.m : Infinity,
      groups = 0,
      listed = false;
    files.forEach(function (f) {
      var count = 0;
      if ((aft || bef) && !o.c && !o.l && !o.L && !o.q && !o.o) {
        // matches with their neighbours: ":" marks a match, "-" a neighbour, "--" a gap
        var ls = lines(f[1]),
          hit = ls.map(function (l) {
            return re.test(l) !== !!o.v && ++count <= most;
          }),
          prev = -2;
        ls.forEach(function (l, i) {
          var near = false;
          for (var k = Math.max(0, i - aft); k <= Math.min(ls.length - 1, i + bef); k++) near = near || hit[k];
          if (!near) return;
          any = true;
          if (i !== prev + 1 && groups++) io.out("--\n");
          prev = i;
          var mark = hit[i] ? ":" : "-";
          io.out((showName ? f[0] + mark : "") + (o.n ? i + 1 + mark : "") + l + "\n");
        });
        return;
      }
      lines(f[1]).forEach(function (l, i) {
        var m = re.test(l);
        if (m === !!o.v || count >= most) return;
        count++;
        any = true;
        if (o.c || o.l || o.L || o.q) return;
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
      else if ((o.l && count) || (o.L && !count)) {
        io.out(f[0] + "\n");
        listed = true;
      }
    });
    if (o.L) any = listed;
    // like the real grep: 2 if some file could not be read, even if other files matched (unless -q found a match)
    return code === 2 && !(o.q && any) ? 2 : any ? 0 : 1;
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
  function sourceCmd(a, io) {
    var sh = io.sh;
    if (a[0] === undefined) return io.err("bash: source: filename argument required\n"), 2;
    var r = sh.lookup(a[0], true);
    if (!r || r.node.type !== "f") return io.err("bash: " + a[0] + ": " + (r ? "Is a directory" : "No such file or directory") + "\n"), 1;
    sh.status = 0;
    lines(r.node.content).forEach(function (l, i) {
      try {
        sh.runLists(parse(tokenize(l)), function (t, err) {
          if (err) io.err(t);
          else io.out(t);
        });
      } catch (e) {
        if (!e || !e.msg) throw e;
        io.err(e.msg.replace(/^bash: /, "bash: " + a[0] + ": line " + (i + 1) + ": ") + "\n");
        sh.status = 1;
      }
    });
    return sh.status;
  }
  def("source", "run the commands of a file in this shell, e.g. source ~/.bashrc after editing it", {}, sourceCmd);
  def(".", "the same as source: run the commands of a file in this shell", {}, sourceCmd);
  def("history", "list the commands typed so far (!! repeats the last one, !N repeats number N)", { c: "clear the history" }, function (a, io) {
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
  var BUILTINS = ["cd", "export", "unset", "history", "help", "alias", "exit", "logout", "type", "source", ".", "command"];
  // run a program from inside another command (xargs, find -exec): no aliases and no shell builtins
  function spawn(io, argv, who) {
    if (BUILTINS.indexOf(argv[0]) >= 0 || (!COMMANDS[argv[0]] && REAL.indexOf(argv[0]) < 0)) {
      io.err(who + ": " + argv[0] + ": No such file or directory\n");
      return 127;
    }
    return io.sh.runCommand(argv, { sh: io.sh, stdin: "", tty: false, inAlias: true, out: io.out, err: io.err });
  }
  def("command", "run a program; with -v, say what a name runs (nothing if there is no such command)", { v: "print what the name runs" }, function (a, io) {
    if (a[0] !== "-v") return a.length ? io.sh.runCommand(a, { sh: io.sh, stdin: io.stdin, tty: io.tty, inAlias: true, out: io.out, err: io.err }) : 0;
    var code = 1; // 0 as soon as one of the names is found
    a.slice(1).forEach(function (n) {
      if (io.sh.aliases[n]) io.out("alias " + n + "='" + io.sh.aliases[n] + "'\n");
      else if (BUILTINS.indexOf(n) >= 0) io.out(n + "\n");
      else if (COMMANDS[n]) io.out("/usr/bin/" + n + "\n");
      else return;
      code = 0;
    });
    return code;
  });
  def("xargs", "read names from its input and add them as arguments to a command", { "0": "the names end with NUL bytes, as find -print0 writes them", n: "at most N names per run of the command", P: "N runs at the same time", I: "one run per input line, which replaces the given mark", r: "do nothing if the input is empty" }, function (a, io) {
    var o = {},
      i = 0,
      m;
    for (; i < a.length && a[i].charAt(0) === "-"; i++) {
      if ((m = a[i].match(/^-([nPIL])(.*)$/))) o[m[1]] = m[2] || a[++i];
      else if (/^-[0rt]+$/.test(a[i]))
        a[i]
          .slice(1)
          .split("")
          .forEach(function (ch) {
            o[ch] = true;
          });
      else return io.err("xargs: invalid option -- '" + a[i].replace(/^-+/, "").charAt(0) + "'\nTry 'xargs --help' for more information.\n"), 1;
    }
    var per = o.n !== undefined ? +o.n : o.L !== undefined ? +o.L : 0;
    if ((o.n !== undefined || o.L !== undefined) && !(per > 0)) return io.err("xargs: value for -n option should be >= 1\n"), 1;
    var cmd = i < a.length ? a.slice(i) : ["echo"],
      input = io.stdin || "",
      names = o["0"]
        ? input.split("\0").filter(Boolean)
        : o.I !== undefined
          ? lines(input)
          : (input.match(/"[^"\n]*"|'[^'\n]*'|\S+/g) || []).map(function (x) {
              return x.replace(/^(["'])(.*)\1$/, "$2");
            });
    if (!names.length && (o.r || o.I !== undefined)) return 0;
    var runs = [];
    if (o.I !== undefined)
      names.forEach(function (x) {
        runs.push(
          cmd.map(function (w) {
            return w.split(o.I).join(x);
          })
        );
      });
    else if (!per || !names.length) runs.push(cmd.concat(names));
    else for (i = 0; i < names.length; i += per) runs.push(cmd.concat(names.slice(i, i + per)));
    var bad = 0;
    for (i = 0; i < runs.length; i++) {
      var code = spawn(io, runs[i], "xargs");
      if (code === 127) return 127;
      if (code) bad = 123; // xargs reports 123 if any run failed
    }
    return bad;
  });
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
  def("true", "do nothing, successfully (exit code 0)", {}, function () {
    return 0;
  });
  def("false", "do nothing, unsuccessfully (exit code 1)", {}, function () {
    return 1;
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
    ["bob", 48213, 101, 3.1, 41385920, 16733184, "pts/1", "Rl+", "08:02", "142:31", "python train.py --config configs/llm.yaml"],
    ["bob", 48251, 23.4, 0.5, 30126544, 2936012, "pts/1", "Sl+", "08:02", "33:05", "python train.py --config configs/llm.yaml"],
    ["bob", 48252, 23.1, 0.5, 30126544, 2934880, "pts/1", "Sl+", "08:02", "32:51", "python train.py --config configs/llm.yaml"],
    ["alice", 51022, 0.0, 0.0, 10164, 5512, "pts/0", "Ss", "10:14", "0:00", "-bash"],
  ];
  var PSELF = ["alice", 51388, 0.0, 0.0, 10856, 3312, "pts/0", "R+", "10:20", "0:00", "ps aux"];
  def("nvidia-smi", "show the GPUs: memory, utilisation and the processes on each", { "--query-gpu": "pick fields, e.g. index,memory.used,utilization.gpu", "--query-compute-apps": "list the processes using a GPU, e.g. pid,used_memory", "--format": "csv, csv,noheader or csv,nounits", L: "list the GPUs", i: "only this GPU (index)", l: "repeat every N seconds (with --query-gpu: a simple logger)" }, function (a, io) {
    var sh = io.sh;
    if (sh.host !== "gpu01") {
      io.out("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.\n\n");
      sh.note = T("This is the laptop: it has no NVIDIA GPU. Log in to gpu01 first.");
      return 9;
    }
    if (/^(dmon|pmon|topo|mig|nvlink|vgpu)$/.test(a[0]) || a[0] === "-q") return real(io, "nvidia-smi " + a[0]);
    var g = getopts(a, { bool: "L", arg: "il" }, "nvidia-smi");
    if (g.bad) return io.err(g.bad.replace(/^nvidia-smi: /, "") + "\nPlease run 'nvidia-smi -h' for help.\n"), 2;
    var V = gpuView(sh);
    var sel = V.gpus;
    var ids = g.o.i !== undefined ? g.o.i : g.o["--id"];
    if (ids !== undefined) {
      var want = String(ids).split(",");
      sel = V.gpus.filter(function (x) {
        return want.indexOf(String(x.index)) >= 0;
      });
      if (!sel.length || sel.length !== want.length) return io.out("No devices were found\n"), 6;
    }
    var selIdx = sel.map(function (x) {
      return x.index;
    });
    var procs = V.procs.filter(function (p) {
      return selIdx.indexOf(p.gpu) >= 0;
    });
    var loop = g.o.l !== undefined ? g.o.l : g.o["--loop"];
    if (loop !== undefined && !/^\d+$/.test(String(loop))) return io.err("Invalid loop interval\n"), 2;
    var reps = loop !== undefined ? 3 : 1;
    if (g.o.L) {
      sel.forEach(function (x) {
        io.out("GPU " + x.index + ": " + x.name + " (UUID: GPU-5f3c" + x.index + "a1e-8b2d-4c7a-9e41-0d6b2c" + x.index + "f8e17)\n");
      });
      return;
    }
    function csvFmt() {
      var fm = String(g.o["--format"] || "");
      if (fm.indexOf("csv") < 0) {
        io.err("Please specify --format=csv (optionally with noheader and nounits).\n");
        return null;
      }
      return { head: fm.indexOf("noheader") < 0, units: fm.indexOf("nounits") < 0 };
    }
    var qa = g.o["--query-compute-apps"];
    if (qa) {
      var AF = { pid: ["pid", ""], used_memory: ["used_gpu_memory [MiB]", " MiB"], used_gpu_memory: ["used_gpu_memory [MiB]", " MiB"], process_name: ["process_name", ""], name: ["process_name", ""], gpu_bus_id: ["gpu_bus_id", ""], gpu_uuid: ["gpu_uuid", ""] };
      var af = qa.split(",");
      for (var j = 0; j < af.length; j++) if (!AF[af[j]]) return io.err('Field "' + af[j] + '" is not a valid field to query.\n'), 2;
      var cf = csvFmt();
      if (!cf) return 1;
      if (cf.head) io.out(af.map(function (f) { return cf.units ? AF[f][0] : AF[f][0].replace(/ \[.*\]$/, ""); }).join(", ") + "\n");
      procs.forEach(function (p) {
        var val = { pid: p.pid, used_memory: p.mem, used_gpu_memory: p.mem, process_name: "python", name: "python", gpu_bus_id: GPUS[p.gpu].bus, gpu_uuid: "GPU-5f3c" + p.gpu + "a1e-8b2d-4c7a-9e41-0d6b2c" + p.gpu + "f8e17" };
        io.out(af.map(function (f) { return val[f] + (cf.units ? AF[f][1] : ""); }).join(", ") + "\n");
      });
      return;
    }
    var q = g.o["--query-gpu"];
    if (q) {
      var F = {
        timestamp: ["timestamp", "", "ts"],
        index: ["index", "", "index"],
        name: ["name", "", "name"],
        "memory.used": ["memory.used [MiB]", " MiB", "used"],
        "memory.total": ["memory.total [MiB]", " MiB", "total"],
        "memory.free": ["memory.free [MiB]", " MiB", "free"],
        "utilization.gpu": ["utilization.gpu [%]", " %", "util"],
        "utilization.memory": ["utilization.memory [%]", " %", "mutil"],
        "temperature.gpu": ["temperature.gpu", "", "temp"],
        "power.draw": ["power.draw [W]", " W", "pwr"],
        "power.limit": ["power.limit [W]", " W", "cap"],
        "pci.bus_id": ["pci.bus_id", "", "bus"],
        "clocks.sm": ["clocks.current.sm [MHz]", " MHz", "clk"],
        "clocks.current.sm": ["clocks.current.sm [MHz]", " MHz", "clk"],
        "clocks.max.sm": ["clocks.max.sm [MHz]", " MHz", "clkmax"],
        driver_version: ["driver_version", "", "driver"],
        pstate: ["pstate", "", "perf"],
        uuid: ["uuid", "", "uuid"],
        "fan.speed": ["fan.speed [%]", "", "fan"],
      };
      var fields = q.split(",");
      for (var i = 0; i < fields.length; i++) if (!F[fields[i]]) return io.err('Field "' + fields[i] + '" is not a valid field to query.\n'), 2;
      var fmt = csvFmt();
      if (!fmt) return 1;
      if (fmt.head) io.out(fields.map(function (f) { return fmt.units ? F[f][0] : F[f][0].replace(/ \[.*\]$/, ""); }).join(", ") + "\n");
      for (var rep = 0; rep < reps; rep++) {
        var d0 = new Date(sh.now() + rep * 1000 * (+loop || 0));
        sel.forEach(function (x, xi) {
          io.out(
            fields
              .map(function (f) {
                var k = F[f][2];
                var v = k === "ts" ? d0.getUTCFullYear() + "/" + two(d0.getUTCMonth() + 1) + "/" + two(d0.getUTCDate()) + " " + two(d0.getUTCHours()) + ":" + two(d0.getUTCMinutes()) + ":" + two(d0.getUTCSeconds()) + "." + String(100 + xi * 7 + rep * 3).slice(0, 3)
                  : k === "free" ? x.total - x.used
                  : k === "pwr" ? (x.pwr + (rep ? ((rep * 37 + x.index * 11) % 9) - 4 : 0)).toFixed(2)
                  : k === "cap" ? x.cap.toFixed(2)
                  : k === "mutil" ? Math.round(x.util * 0.6)
                  : k === "fan" ? "[N/A]"
                  : k === "clk" ? (x.util ? 1410 : 210)
                  : k === "clkmax" ? 1410
                  : k === "driver" ? "550.90.07"
                  : k === "uuid" ? "GPU-5f3c" + x.index + "a1e-8b2d-4c7a-9e41-0d6b2c" + x.index + "f8e17"
                  : x[k];
                return v + (fmt.units && k !== "fan" ? F[f][1] : "");
              })
              .join(", ") + "\n"
          );
        });
      }
      if (loop !== undefined) {
        sh.note = "nvidia-smi -l " + loop + T(" repeats the query every ") + loop + T(" s until Ctrl-C (this practice shell stops after 3 samples). Redirect it to a file (> gpu.csv) and you have a GPU log.");
      }
      return;
    }
    if (loop !== undefined) {
      io.err(T("(practice shell: nvidia-smi -l repeats the full table; here it prints it once. Try watch -n ") + loop + T(" nvidia-smi.)") + "\n");
    }
    var d = new Date(sh.now());
    var L = "+-----------------------------------------------------------------------------------------+\n";
    var s = DAYS[d.getUTCDay()] + " " + MONTHS[d.getUTCMonth()] + " " + pad(d.getUTCDate(), 2) + " " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()) + " 2026\n";
    s += L;
    s += "| NVIDIA-SMI 550.90.07              Driver Version: 550.90.07      CUDA Version: 12.4     |\n";
    s += "|-----------------------------------------+------------------------+----------------------+\n";
    s += "| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n";
    s += "| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n";
    s += "|                                         |                        |               MIG M. |\n";
    s += "|=========================================+========================+======================|\n";
    sel.forEach(function (x, i) {
      s += "|   " + x.index + "  " + pad(x.name, 25, true) + "      On  |   " + x.bus + " Off |                    0 |\n";
      s += "| N/A   " + x.temp + "C    " + x.perf + "            " + pad(x.pwr + "W", 4) + " /  " + x.cap + "W |  " + pad(x.used + "MiB", 9) + " /  " + x.total + "MiB |    " + pad(x.util + "%", 4) + "      Default |\n";
      s += "|                                         |                        |             Disabled |\n";
      s += i === sel.length - 1 ? L : "+-----------------------------------------+------------------------+----------------------+\n";
    });
    s += "\n" + L;
    s += "| Processes:                                                                              |\n";
    s += "|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |\n";
    s += "|        ID   ID                                                               Usage      |\n";
    s += "|=========================================================================================|\n";
    if (!procs.length) s += "|  No running processes found                                                             |\n";
    procs.forEach(function (p) {
      var left = "|    " + p.gpu + "   N/A  N/A " + pad(p.pid, 9) + "      C   python";
      var right = p.mem + "MiB |";
      s += left + pad("", L.length - 1 - left.length - right.length) + right + "\n";
    });
    s += L;
    io.out(s);
  });
  def("ps", "list running processes (ps aux: everyone's, with CPU and memory use)", { aux: "all users' processes with owner, %CPU, %MEM, start time and command", "-ef": "all processes, with parent PID", "--forest": "indent each process under its parent", "-u": "processes of one user", "-o": "choose the columns (pid= leaves out the header)", "-p": "only the process with this PID", "--sort": "sort by a column, e.g. --sort=-%cpu (highest first)" }, function (a, io) {
    var sh = io.sh;
    var all = procTable(sh).concat([PSELF.slice(0, 10).concat(["ps " + a.join(" ")])]).concat(jobRows(sh));
    var arg = a.join(" ");
    var po = arg.match(/(?:^|\s)(?:-[A-Za-z]*|ax)o\s*(\S+)/),
      pp = arg.match(/(?:^|\s)-p\s*(\d+(?:,\d+)*)/),
      pu = arg.match(/(?:^|\s)-u\s*([\w,]+)/),
      so = arg.match(/--sort[= ]([-+]?)([%\w]+)/);
    if (so) {
      var sc = { "%cpu": 2, pcpu: 2, "%mem": 3, pmem: 3, vsz: 4, rss: 5, pid: 1, time: 9 }[so[2]];
      if (sc === undefined) return io.err("error: unknown sort specifier\n"), 1;
      var skey = function (p) {
        return sc === 9 ? +p[9].split(":")[0] * 60 + +p[9].split(":")[1] : +p[sc];
      };
      all.sort(function (p, q) {
        return (so[1] === "-" ? skey(q) - skey(p) : skey(p) - skey(q)) || p[1] - q[1];
      });
    }
    if (po || pp) {
      // ps -o col,col -p PID: chosen columns for chosen processes
      // "user=" gives a column no header; if no column has one, the header line is left out
      var bare = [];
      var cols = (po ? po[1] : "pid,tty,time,cmd").split(",").map(function (c, i) {
        bare[i] = /=$/.test(c);
        return c.replace(/=$/, "");
      });
      var C = { pid: ["PID", 7, 1], ppid: ["PPID", 7, -1], user: ["USER", -8, 0], etime: ["ELAPSED", 11, -2], cmd: ["CMD", 0, 10], command: ["COMMAND", 0, 10], args: ["COMMAND", 0, 10], comm: ["COMMAND", 0, -3], tty: ["TT", -8, 6], time: ["TIME", 8, 9], stat: ["STAT", -4, 7], "%cpu": ["%CPU", 4, 2], "%mem": ["%MEM", 4, 3], rss: ["RSS", 8, 5], vsz: ["VSZ", 8, 4] };
      for (var ci = 0; ci < cols.length; ci++) if (!C[cols[ci]]) return io.err("error: unknown user-defined format specifier \"" + cols[ci] + "\"\n"), 1;
      var rows = all.filter(function (p) {
        return pp ? pp[1].split(",").indexOf(String(p[1])) >= 0 : pu ? pu[1].split(",").indexOf(p[0]) >= 0 : /(^|\s)(-[A-Za-z]*[eA][A-Za-z]*|a?ux|axo?)(\s|$)/.test(arg) || p[6] === "pts/0";
      });
      function cell(p, c) {
        var k = C[c][2];
        if (k === -1) return ppidOf(p);
        if (k === 2 || k === 3) return p[k] >= 100 ? p[k].toFixed(0) : p[k].toFixed(1);
        if (k === -2) return p[11] || (p[0] === "root" ? "5-13:05:12" : p[0] === "bob" ? "02:18:07" : "06:02");
        if (k === -3) return p[10].replace(/^-/, "").split(" ")[0].replace(/^.*\//, "").replace(/:$/, "");
        if (k === 9) return cpuTime(p[9]);
        return p[k];
      }
      var line = function (vals) {
        return vals.map(function (v, i) { var w = C[cols[i]][1]; return w === 0 ? String(v) : w < 0 ? pad(v, -w, true) : pad(v, w); }).join(" ").replace(/\s+$/, "") + "\n";
      };
      if (bare.indexOf(false) >= 0) io.out(line(cols.map(function (c, i) { return bare[i] ? "" : C[c][0]; })));
      rows.forEach(function (p) { io.out(line(cols.map(function (c) { return cell(p, c); }))); });
      return rows.length ? 0 : 1;
    }
    var own = /^x?ux?(\s|$)/.test(arg);
    if (own || /aux|-e|-A|ax/.test(arg) || /-[A-Za-z]*u/.test(arg)) {
      var who = own ? [0, "alice"] : arg.match(/-[A-Za-z]*u\s*(\w+)/);
      if (who)
        all = all.filter(function (p) {
          return p[0] === who[1];
        });
      // --forest: children under their parent, indented like the real tool (children of init stay at the left)
      if (/--forest/.test(arg)) {
        var tree = [];
        var grow = function (par, pre, deep) {
          var kids = all.filter(function (q) {
            return par ? ppidOf(q) === par[1] : !all.some(function (r) { return r[1] === ppidOf(q); });
          });
          kids.forEach(function (q, i) {
            var last = i === kids.length - 1;
            tree.push(q.slice(0, 10).concat([(deep ? pre + " \\_ " : "") + q[10]], q.slice(11)));
            grow(q, deep ? pre + (last ? "    " : " |  ") : "", q[1] !== 1);
          });
        };
        grow(null, "", false);
        all = tree;
      }
      if (own || /aux/.test(arg)) {
        io.out("USER         PID %CPU %MEM      VSZ      RSS TTY      STAT START   TIME COMMAND\n");
        all.forEach(function (p) {
          io.out(pad(p[0], 8, true) + " " + pad(p[1], 7) + " " + pad(p[2] >= 100 ? p[2].toFixed(0) : p[2].toFixed(1), 4) + " " + pad(p[3].toFixed(1), 4) + " " + pad(p[4], 8) + " " + pad(p[5], 8) + " " + pad(p[6], 8, true) + " " + pad(p[7], 4, true) + " " + pad(p[8], 5, true) + " " + pad(p[9], 6) + " " + p[10] + "\n");
        });
      } else if (!/(^|\s)-[A-Za-z]*f/.test(arg)) {
        // without -f: the short table
        io.out("    PID TTY          TIME CMD\n");
        all.forEach(function (p) {
          var nm = p[10].replace(/^((?: \|  |    | \\_ )*)-?/, "$1");
          var ind = nm.match(/^(?: \|  |    | \\_ )*/)[0];
          io.out(pad(p[1], 7) + " " + pad(p[6], 8, true) + " " + cpuTime(p[9]) + " " + ind + nm.slice(ind.length).split(" ")[0].replace(/^.*\//, "").replace(/:$/, "") + "\n");
        });
      } else {
        io.out("UID          PID    PPID  C STIME TTY          TIME CMD\n");
        all.forEach(function (p) {
          var ppid = ppidOf(p);
          io.out(pad(p[0], 8, true) + " " + pad(p[1], 7) + " " + pad(ppid, 7) + " " + pad(Math.min(99, Math.round(p[2])), 2) + " " + pad(p[8], 5, true) + " " + pad(p[6], 8, true) + " " + cpuTime(p[9]) + " " + p[10] + "\n");
        });
      }
      return;
    }
    io.out("    PID TTY          TIME CMD\n  51022 pts/0    00:00:00 bash\n  51388 pts/0    00:00:00 ps\n");
  });
  function cpuTime(t) {
    var m = t.split(":");
    return two(Math.floor(+m[0] / 60)) + ":" + two(+m[0] % 60) + ":" + m[1];
  }
  function ppidOf(p) {
    return p[12] ? p[12] : p[1] === 1 ? 0 : p[0] === "root" ? 1 : p[1] === 48251 || p[1] === 48252 ? 48213 : p[1] === 48213 ? 48190 : p[1] === 51388 ? 51022 : 812;
  }
  // pgrep and pkill pick processes the same way: by name, or with -f by the whole command line
  function findProcs(a, io, name) {
    var g = getopts(a, { bool: "aflncx", arg: "uP" }, name);
    if (g.bad) return io.err(g.bad + "\nTry `" + name + " --help' for more information.\n"), 2;
    if (g.rest.length > 1) return io.err(name + ": only one pattern can be provided\nTry `" + name + " --help' for more information.\n"), 2;
    if (!g.rest.length && g.o.u === undefined && g.o.P === undefined) return io.err(name + ": no matching criteria specified\nTry `" + name + " --help' for more information.\n"), 2;
    var re;
    try {
      re = new RegExp(g.o.x ? "^(?:" + (g.rest[0] || "") + ")$" : g.rest[0] || "");
    } catch (e) {
      return io.err(name + ": invalid regular expression\n"), 2;
    }
    var hits = procTable(io.sh)
      .concat(jobRows(io.sh))
      .map(function (p) {
        return { row: p, name: p[10].replace(/^-/, "").split(" ")[0].replace(/^.*\//, "").replace(/:$/, "") };
      })
      .filter(function (h) {
        return (g.o.u === undefined || g.o.u.split(",").indexOf(h.row[0]) >= 0) && (g.o.P === undefined || String(ppidOf(h.row)) === g.o.P) && re.test(g.o.f ? h.row[10] : h.name);
      });
    if (g.o.n) hits = hits.slice(-1);
    return { hits: hits, o: g.o };
  }
  def("pgrep", "find processes by name and print their PIDs", { a: "print the whole command line too", l: "print the program name too", f: "match the whole command line, not only the program name", u: "only this user's processes", P: "only children of this PID", n: "only the newest", c: "print how many there are" }, function (a, io) {
    var r = findProcs(a, io, "pgrep");
    if (typeof r === "number") return r;
    if (r.o.c) io.out(r.hits.length + "\n");
    else
      r.hits.forEach(function (h) {
        io.out(h.row[1] + (r.o.a ? " " + h.row[10] : r.o.l ? " " + h.name : "") + "\n");
      });
    return r.hits.length ? 0 : 1;
  });
  def("pkill", "send a signal to processes found by name (check with pgrep first)", { f: "match the whole command line, not only the program name", u: "only this user's processes", P: "only children of this PID", n: "only the newest" }, function (a, io) {
    var sig = "TERM";
    var r = findProcs(
      a.filter(function (x) {
        var m = x.match(/^-(?:SIG)?(HUP|INT|QUIT|KILL|TERM|USR1|USR2|CONT|STOP|\d+)$/);
        if (m) sig = m[1];
        return !m;
      }),
      io,
      "pkill"
    );
    if (typeof r === "number") return r;
    var sent = 0;
    r.hits.forEach(function (h) {
      var bad = false;
      COMMANDS.kill.run(["-" + sig, String(h.row[1])], {
        sh: io.sh,
        out: io.out,
        err: function (t) {
          bad = true;
          io.err(t.replace(/^bash: kill: \((\d+)\) - (.*)$/m, "pkill: killing pid $1 failed: $2"));
        },
      });
      if (!bad) sent++;
    });
    return sent ? 0 : 1;
  });
  // the process table: everyone's processes on gpu01; on the laptop only init and your shell
  function procTable(sh) {
    return sh.host === "gpu01"
      ? PROCS
      : PROCS.filter(function (p) {
          return p[1] === 1 || p[0] === "alice";
        });
  }
  // alice's running training jobs, as ps rows (extra fields: elapsed time, parent PID)
  function jobRows(sh) {
    if (sh.host !== "gpu01") return [];
    return sh.jobs
      .filter(function (j) {
        return j.alive && j.kind === "train";
      })
      .map(function (j) {
        var sec = (sh.ticks - j.start) * 7 + 3;
        return ["alice", j.pid, 99.6, 2.1, 25165824, 11534336, j.screen === "main" ? "pts/2" : "pts/3", "Rl+", "10:21", "0:" + two(Math.min(59, sec)), j.cmd, two(Math.floor(sec / 60)) + ":" + two(sec % 60), j.pid - 7];
      });
  }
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
    io.err("top: " + T("interactive programs are not simulated here. Try: ps aux --sort=-%cpu | head") + "\n");
    return 1;
  });
  def("kill", "send a signal to a process (default TERM, -9 KILL); only your own processes", { l: "list the signal names", s: "the signal to send", "9": "SIGKILL: cannot be caught, the process dies at once" }, function (a, io) {
    var sh = io.sh,
      sig = "TERM",
      pids = [],
      code = 0;
    if (a[0] === "-l") return io.out(" 1) SIGHUP\t 2) SIGINT\t 3) SIGQUIT\t 9) SIGKILL\t15) SIGTERM\t18) SIGCONT\t19) SIGSTOP\n"), 0;
    for (var i = 0; i < a.length; i++) {
      var m = a[i].match(/^-(?:SIG)?([A-Z]+|\d+)$/);
      if (a[i] === "-s" || a[i] === "-n") sig = String(a[++i] || "").replace(/^SIG/, "");
      else if (m) sig = m[1];
      else pids.push(a[i]);
    }
    if (!pids.length) return io.err("kill: usage: kill [-s sigspec | -n signum | -sigspec] pid | jobspec ... or kill -l [sigspec]\n"), 2;
    pids.forEach(function (pid) {
      if (!/^\d+$/.test(pid)) {
        io.err("bash: kill: " + pid + ": arguments must be process or job IDs\n");
        code = 1;
        return;
      }
      var j = sh.host === "gpu01" && sh.jobs.filter(function (x) {
        return x.alive && x.kind === "train" && String(x.pid) === pid;
      })[0];
      if (j) {
        sh.killJob(j, sig);
        sh.note = T("Your own process ") + pid + " (" + j.cmd + T(") got SIG") + (sig === "9" ? "KILL" : sig === "15" ? "TERM" : sig) + T(" and ended; its GPU memory is free again.");
        return;
      }
      var p = procTable(sh).filter(function (x) {
        return String(x[1]) === pid;
      })[0];
      if (!p) {
        io.err("bash: kill: (" + pid + ") - No such process\n");
        code = 1;
      } else if (p[0] !== "alice") {
        io.err("bash: kill: (" + pid + ") - Operation not permitted\n");
        sh.note = TT("Process ") + pid + T(" belongs to ") + p[0] + T(". You may only signal your own processes; on a shared server, ask its owner (or the admins) instead.");
        code = 1;
      } else {
        io.err(T("(practice shell: ") + pid + T(" is your own login shell; it keeps running here)") + "\n");
        code = 1;
      }
    });
    return code;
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

  // ---------- the editor: a small vim ----------
  // Vim(sh, path, text, isNew): the buffer and its key handling, without DOM. key(k) takes one key:
  // a character, or "Esc", "Enter", "Backspace", "Delete", "Left", "Right", "Up", "Down", "C-r".
  function wcls(ch) {
    if (ch === undefined || ch === "\n" || /\s/.test(ch)) return 0;
    return /\w/.test(ch) ? 1 : 2;
  }
  function Vim(sh, path, text, isNew) {
    this.sh = sh;
    this.path = path;
    this.name = basename(path);
    this.isNew = !!isNew;
    this.lines = lines(text || "");
    if (!this.lines.length) this.lines = [""];
    this.saved = this.text();
    this.r = 0;
    this.c = 0;
    this.want = 0; // the column j/k try to keep
    this.top = 0;
    this.mode = "normal"; // normal, insert, visual, visual line, command
    this.pending = "";
    this.cmdline = "";
    this.cmdKind = ":";
    this.msg = isNew ? '"' + this.name + '" [New]' : '"' + this.name + '" ' + this.lines.length + "L, " + text.length + "B";
    this.number = false;
    this.undos = [];
    this.redos = [];
    this.reg = { text: "", line: false };
    this.dot = null; // keys of the last change, for .
    this.rec = null; // keys being recorded for .
    this.replaying = false;
    this.search = null; // {pat, back}
    this.vr = 0;
    this.vc = 0;
    this.closed = false;
    this.last = ""; // what the last command did, for the readout
    this.lastEx = "";
  }
  Vim.ROWS = 14;
  Vim.prototype.text = function () {
    return this.lines.join("\n") + "\n";
  };
  Vim.prototype.modified = function () {
    return this.text() !== this.saved || (this.isNew && this.lines.length > 1);
  };
  Vim.prototype.len = function (r) {
    return this.lines[r === undefined ? this.r : r].length;
  };
  Vim.prototype.clamp = function (insert) {
    var n = this.lines.length;
    if (this.r >= n) this.r = n - 1;
    if (this.r < 0) this.r = 0;
    var max = this.len() - (insert || this.mode === "insert" ? 0 : 1);
    if (this.c > max) this.c = max;
    if (this.c < 0) this.c = 0;
  };
  Vim.prototype.firstNb = function (r) {
    var m = this.lines[r].match(/^\s*/)[0].length;
    return Math.min(m, Math.max(0, this.lines[r].length - 1));
  };
  Vim.prototype.at = function (r, c) {
    var l = this.lines[r];
    return c < l.length ? l.charAt(c) : "\n";
  };
  // step through the buffer one character at a time, with the end of each line as a "\n" position
  Vim.prototype.fwd = function (p) {
    if (p.c < this.len(p.r)) return { r: p.r, c: p.c + 1 };
    if (p.r < this.lines.length - 1) return { r: p.r + 1, c: 0 };
    return null;
  };
  Vim.prototype.back = function (p) {
    if (p.c > 0) return { r: p.r, c: Math.min(p.c - 1, this.len(p.r)) };
    if (p.r > 0) return { r: p.r - 1, c: this.len(p.r - 1) };
    return null;
  };
  Vim.prototype.cls = function (p) {
    var k = wcls(this.at(p.r, p.c));
    return this.big && k ? 1 : k;
  };
  Vim.prototype.emptyLine = function (p) {
    return p.c === 0 && this.len(p.r) === 0;
  };
  Vim.prototype.wordFwd = function (p) {
    var k = this.cls(p),
      q = p,
      n;
    if (k) while ((n = this.fwd(q)) && this.cls(n) === k && n.r === q.r) q = n;
    n = this.fwd(q);
    if (!n) return { r: q.r, c: this.len(q.r), end: true };
    q = n;
    while (this.cls(q) === 0 && !this.emptyLine(q)) {
      n = this.fwd(q);
      if (!n) return { r: q.r, c: this.len(q.r), end: true };
      q = n;
    }
    return q;
  };
  Vim.prototype.wordEnd = function (p) {
    var q = this.fwd(p),
      n;
    while (q && this.cls(q) === 0) q = this.fwd(q);
    if (!q) return p;
    var k = this.cls(q);
    while ((n = this.fwd(q)) && n.r === q.r && this.cls(n) === k) q = n;
    return q;
  };
  Vim.prototype.wordBack = function (p) {
    var q = this.back(p),
      n;
    while (q && this.cls(q) === 0 && !this.emptyLine(q)) q = this.back(q);
    if (!q) return { r: 0, c: 0 };
    var k = this.cls(q);
    if (k) while ((n = this.back(q)) && n.r === q.r && this.cls(n) === k) q = n;
    return q;
  };
  // A motion from the cursor: returns {r, c, line (linewise), incl (inclusive)} or null when it cannot move.
  Vim.prototype.motion = function (m, n, arg, forOp) {
    var r = this.r,
      c = this.c,
      i,
      p = { r: r, c: c },
      L = this.lines.length;
    this.big = m === "W" || m === "B" || m === "E";
    switch (m) {
      case "h":
      case "Left":
      case "Backspace":
        return c > 0 ? { r: r, c: Math.max(0, c - n) } : null;
      case "l":
      case "Right":
      case " ":
        if (forOp) return { r: r, c: Math.min(this.len(), c + n) };
        return c < this.len() - 1 ? { r: r, c: Math.min(this.len() - 1, c + n) } : null;
      case "j":
      case "Down":
      case "Enter":
      case "+":
        if (r >= L - 1) return null;
        r = Math.min(L - 1, r + n);
        return { r: r, c: m === "Enter" || m === "+" ? this.firstNb(r) : this.want, line: true, keep: m !== "Enter" && m !== "+" };
      case "k":
      case "Up":
      case "-":
        if (r === 0) return null;
        r = Math.max(0, r - n);
        return { r: r, c: m === "-" ? this.firstNb(r) : this.want, line: true, keep: m !== "-" };
      case "0":
      case "Home":
        return { r: r, c: 0 };
      case "^":
        return { r: r, c: this.firstNb(r) };
      case "$":
      case "End":
        r = Math.min(L - 1, r + n - 1);
        return { r: r, c: Math.max(0, this.len(r) - 1), incl: true, eol: true };
      case "gg":
      case "G":
        r = arg ? Math.min(L, n) - 1 : m === "gg" ? 0 : L - 1;
        return { r: r, c: this.firstNb(r), line: true };
      case "w":
      case "W":
        for (i = 0; i < n; i++) {
          var q = this.wordFwd(p);
          if (forOp && (q.r > p.r || q.end) && i === n - 1) {
            // an operator never runs past the end of the line the last word is on
            p = q.end ? q : { r: p.r, c: this.len(p.r) };
            if (q.r > p.r) p = { r: q.r - 1, c: this.len(q.r - 1) };
            break;
          }
          p = q;
        }
        if (!forOp && p.end) p = { r: p.r, c: Math.max(0, p.c - 1) };
        return p.r === r && p.c === c ? null : { r: p.r, c: p.c };
      case "e":
      case "E":
        for (i = 0; i < n; i++) p = this.wordEnd(p);
        return { r: p.r, c: p.c, incl: true };
      case "b":
      case "B":
        for (i = 0; i < n; i++) p = this.wordBack(p);
        return p.r === r && p.c === c ? null : p;
      case "f":
      case "t":
      case "F":
      case "T":
        var l = this.lines[r],
          j = c;
        for (i = 0; i < n; i++) {
          j = m === "f" || m === "t" ? l.indexOf(arg, j + 1 + (m === "t" && i === 0 ? 1 : 0)) : l.lastIndexOf(arg, j - 1 - (m === "T" && i === 0 ? 1 : 0));
          if (j < 0) return null;
        }
        if (m === "t") j--;
        if (m === "T") j++;
        return { r: r, c: j, incl: m === "f" || m === "t" };
      case "n":
      case "N":
        p = null;
        for (i = 0; i < n; i++) {
          var s = this.find(this.search, m === "N", p);
          if (!s) return null;
          p = s;
        }
        return p;
    }
    return null;
  };
  // Find the next match of search {pat, back} from p (default: the cursor). Sets this.msg on wrap or failure.
  Vim.prototype.find = function (s, flip, p) {
    if (!s) {
      this.msg = "E35: No previous regular expression";
      return null;
    }
    var re = vimRe(s.pat, "g");
    var back = flip ? !s.back : s.back;
    p = p || { r: this.r, c: this.c };
    var L = this.lines.length,
      i,
      m,
      self = this;
    function hits(r) {
      var out = [];
      re.lastIndex = 0;
      var l = self.lines[r];
      while ((m = re.exec(l))) {
        out.push(m.index);
        if (m[0] === "") re.lastIndex++;
      }
      return out;
    }
    for (i = 0; i <= L; i++) {
      var r = back ? (p.r - i + L * 2) % L : (p.r + i) % L;
      var h = hits(r);
      if (back) h.reverse();
      for (var k = 0; k < h.length; k++) {
        var ok = i === 0 ? (back ? h[k] < p.c : h[k] > p.c) : true;
        if (i === L && (back ? h[k] < p.c : h[k] > p.c)) ok = false;
        if (i === L) ok = back ? h[k] >= p.c : h[k] <= p.c;
        if (ok) {
          var wrapped = back ? r > p.r || (r === p.r && i > 0) : r < p.r || (r === p.r && i > 0);
          this.msg = wrapped ? (back ? "search hit TOP, continuing at BOTTOM" : "search hit BOTTOM, continuing at TOP") : (back ? "?" : "/") + s.pat;
          return { r: r, c: h[k] };
        }
      }
    }
    this.msg = "E486: Pattern not found: " + s.pat;
    return null;
  };
  // vim pattern -> JS RegExp: \( \) \| \< \> \+ \? \= are special; bare ( ) | + ? { } are literal
  function vimRe(p, flags) {
    var out = "",
      i = 0;
    if (p.indexOf("\\v") === 0) {
      // "very magic": already close to a JS regex
      try {
        return new RegExp(p.slice(2).replace(/[<>]/g, "\\b"), flags);
      } catch (e) {}
    }
    for (; i < p.length; i++) {
      var ch = p.charAt(i);
      if (ch === "\\" && i + 1 < p.length) {
        var nx = p.charAt(++i);
        if ("()|+?{}".indexOf(nx) >= 0) out += nx;
        else if (nx === "=") out += "?";
        else if (nx === "<" || nx === ">") out += "\\b";
        else out += "\\" + nx;
      } else if ("()|+?{}".indexOf(ch) >= 0) out += "\\" + ch;
      else out += ch;
    }
    try {
      return new RegExp(out, flags);
    } catch (e) {
      return new RegExp(p.replace(/[.*+?^${}()|[\]\\\/]/g, "\\$&"), flags);
    }
  }
  // ---- undo, registers ----
  Vim.prototype.snap = function () {
    this.undos.push({ lines: this.lines.slice(), r: this.r, c: this.c });
    if (this.undos.length > 200) this.undos.shift();
    this.redos = [];
  };
  Vim.prototype.undo = function (n, redo) {
    var from = redo ? this.redos : this.undos,
      to = redo ? this.undos : this.redos,
      done = 0;
    for (var i = 0; i < n && from.length; i++) {
      var s = from.pop();
      to.push({ lines: this.lines.slice(), r: redo ? s.r : this.r, c: redo ? s.c : this.c });
      this.lines = s.lines;
      this.r = s.r;
      this.c = s.c;
      done++;
    }
    this.clamp();
    if (!done) this.msg = redo ? "Already at newest change" : "Already at oldest change";
    else this.msg = done + (done === 1 ? " change" : " changes") + (redo ? "; after #" : "; before #") + (this.undos.length + (redo ? 0 : 1));
    return done;
  };
  // ---- the vim command ----
  // ---- normal-mode command parsing ----
  var VOPS = { d: "delete", c: "change", y: "yank (copy)", ">": "indent", "<": "unindent" };
  var VMOT = { h: 1, j: 1, k: 1, l: 1, w: 1, b: 1, e: 1, W: 1, B: 1, E: 1, 0: 1, "^": 1, $: 1, G: 1, n: 1, N: 1, Left: 1, Right: 1, Up: 1, Down: 1, Home: 1, End: 1, " ": 1, Enter: 1, "+": 1, "-": 1 };
  var VALIAS = { x: "dl", X: "dh", D: "d$", C: "c$", s: "cl", S: "cc", Y: "yy" };
  // keys (array) -> null (wait for more), false (not a command), or {count, op, m, arg, obj, cmd}
  function vparse(keys, visual) {
    var i = 0,
      n1 = "",
      n2 = "",
      p = {};
    function num() {
      var s = "";
      while (i < keys.length && /^[0-9]$/.test(keys[i]) && (s !== "" || keys[i] !== "0")) s += keys[i++];
      return s;
    }
    function motionOrObj(allowObj) {
      if (i >= keys.length) return null;
      var k = keys[i++];
      if (k === "g") {
        if (i >= keys.length) return null;
        if (keys[i++] !== "g") return false;
        p.m = "gg";
        return p;
      }
      if (k === "f" || k === "t" || k === "F" || k === "T") {
        if (i >= keys.length) return null;
        if (keys[i].length !== 1) return false;
        p.m = k;
        p.arg = keys[i++];
        return p;
      }
      if (allowObj && (k === "i" || k === "a")) {
        if (i >= keys.length) return null;
        var o = keys[i++];
        if (!/^[wW"'`()bB{}\[\]<>]$/.test(o)) return false;
        p.obj = k + o;
        return p;
      }
      if (VMOT[k] && !(k === "Backspace")) {
        p.m = k;
        return p;
      }
      if (k === "Backspace" && !p.op) {
        p.m = k;
        return p;
      }
      return false;
    }
    n1 = num();
    p.count = n1 ? parseInt(n1, 10) : 0;
    if (i >= keys.length) return null;
    var k = keys[i];
    if (VALIAS[k] && !visual) {
      var rest = vparse(VALIAS[k].split(""), false);
      rest.count = p.count;
      rest.alias = k;
      return i + 1 === keys.length ? rest : false;
    }
    if (VOPS[k] && !visual) {
      p.op = k;
      i++;
      n2 = num();
      if (n2) p.count = (p.count || 1) * parseInt(n2, 10);
      if (i >= keys.length) return null;
      if (keys[i] === k) {
        p.m = "line";
        i++;
      } else {
        var r = motionOrObj(true);
        if (!r) return r;
      }
      return i === keys.length ? p : false;
    }
    if (k === "r" || k === "Z" || (visual && (k === "i" || k === "a"))) {
      if (i + 1 >= keys.length) return null;
      if (visual) {
        var r2 = motionOrObj(true);
        return r2;
      }
      p.cmd = k;
      p.arg = keys[i + 1];
      return i + 2 === keys.length ? p : false;
    }
    if (k === "g" || k === "f" || k === "t" || k === "F" || k === "T" || VMOT[k]) {
      var r3 = motionOrObj(false);
      if (!r3) return r3;
      return i === keys.length ? p : false;
    }
    p.cmd = k;
    return i + 1 === keys.length ? p : false;
  }
  // ---- text objects: a charwise range {r1, c1, r2, c2} (end exclusive) on the cursor line ----
  Vim.prototype.object = function (o) {
    var l = this.lines[this.r],
      c = this.c,
      s,
      e,
      kind = o.charAt(1),
      around = o.charAt(0) === "a";
    if (kind === "w" || kind === "W") {
      if (!l.length) return null;
      var big = kind === "W";
      var K = function (ch) {
        var k = wcls(ch);
        return big && k ? 1 : k;
      };
      var k = K(l.charAt(c));
      s = c;
      e = c + 1;
      while (s > 0 && K(l.charAt(s - 1)) === k) s--;
      while (e < l.length && K(l.charAt(e)) === k) e++;
      if (around) {
        if (k === 0) {
          if (e < l.length) {
            var k2 = K(l.charAt(e));
            while (e < l.length && K(l.charAt(e)) === k2) e++;
          }
        } else if (e < l.length && K(l.charAt(e)) === 0) while (e < l.length && K(l.charAt(e)) === 0) e++;
        else while (s > 0 && K(l.charAt(s - 1)) === 0) s--;
      }
      return { r1: this.r, c1: s, r2: this.r, c2: e };
    }
    if (kind === '"' || kind === "'" || kind === "`") {
      var qs = [];
      for (var i = 0; i < l.length; i++) if (l.charAt(i) === kind && (i === 0 || l.charAt(i - 1) !== "\\")) qs.push(i);
      var a = -1,
        b = -1;
      for (i = 0; i + 1 < qs.length; i += 2)
        if (qs[i] <= c && c <= qs[i + 1]) {
          a = qs[i];
          b = qs[i + 1];
          break;
        }
      if (a < 0)
        for (i = 0; i + 1 < qs.length; i++)
          if (qs[i] > c) {
            a = qs[i];
            b = qs[i + 1];
            break;
          }
      if (a < 0) return null;
      if (!around) return { r1: this.r, c1: a + 1, r2: this.r, c2: b };
      s = a;
      e = b + 1;
      if (e < l.length && /\s/.test(l.charAt(e))) while (e < l.length && /\s/.test(l.charAt(e))) e++;
      else while (s > 0 && /\s/.test(l.charAt(s - 1))) s--;
      return { r1: this.r, c1: s, r2: this.r, c2: e };
    }
    var pairs = { "(": "()", ")": "()", b: "()", "[": "[]", "]": "[]", "{": "{}", "}": "{}", B: "{}", "<": "<>", ">": "<>" };
    var pr = pairs[kind];
    if (!pr) return null;
    var depth = 0,
      op = -1,
      cl = -1;
    for (i = c; i >= 0; i--) {
      var ch = l.charAt(i);
      if (ch === pr.charAt(1) && i !== c) depth++;
      else if (ch === pr.charAt(0)) {
        if (!depth) {
          op = i;
          break;
        }
        depth--;
      }
    }
    if (op < 0) return null;
    depth = 0;
    for (i = op + 1; i < l.length; i++) {
      ch = l.charAt(i);
      if (ch === pr.charAt(0)) depth++;
      else if (ch === pr.charAt(1)) {
        if (!depth) {
          cl = i;
          break;
        }
        depth--;
      }
    }
    if (cl < 0) return null;
    return around ? { r1: this.r, c1: op, r2: this.r, c2: cl + 1 } : { r1: this.r, c1: op + 1, r2: this.r, c2: cl };
  };
  // ---- editing primitives ----
  Vim.prototype.getRange = function (g) {
    if (g.line) return this.lines.slice(g.r1, g.r2 + 1).join("\n");
    if (g.r1 === g.r2) return this.lines[g.r1].slice(g.c1, g.c2);
    var t = [this.lines[g.r1].slice(g.c1)];
    for (var r = g.r1 + 1; r < g.r2; r++) t.push(this.lines[r]);
    t.push(this.lines[g.r2].slice(0, g.c2));
    return t.join("\n");
  };
  Vim.prototype.cut = function (g) {
    if (g.line) {
      this.lines.splice(g.r1, g.r2 - g.r1 + 1);
      if (!this.lines.length) this.lines = [""];
      return;
    }
    var head = this.lines[g.r1].slice(0, g.c1),
      tail = this.lines[g.r2].slice(g.c2);
    this.lines.splice(g.r1, g.r2 - g.r1 + 1, head + tail);
  };
  Vim.prototype.insertText = function (t) {
    // insert t (may hold newlines) at the cursor; the cursor ends after it
    var l = this.lines[this.r],
      parts = t.split("\n"),
      tail = l.slice(this.c);
    parts[0] = l.slice(0, this.c) + parts[0];
    var lastLen = parts[parts.length - 1].length;
    parts[parts.length - 1] += tail;
    Array.prototype.splice.apply(this.lines, [this.r, 1].concat(parts));
    this.r += parts.length - 1;
    this.c = lastLen;
  };
  // the range an operator covers, from a parsed command; null when the motion fails
  Vim.prototype.opRange = function (p) {
    var n = p.count || 1;
    if (p.m === "line") {
      if (this.r + n - 1 >= this.lines.length) n = this.lines.length - this.r;
      return { line: true, r1: this.r, r2: this.r + n - 1 };
    }
    if (p.obj) return this.object(p.obj);
    var m = p.m;
    if (p.op === "c" && (m === "w" || m === "W") && wcls(this.at(this.r, this.c)) !== 0) m = m === "w" ? "e" : "E"; // cw works like ce
    var t = this.motion(m, n, p.arg, true);
    if (!t) return null;
    if (m === "gg" || m === "G" || t.line) return { line: true, r1: Math.min(this.r, t.r), r2: Math.max(this.r, t.r) };
    var a = { r: this.r, c: this.c },
      b = { r: t.r, c: t.c };
    if (b.r < a.r || (b.r === a.r && b.c < a.c)) {
      var x = a;
      a = b;
      b = x;
    }
    var c2 = b.c + (t.incl ? 1 : 0);
    if (c2 > this.len(b.r)) c2 = this.len(b.r);
    return { r1: a.r, c1: a.c, r2: b.r, c2: c2 };
  };
  Vim.prototype.applyOp = function (op, g) {
    var t = this.getRange(g),
      nl = g.line ? g.r2 - g.r1 + 1 : 0,
      i;
    if (op === "y") {
      this.reg = { text: t, line: !!g.line };
      this.r = g.r1;
      if (!g.line) this.c = g.c1;
      if (nl > 2) this.msg = nl + " lines yanked";
      this.clamp();
      return;
    }
    this.snap();
    if (op === ">" || op === "<") {
      for (i = g.r1; i <= g.r2; i++) {
        if (op === ">") {
          if (this.lines[i].length) this.lines[i] = "  " + this.lines[i];
        } else this.lines[i] = this.lines[i].replace(/^ {1,2}|^\t/, "");
      }
      this.r = g.r1;
      this.c = this.firstNb(g.r1);
      var nn = g.r2 - g.r1 + 1;
      if (nn > 2) this.msg = nn + " lines " + op + "ed 1 time";
      return;
    }
    this.reg = { text: t, line: !!g.line };
    if (op === "c" && g.line) {
      var ind = this.lines[g.r1].match(/^\s*/)[0];
      this.lines.splice(g.r1, nl, ind);
      this.r = g.r1;
      this.c = ind.length;
      this.mode = "insert";
      return;
    }
    this.cut(g);
    if (g.line) {
      this.r = Math.min(g.r1, this.lines.length - 1);
      this.c = this.firstNb(this.r);
      if (nl > 2) this.msg = nl + " fewer lines";
    } else {
      this.r = g.r1;
      this.c = g.c1;
    }
    if (op === "c") this.mode = "insert";
    this.clamp();
  };
  Vim.prototype.put = function (before, n) {
    var reg = this.reg,
      i;
    if (!reg.text && !reg.line) {
      this.msg = "E353: Nothing in register \"";
      return false;
    }
    this.snap();
    if (reg.line) {
      var add = [];
      for (i = 0; i < n; i++) add = add.concat(reg.text.split("\n"));
      var at = before ? this.r : this.r + 1;
      Array.prototype.splice.apply(this.lines, [at, 0].concat(add));
      this.r = at;
      this.c = this.firstNb(at);
      return true;
    }
    var t = "";
    for (i = 0; i < n; i++) t += reg.text;
    if (!before && this.len()) this.c++;
    var multi = t.indexOf("\n") >= 0,
      r0 = this.r,
      c0 = this.c;
    this.insertText(t);
    if (multi) {
      this.r = r0;
      this.c = c0;
    } else this.c = Math.max(0, this.c - 1);
    this.clamp();
    return true;
  };
  // ---- one key ----
  Vim.prototype.key = function (k) {
    if (this.closed) return;
    if (this.mode === "insert") this.insertKey(k);
    else if (this.mode === "command") this.cmdKey(k);
    else this.normalKey(k);
    this.clamp();
    this.sync();
  };
  Vim.prototype.sync = function () {
    if (this.closed) {
      if (this.sh.vim && this.sh.vim.ed === this) this.sh.vim = null;
      return;
    }
    this.sh.vim = { path: this.path, mode: this.mode, modified: this.modified(), ed: this };
  };
  Vim.prototype.insertKey = function (k) {
    if (this.rec && !this.replaying) this.rec.push(k);
    var l = this.lines[this.r];
    if (k === "Esc") {
      this.mode = "normal";
      if (this.c > 0) this.c--;
      var u = this.undos[this.undos.length - 1];
      if (u && u.lines.join("\n") === this.lines.join("\n")) this.undos.pop();
      if (this.rec && !this.replaying) {
        this.dot = this.rec;
        this.rec = null;
      }
      this.done(this.last);
      return;
    }
    if (k === "Enter") this.insertText("\n");
    else if (k === "Backspace") {
      if (this.c > 0) {
        this.lines[this.r] = l.slice(0, this.c - 1) + l.slice(this.c);
        this.c--;
      } else if (this.r > 0) {
        this.c = this.len(this.r - 1);
        this.lines[this.r - 1] += l;
        this.lines.splice(this.r, 1);
        this.r--;
      }
    } else if (k === "Delete") {
      if (this.c < l.length) this.lines[this.r] = l.slice(0, this.c) + l.slice(this.c + 1);
      else if (this.r < this.lines.length - 1) {
        this.lines[this.r] += this.lines[this.r + 1];
        this.lines.splice(this.r + 1, 1);
      }
    } else if (k === "Left") this.c = Math.max(0, this.c - 1);
    else if (k === "Right") this.c = Math.min(l.length, this.c + 1);
    else if (k === "Up" || k === "Down") {
      this.r = Math.max(0, Math.min(this.lines.length - 1, this.r + (k === "Up" ? -1 : 1)));
      this.c = Math.min(this.c, this.len());
    } else if (k === "Tab") this.insertText("  ");
    else if (k.length === 1) this.insertText(k);
  };
  Vim.prototype.cmdKey = function (k) {
    if (k === "Esc") {
      this.mode = "normal";
      this.cmdline = "";
      return;
    }
    if (k === "Backspace") {
      if (!this.cmdline) this.mode = "normal";
      else this.cmdline = this.cmdline.slice(0, -1);
      return;
    }
    if (k === "Enter") {
      var t = this.cmdline,
        kind = this.cmdKind;
      this.cmdline = "";
      this.mode = "normal";
      if (kind === ":") this.ex(t);
      else {
        var pat = t || (this.search && this.search.pat);
        if (!pat) {
          this.msg = "E35: No previous regular expression";
          return;
        }
        this.search = { pat: pat, back: kind === "?" };
        var p = this.find(this.search);
        if (p) {
          this.r = p.r;
          this.c = p.c;
          this.want = p.c;
        }
        this.done(kind + t + (kind === "?" ? TT(" = search backward for ") : TT(" = search forward for ")) + pat + TT(" (n: next, N: previous)"));
      }
      return;
    }
    if (k.length === 1) this.cmdline += k;
  };
  Vim.prototype.done = function (desc) {
    this.last = desc || "";
    this.lastSeq = (this.lastSeq || 0) + 1;
  };
  Vim.prototype.normalKey = function (k) {
    var visual = this.mode === "visual" || this.mode === "visual line";
    if (k === "Esc") {
      if (this.pending.length) this.pending = [];
      else if (visual) this.mode = "normal";
      else this.msg = "";
      this.pending = [];
      return;
    }
    if (!this.pending.length) this.pending = [];
    this.pending.push(k);
    if (k === "C-r" && this.pending.length > 1 && !/^[0-9]+$/.test(this.pending.slice(0, -1).join(""))) {
      this.pending = [];
      return;
    }
    var keys = this.pending.slice();
    var p = k === "C-r" ? { cmd: "C-r", count: parseInt(keys.slice(0, -1).join(""), 10) || 0 } : vparse(keys, visual);
    if (p === null) return;
    this.pending = [];
    if (p === false) return;
    if (!this.replaying) this.msg = "";
    if (visual) this.visualCmd(p, keys);
    else this.normalCmd(p, keys);
  };
  Vim.prototype.moveTo = function (t, m) {
    this.r = t.r;
    if (t.keep) this.c = Math.min(this.want, Math.max(0, this.len(t.r) - 1));
    else {
      this.c = t.c;
      this.want = t.eol ? Infinity : t.c;
    }
    this.clamp();
    if (!t.keep && !t.eol) this.want = this.c;
  };
  var VCHANGE = { x: 1, X: 1, D: 1, C: 1, s: 1, S: 1, p: 1, P: 1, r: 1, J: 1, "~": 1, o: 1, O: 1, i: 1, a: 1, A: 1, I: 1 };
  Vim.prototype.normalCmd = function (p, keys) {
    var n = p.count || 1;
    var desc = vdescribe(p, keys);
    var changes = (p.op && p.op !== "y") || VCHANGE[p.cmd] || VCHANGE[p.alias];
    if (changes && !this.replaying) this.rec = keys.slice();
    var ok = true;
    if (p.op) {
      var g = this.opRange(p);
      if (!g) ok = false;
      else this.applyOp(p.op, g);
    } else if (p.m) {
      var t = this.motion(p.m, n, p.m === "G" || p.m === "gg" ? !!p.count : p.arg);
      if (t) this.moveTo(t, p.m);
      else ok = false;
    } else
      switch (p.cmd) {
        case "i":
        case "a":
        case "A":
        case "I":
          this.snap();
          if (p.cmd === "a" && this.len()) this.c++;
          if (p.cmd === "A") this.c = this.len();
          if (p.cmd === "I") this.c = this.lines[this.r].match(/^\s*/)[0].length;
          this.mode = "insert";
          break;
        case "o":
        case "O":
          this.snap();
          var ind = this.lines[this.r].match(/^\s*/)[0];
          var at = p.cmd === "o" ? this.r + 1 : this.r;
          this.lines.splice(at, 0, ind);
          this.r = at;
          this.c = ind.length;
          this.mode = "insert";
          break;
        case "p":
        case "P":
          ok = this.put(p.cmd === "P", n);
          break;
        case "u":
          ok = this.undo(n) > 0;
          break;
        case "C-r":
          ok = this.undo(n, true) > 0;
          desc = (p.count ? p.count : "") + TT("Ctrl-r = redo") + (n > 1 ? " " + n + TT(" changes") : "");
          break;
        case ".":
          if (!this.dot) {
            ok = false;
            break;
          }
          var dk = this.dot.slice();
          if (p.count) {
            while (dk.length && /^[0-9]$/.test(dk[0])) dk.shift();
            dk = String(p.count).split("").concat(dk);
          }
          desc = TT(". = repeat the last change (") + this.dot.join("").replace(/Esc$/, "") + ")";
          this.replaying = true;
          this.pending = [];
          for (var i = 0; i < dk.length; i++) this.key(dk[i]);
          this.replaying = false;
          break;
        case "r":
          if (this.c + n > this.len() || p.arg.length !== 1) {
            ok = false;
            break;
          }
          this.snap();
          var L = this.lines[this.r];
          this.lines[this.r] = L.slice(0, this.c) + new Array(n + 1).join(p.arg) + L.slice(this.c + n);
          this.c += n - 1;
          break;
        case "J":
          if (this.r >= this.lines.length - 1) {
            ok = false;
            break;
          }
          this.snap();
          for (var j = 0; j < Math.max(1, n - 1) && this.r < this.lines.length - 1; j++) {
            var a = this.lines[this.r].replace(/\s+$/, ""),
              b = this.lines[this.r + 1].replace(/^\s+/, "");
            this.c = a.length;
            this.lines.splice(this.r, 2, a + (a && b ? " " : "") + b);
          }
          break;
        case "~":
          if (!this.len()) {
            ok = false;
            break;
          }
          this.snap();
          var s = this.lines[this.r],
            e = Math.min(s.length, this.c + n),
            mid = s.slice(this.c, e).replace(/./g, function (ch) {
              return ch === ch.toUpperCase() ? ch.toLowerCase() : ch.toUpperCase();
            });
          this.lines[this.r] = s.slice(0, this.c) + mid + s.slice(e);
          this.c = Math.min(e, s.length - 1);
          break;
        case "v":
        case "V":
          this.mode = p.cmd === "v" ? "visual" : "visual line";
          this.vr = this.r;
          this.vc = this.c;
          break;
        case ":":
        case "/":
        case "?":
          this.mode = "command";
          this.cmdKind = p.cmd;
          this.cmdline = p.count && p.cmd === ":" ? ".,.+" + (p.count - 1) : "";
          return;
        case "Z":
          if (p.arg === "Z") this.ex("x");
          else if (p.arg === "Q") this.ex("q!");
          else ok = false;
          return;
        case "Esc":
          break;
        default:
          ok = false;
          desc = "";
          if (p.cmd && p.cmd.length === 1) this.msg = T("Not in this practice vim: ") + p.cmd;
      }
    if (!ok && changes && !this.replaying) this.rec = null;
    if (changes && !this.replaying && this.mode !== "insert" && ok) {
      this.dot = this.rec;
      this.rec = null;
    }
    if (ok || desc) this.done(desc + (ok ? "" : TT(" (nothing to do here)")));
  };
  Vim.prototype.visualCmd = function (p, keys) {
    var line = this.mode === "visual line";
    var a = { r: this.vr, c: this.vc },
      b = { r: this.r, c: this.c };
    if (b.r < a.r || (b.r === a.r && b.c < a.c)) {
      var x = a;
      a = b;
      b = x;
    }
    var g = line ? { line: true, r1: a.r, r2: b.r } : { r1: a.r, c1: a.c, r2: b.r, c2: Math.min(b.c + 1, this.len(b.r)) };
    var what = line ? (b.r - a.r + 1 > 1 ? TT("the %n selected lines").replace("%n", b.r - a.r + 1) : TT("the selected line")) : TT("the selection");
    if (p.obj) {
      var o = this.object(p.obj);
      if (o) {
        if (!(this.vr === this.r && this.vc === this.c)) {
          o.r1 = Math.min(o.r1, this.vr);
          if (o.r1 === this.vr && this.vr === this.r) o.c1 = Math.min(o.c1, this.vc);
        }
        this.vr = o.r1;
        this.vc = o.c1;
        this.r = o.r2;
        this.c = Math.max(o.c1, o.c2 - 1);
        this.mode = "visual";
      }
      this.done("v" + p.obj + TT(" = select ") + TT(VOBJ[p.obj]));
      return;
    }
    if (p.m) {
      var t = this.motion(p.m, p.count || 1, p.m === "G" || p.m === "gg" ? !!p.count : p.arg);
      if (t) this.moveTo(t, p.m);
      this.done(vdescribe(p, keys));
      return;
    }
    var k = p.cmd;
    if (k === "x") k = "d";
    if (k === "v" || k === "V") {
      var want = k === "v" ? "visual" : "visual line";
      this.mode = this.mode === want ? "normal" : want;
      return;
    }
    if (k === "o") {
      var r = this.r,
        c = this.c;
      this.r = this.vr;
      this.c = this.vc;
      this.vr = r;
      this.vc = c;
      return;
    }
    if (k === ":") {
      this.mode = "command";
      this.cmdKind = ":";
      this.cmdline = "'<,'>";
      this.vsel = { r1: a.r, r2: b.r };
      return;
    }
    if (k === "d" || k === "y" || k === "c" || k === ">" || k === "<") {
      this.mode = "normal";
      if (k === ">" || k === "<") g = { line: true, r1: a.r, r2: b.r };
      this.applyOp(k, g);
      if (k === "y" && !line) {
        this.r = a.r;
        this.c = a.c;
      }
      this.done(k + " = " + TT(VOPS[k]) + " " + what);
      return;
    }
    if (k === "J" || k === "~" || k === "u" || k === "U") {
      this.mode = "normal";
      return;
    }
  };
  // ---- what a command did, in words, for the readout ----
  // motions: [alone, alone with count, after an operator, after an operator with count]; %n = count, %a = character
  var VMD = {
    h: ["left", "left %n characters", "the character to the left", "%n characters to the left"],
    l: ["right", "right %n characters", "the character under the cursor", "%n characters"],
    j: ["down a line", "down %n lines", "this line and the one below", "this line and %n below"],
    k: ["up a line", "up %n lines", "this line and the one above", "this line and %n above"],
    w: ["to the next word", "forward %n words", "a word", "%n words"],
    W: ["to the next WORD (space-separated)", "forward %n WORDs", "a WORD", "%n WORDs"],
    b: ["back to the start of a word", "back %n words", "the word before the cursor", "%n words before the cursor"],
    B: ["back a WORD", "back %n WORDs", "the WORD before the cursor", "%n WORDs before the cursor"],
    e: ["to the end of the word", "to the end of the %nth word", "to the end of the word", "to the end of %n words"],
    E: ["to the end of the WORD", "to the end of the %nth WORD", "to the end of the WORD", "to the end of %n WORDs"],
    0: ["to the start of the line", "", "to the start of the line", ""],
    "^": ["to the first non-blank character", "", "to the first non-blank character", ""],
    $: ["to the end of the line", "to the end of the line %n-1 below", "to the end of the line", "to the end of the line %n-1 below"],
    gg: ["to the first line", "to line %n", "to the first line", "to line %n"],
    G: ["to the last line", "to line %n", "to the last line", "to line %n"],
    f: ["to the next %a", "to the %nth %a", "up to and including the next %a", "up to and including the %nth %a"],
    t: ["to just before the next %a", "", "up to (not including) the next %a", ""],
    F: ["back to the previous %a", "", "back to the previous %a", ""],
    T: ["back to just after the previous %a", "", "back to just after the previous %a", ""],
    n: ["to the next match", "to the %nth next match", "", ""],
    N: ["to the previous match", "", "", ""],
    Enter: ["to the start of the next line", "", "", ""],
  };
  var VALT = { Left: "h", Right: "l", Up: "k", Down: "j", Home: "0", End: "$", " ": "l", Backspace: "h", "+": "Enter", "-": "k" };
  var VOBJ = {
    iw: "inside a word (just the word)",
    aw: "a word and the space after it",
    iW: "inside a WORD",
    aW: "a WORD and its space",
    'i"': "inside the quotes",
    'a"': "the quotes and what is inside",
    "i'": "inside the single quotes",
    "a'": "the single quotes and what is inside",
    "i`": "inside the backticks",
    "a`": "the backticks and what is inside",
  };
  ["()", "b", "[]", "{}", "B", "<>"].forEach(function (pp) {
    var nm = { "()": "parentheses", b: "parentheses", "[]": "brackets", "{}": "braces", B: "braces", "<>": "angle brackets" }[pp];
    pp.split("").forEach(function (ch) {
      VOBJ["i" + ch] = "inside the " + nm;
      VOBJ["a" + ch] = "the " + nm + " and what is inside";
    });
  });
  var VCMD = {
    x: ["delete the character under the cursor", "delete %n characters"],
    X: ["delete the character before the cursor", "delete %n characters before the cursor"],
    D: ["delete to the end of the line"],
    C: ["change to the end of the line"],
    s: ["delete the character and start inserting", "delete %n characters and start inserting"],
    S: ["change the whole line"],
    Y: ["yank (copy) the line", "yank (copy) %n lines"],
    p: ["put (paste) after the cursor", "put (paste) %n times after the cursor"],
    P: ["put (paste) before the cursor", "put (paste) %n times before the cursor"],
    u: ["undo the last change", "undo %n changes"],
    i: ["insert before the cursor"],
    a: ["append after the cursor"],
    A: ["append at the end of the line"],
    I: ["insert at the start of the line"],
    o: ["open a new line below and insert"],
    O: ["open a new line above and insert"],
    v: ["visual mode: select characters (then d, y, c, > or <)"],
    V: ["visual line mode: select whole lines"],
    r: ["replace the character with %a", "replace %n characters with %a"],
    J: ["join the next line onto this one", "join %n lines"],
    "~": ["switch the case of the character", "switch the case of %n characters"],
    ZZ: ["write if changed, then quit"],
    ZQ: ["quit without writing"],
  };
  function vfill(s, n, a) {
    return s.replace(/%n-1/g, String(n - 1)).replace(/%n/g, String(n)).replace(/%a/g, a === " " ? TT("space") : a || "");
  }
  function vdescribe(p, keys) {
    var ks = keys.join("").replace(/C-r/g, "Ctrl-r");
    var n = p.count || 0,
      e;
    if (p.alias) {
      e = VCMD[p.alias];
      return ks + " = " + vfill(TT(n > 1 && e[1] ? e[1] : e[0]), n);
    }
    if (p.op) {
      var verb = VOPS[p.op];
      if (p.m === "line") {
        var what = { d: "delete", c: "change", y: "yank (copy)", ">": "indent", "<": "unindent" }[p.op];
        return ks + " = " + TT(what) + (n > 1 ? " " + n + TT(" lines") : p.op === "c" ? TT(" the whole line") : TT(" the line"));
      }
      if (p.obj) return ks + " = " + TT(verb) + " " + (VOBJ[p.obj] ? TT(VOBJ[p.obj]) : p.obj);
      e = VMD[VALT[p.m] || p.m];
      if (!e) return ks + " = " + TT(verb);
      var ph = n > 1 && e[3] ? e[3] : e[2];
      if (p.m === "w" && p.op === "c" && n <= 1) ph = "a word (to its end)";
      return ks + " = " + TT(verb) + " " + vfill(TT(ph), n, p.arg);
    }
    if (p.m) {
      e = VMD[VALT[p.m] || p.m];
      if (!e) return ks;
      return ks + TT(" = move ") + vfill(TT(n > 1 && e[1] ? e[1] : e[0]), n, p.arg);
    }
    var key = p.cmd === "Z" ? "Z" + p.arg : p.cmd;
    e = VCMD[key];
    if (!e) return "";
    return ks + " = " + vfill(TT(n > 1 && e[1] ? e[1] : e[0]), n, p.arg);
  }
  // ---- : commands ----
  Vim.prototype.write = function (name) {
    var abs = name ? normPath(name, this.sh.cwd) : this.path;
    var existed = !!walk(this.sh.fs, abs, true);
    var t = this.text();
    var err = this.sh.writeFile(abs, t);
    if (err) {
      this.msg = 'E212: Can\'t open file for writing: "' + (name || this.name) + '"';
      return false;
    }
    if (abs === this.path) {
      this.saved = t;
      this.isNew = false;
    }
    this.msg = '"' + (name || this.name) + '" ' + (existed ? "" : "[New] ") + this.lines.length + "L, " + t.length + "B written";
    return true;
  };
  Vim.prototype.close = function () {
    this.closed = true;
    this.mode = "closed";
  };
  Vim.prototype.ex = function (line) {
    var self = this,
      L = this.lines.length;
    this.lastEx = line;
    this.sh.lastEx = line.replace(/^\s+|\s+$/g, "");
    var s = line.replace(/^[\s:]+/, ""),
      desc = "";
    // address range
    var r1 = null,
      r2 = null;
    function addr() {
      var m = s.match(/^(\d+|\.|\$|'<|'>)([+-]\d+)?/);
      if (!m) return null;
      s = s.slice(m[0].length);
      var v = m[1] === "." ? self.r : m[1] === "$" ? L - 1 : m[1] === "'<" ? (self.vsel ? self.vsel.r1 : self.r) : m[1] === "'>" ? (self.vsel ? self.vsel.r2 : self.r) : parseInt(m[1], 10) - 1;
      if (m[2]) v += parseInt(m[2], 10);
      return Math.max(0, Math.min(L - 1, v));
    }
    if (s.charAt(0) === "%") {
      r1 = 0;
      r2 = L - 1;
      s = s.slice(1);
    } else {
      r1 = addr();
      if (r1 !== null && s.charAt(0) === ",") {
        s = s.slice(1);
        r2 = addr();
      }
      if (r2 === null) r2 = r1;
    }
    var hasRange = r1 !== null;
    if (r1 === null) r1 = r2 = this.r;
    s = s.replace(/\s+$/, "");
    var cm = s.match(/^([a-zA-Z]*)(!?)\s*(.*)$/),
      name = cm ? cm[1] : "",
      bang = cm && cm[2] === "!",
      arg = cm ? cm[3] : "";
    if (!s) {
      if (hasRange) {
        this.r = r2;
        this.c = this.firstNb(r2);
        this.done(":" + line + TT(" = go to line ") + (r2 + 1));
      }
      return;
    }
    if (/^s(ubstitute)?$/.test(name) || /^s[^a-zA-Z0-9\s]/.test(s)) return this.subst(s.replace(/^s(ubstitute)?/, ""), r1, r2, line);
    switch (name) {
      case "w":
      case "write":
      case "wq":
      case "x":
      case "xit":
      case "exit":
      case "wqa":
      case "xa":
      case "up":
      case "update":
        var quit = name !== "w" && name !== "write" && name !== "up" && name !== "update";
        var needWrite = name === "x" || name === "xit" || name === "exit" || name === "xa" || name === "up" || name === "update" ? this.modified() || !!arg || this.isNew : true;
        if (needWrite && !this.write(arg)) return;
        if (quit) this.close();
        desc = TT({ w: "write the file", write: "write the file", wq: "write the file and quit", wqa: "write and quit", x: "write if changed, then quit", xit: "write if changed, then quit", exit: "write if changed, then quit", xa: "write if changed, then quit", up: "write if changed", update: "write if changed" }[name]);
        if (arg && name.charAt(0) === "w") desc = TT("write to ") + arg;
        break;
      case "q":
      case "quit":
      case "qa":
      case "qall":
        if (!bang && this.modified()) {
          this.msg = "E37: No write since last change (add ! to override)";
          desc = TT("quit, refused: the buffer has unsaved changes (:w first, or :q! to throw them away)");
          break;
        }
        this.close();
        desc = bang ? TT("quit and throw away the changes") : TT("quit");
        break;
      case "e":
      case "edit":
        if (!arg && bang) {
          this.snap();
          this.lines = lines(this.saved);
          if (!this.lines.length) this.lines = [""];
          desc = TT("reload the file, throwing away the changes");
          this.msg = '"' + this.name + '" ' + this.lines.length + "L, " + this.saved.length + "B";
        } else {
          this.msg = "E492: Not an editor command here: :e (this practice vim edits one file)";
        }
        break;
      case "set":
      case "se":
        var opt = arg.replace(/\s+$/, "");
        if (opt === "number" || opt === "nu") this.number = true;
        else if (opt === "nonumber" || opt === "nonu") this.number = false;
        else if (opt === "number!" || opt === "nu!" || opt === "invnumber" || opt === "invnu") this.number = !this.number;
        else if (opt === "number?" || opt === "nu?") this.msg = (this.number ? "  " : "no") + "number";
        else if (/^(no)?(ignorecase|ic|hlsearch|hls|incsearch|is|paste|ruler|ru|showmode|smd)$/.test(opt)) this.ic = /^(ignorecase|ic)$/.test(opt) ? true : /^no(ignorecase|ic)$/.test(opt) ? false : this.ic;
        else {
          this.msg = "E518: Unknown option: " + opt;
          return;
        }
        desc = this.number ? TT("show line numbers") : TT("hide line numbers");
        if (!/n/.test(opt)) desc = TT("set ") + opt;
        break;
      case "noh":
      case "nohlsearch":
        desc = TT("stop highlighting matches");
        break;
      case "d":
      case "delete":
        this.applyOp("d", { line: true, r1: r1, r2: r2 });
        desc = r2 > r1 ? TT("delete lines ") + (r1 + 1) + TT(" to ") + (r2 + 1) : TT("delete line ") + (r1 + 1);
        break;
      case "h":
      case "help":
        this.msg = T("No help files here. Esc, then :q to leave (:q! to throw away changes).");
        return;
      default:
        this.msg = "E492: Not an editor command: " + s;
        return;
    }
    this.done(":" + line + " = " + desc);
  };
  Vim.prototype.subst = function (rest, r1, r2, line) {
    var d = rest.charAt(0);
    if (!d) {
      this.msg = "E35: No previous regular expression";
      return;
    }
    var parts = [],
      cur = "",
      i;
    for (i = 1; i < rest.length; i++) {
      var ch = rest.charAt(i);
      if (ch === "\\" && rest.charAt(i + 1) === d) {
        cur += d;
        i++;
      } else if (ch === d && parts.length < 2) {
        parts.push(cur);
        cur = "";
      } else cur += ch;
    }
    parts.push(cur);
    var pat = parts[0] || (this.search && this.search.pat) || "",
      rep = parts.length > 1 ? parts[1] : "",
      flags = parts.length > 2 ? parts[2] : "";
    if (!pat) {
      this.msg = "E35: No previous regular expression";
      return;
    }
    var re = vimRe(pat, (flags.indexOf("g") >= 0 ? "g" : "") + (flags.indexOf("i") >= 0 || this.ic ? "i" : ""));
    // vim replacement: & and \0 = the match, \1..\9 = groups, \& = a literal &
    var jsRep = "";
    for (i = 0; i < rep.length; i++) {
      var c = rep.charAt(i);
      if (c === "$") jsRep += "$$";
      else if (c === "&") jsRep += "$&";
      else if (c === "\\" && i + 1 < rep.length) {
        var nx = rep.charAt(++i);
        jsRep += /[1-9]/.test(nx) ? "$" + nx : nx === "0" ? "$&" : nx === "n" || nx === "r" ? "\n" : nx === "t" ? "\t" : nx;
      } else jsRep += c;
    }
    var count = 0,
      nlines = 0,
      last = -1,
      before = this.lines.slice();
    for (var r = r1; r <= r2; r++) {
      var l = this.lines[r],
        k = 0;
      re.lastIndex = 0;
      var m = l.match(new RegExp(re.source, re.flags.indexOf("i") >= 0 ? "gi" : "g"));
      if (!m) continue;
      k = re.global ? m.length : 1;
      count += k;
      nlines++;
      last = r;
      this.lines[r] = l.replace(re, jsRep);
    }
    this.search = { pat: pat, back: false };
    if (!count) {
      this.msg = "E486: Pattern not found: " + pat;
      this.done(":" + line + TT(" = substitute, but ") + pat + TT(" was not found"));
      return;
    }
    this.undos.push({ lines: before, r: this.r, c: this.c });
    this.redos = [];
    var flat = [];
    for (r = 0; r < this.lines.length; r++) flat = flat.concat(this.lines[r].split("\n"));
    this.lines = flat;
    this.r = last;
    this.c = this.firstNb(last);
    if (nlines > 2) this.msg = count + " substitution" + (count > 1 ? "s" : "") + " on " + nlines + " lines";
    var where = r1 === 0 && r2 === before.length - 1 && before.length > 1 ? TT("on every line") : r1 === r2 ? TT("on this line") : TT("on lines ") + (r1 + 1) + TT(" to ") + (r2 + 1);
    this.done(":" + line + TT(" = substitute ") + pat + TT(" with ") + (rep || TT("nothing")) + " " + where + (flags.indexOf("g") >= 0 ? TT(", every match") : TT(", first match per line")) + " (" + count + TT(" made)"));
  };
  // ---- the screen: draws a Vim into the terminal area and feeds it keys ----
  var VKEYS = { ArrowLeft: "Left", ArrowRight: "Right", ArrowUp: "Up", ArrowDown: "Down", Enter: "Enter", Backspace: "Backspace", Delete: "Delete", Home: "Home", End: "End", Escape: "Esc", Esc: "Esc" };
  function vimApp(ed) {
    var app = {},
      box,
      finish,
      api,
      inp,
      view,
      status,
      shown = "";
    function draw() {
      clear(view);
      var rows = Vim.ROWS;
      if (ed.r < ed.top) ed.top = ed.r;
      if (ed.r >= ed.top + rows) ed.top = ed.r - rows + 1;
      var vis = ed.mode === "visual" || ed.mode === "visual line",
        a = { r: ed.vr, c: ed.vc },
        b = { r: ed.r, c: ed.c };
      if (b.r < a.r || (b.r === a.r && b.c < a.c)) {
        var x = a;
        a = b;
        b = x;
      }
      var width = String(ed.lines.length).length;
      for (var i = 0; i < rows; i++) {
        var r = ed.top + i,
          d = htmlEl("div", { style: "white-space: pre-wrap; min-height: 1.35em;" }, view);
        if (r >= ed.lines.length) {
          htmlEl("span", { style: "opacity: 0.45;" }, d, "~");
          continue;
        }
        if (ed.number) htmlEl("span", { style: "opacity: 0.55;" }, d, pad(r + 1, Math.max(3, width)) + " ");
        var l = ed.lines[r],
          cur = r === ed.r && ed.mode !== "command" ? ed.c : -1,
          sel0 = -1,
          sel1 = -1;
        if (vis && r >= a.r && r <= b.r) {
          if (ed.mode === "visual line") {
            sel0 = 0;
            sel1 = l.length + 1;
          } else {
            sel0 = r === a.r ? a.c : 0;
            sel1 = r === b.r ? b.c + 1 : l.length + 1;
          }
        }
        // split the line into runs of plain / selected / cursor characters
        var run = "",
          runCls = null;
        for (var c = 0; c <= l.length; c++) {
          var ch = c < l.length ? l.charAt(c) : "";
          var cls = c === cur ? (ed.mode === "insert" ? "nbw-c1" : "nbw-c0") : c >= sel0 && c < sel1 ? "nbw-c3" : null;
          if (c === l.length && cls === null) break;
          if (c === l.length) ch = " ";
          if (cls !== runCls && run) {
            htmlEl("span", runCls ? { class: runCls } : {}, d, run);
            run = "";
          }
          runCls = cls;
          run += ch === "\t" ? "    " : ch;
        }
        if (run) htmlEl("span", runCls ? { class: runCls } : {}, d, run);
        if (!l.length && cur < 0 && sel0 < 0) d.appendChild(document.createTextNode(" "));
      }
      clear(status);
      var left = htmlEl("span", { style: "flex: 1 1 auto; white-space: pre;" }, status);
      if (ed.mode === "command") {
        left.textContent = ed.cmdKind + ed.cmdline;
        htmlEl("span", { class: "nbw-c0" }, left, " ");
      } else if (ed.msg) left.textContent = ed.msg;
      else if (ed.mode === "insert") left.textContent = "-- INSERT --";
      else if (ed.mode === "visual") left.textContent = "-- VISUAL --";
      else if (ed.mode === "visual line") left.textContent = "-- VISUAL LINE --";
      if (ed.mode === "insert" && ed.msg) left.textContent = "-- INSERT --";
      htmlEl("span", { style: "white-space: pre; opacity: 0.7;" }, status, (ed.pending.length ? ed.pending.join("") + "   " : "") + (ed.modified() ? "[+] " : "") + (ed.r + 1) + "," + (ed.c + 1));
    }
    function feed(keys) {
      for (var i = 0; i < keys.length && !ed.closed; i++) ed.key(keys[i]);
      if (ed.last !== shown || ed.lastSeq !== app.seq) {
        shown = ed.last;
        app.seq = ed.lastSeq;
        if (ed.last) api.say(ed.last);
      }
      if (ed.closed) {
        finish();
        return;
      }
      draw();
      api.changed();
    }
    app.feed = feed;
    app.ed = ed;
    app.mount = function (b, done, a) {
      box = b;
      finish = done;
      api = a;
      box.style.position = "relative";
      inp = htmlEl("input", {
        type: "text",
        autocomplete: "off",
        autocapitalize: "off",
        autocorrect: "off",
        spellcheck: "false",
        "aria-label": T("Vim editor: type vim keys here"),
        style: "position: absolute; left: 0; top: 0; width: 1px; height: 1px; opacity: 0; border: 0; padding: 0; margin: 0; font-size: 16px;",
      }, box);
      view = htmlEl("div", { style: "font-family: inherit;" }, box);
      status = htmlEl("div", { style: "display: flex; gap: 1em; font-weight: 600; min-height: 1.35em;" }, box);
      var pad_ = htmlEl("div", { class: "nbw-buttons", style: "margin-top: 0.3rem;" }, box);
      [
        ["Esc", ["Esc"]],
        [":", [":"]],
        ["←", ["Left"]],
        ["↓", ["Down"]],
        ["↑", ["Up"]],
        ["→", ["Right"]],
        ["i", ["i"]],
        ["dd", ["d", "d"]],
        ["u", ["u"]],
      ].forEach(function (bk) {
        var btn = H.button(pad_, bk[0], function (e) {
          if (e && e.stopPropagation) e.stopPropagation();
          feed(bk[1]);
          app.focus();
        });
        btn.setAttribute("aria-label", T("vim key ") + bk[0]);
      });
      inp.addEventListener("keydown", function (e) {
        var k = e.key,
          key = null;
        if (e.isComposing) return;
        if (e.ctrlKey && !e.altKey && !e.metaKey) {
          if (k === "r" || k === "R") key = "C-r";
          else if (k === "[" || k === "c" || k === "C") key = "Esc";
          else return;
        } else if (e.altKey || e.metaKey) return;
        else if (VKEYS[k]) key = VKEYS[k];
        else if (k === "Tab") {
          if (ed.mode !== "insert") return; // Tab still moves focus out of the editor
          key = "Tab";
        } else if (k && k.length === 1) key = k;
        else return;
        e.preventDefault();
        feed([key]);
      });
      // phone keyboards often send no usable key in keydown: take the typed text from the input event
      inp.addEventListener("input", function () {
        var v = inp.value;
        inp.value = "";
        if (v) feed(v.split(""));
      });
      ed.sync();
      draw();
      api.say(T("vim: Esc for normal mode, i to insert, :wq to save and quit, :q! to quit without saving."));
    };
    app.focus = function () {
      try {
        inp.focus();
      } catch (e) {}
    };
    return app;
  }
  function vimCmd(a, io) {
    var sh = io.sh,
      line = 0,
      files = [];
    a.forEach(function (x) {
      if (/^\+\d*$/.test(x)) line = x === "+" ? -1 : parseInt(x.slice(1), 10);
      else if (x.charAt(0) !== "-") files.push(x);
    });
    if (!io.tty || !sh.takeOver) {
      io.err("Vim: Warning: Output is not to a terminal" + T(" (this practice vim only runs on its own, not in a pipe)") + "\n");
      return 1;
    }
    if (!files.length) {
      io.err(T("vim: give a file name: vim FILE (this practice vim needs one)") + "\n");
      return 1;
    }
    var r = sh.lookup(files[0], true);
    if (r && r.node.type === "d") {
      io.err('"' + files[0] + '" is a directory\n');
      return 1;
    }
    var ed = new Vim(sh, sh.abs(files[0]), r ? r.node.content : "", !r);
    if (line) {
      ed.r = line < 0 ? ed.lines.length - 1 : Math.min(line, ed.lines.length) - 1;
      ed.c = ed.firstNb(ed.r);
    }
    sh.takeOver(vimApp(ed));
    return 0;
  }
  def("vim", "edit a text file (modes: Esc normal, i insert, : commands; :wq saves and quits, :q! quits without saving)", {}, vimCmd);
  def("vi", "edit a text file (here the same as vim)", {}, vimCmd);
  // ---------- the shell ----------
  function Shell(conf) {
    this.conf = conf || {};
    this.reset();
  }
  // Two simulated machines: the laptop and the GPU server gpu01, each with its own filesystem and tmux sessions.
  // A "context" is one running shell: {host, login (an ssh login), tmux (the tmux session it runs in), fg (its
  // foreground job), cwd, env, exported, aliases}. this.ctx is the current one; this.stack holds the shells below
  // it (the laptop shell under an ssh login, the login under a tmux client).
  function mkCtx(host, cwd, extra) {
    var env = { HOME: HOME, USER: "alice", LOGNAME: "alice", SHELL: "/bin/bash", PATH: "/home/alice/.local/bin:/usr/local/bin:/usr/bin:/bin", LANG: "C.UTF-8", TERM: "xterm-256color", HOSTNAME: host, PWD: cwd };
    var c = { host: host, cwd: cwd, env: env, exported: { HOME: 1, USER: 1, LOGNAME: 1, SHELL: 1, PATH: 1, LANG: 1, TERM: 1, HOSTNAME: 1, PWD: 1, OLDPWD: 1 }, aliases: { ll: "ls -alh", la: "ls -A", gpu: "nvidia-smi" }, fg: null, tmux: null, login: false };
    for (var k in extra || {}) c[k] = extra[k];
    return c;
  }
  Shell.prototype.reset = function () {
    this.host0 = this.conf.host === "laptop" ? "laptop" : "gpu01";
    var lap = this.host0 === "laptop";
    this.machines = {
      gpu01: { fs: buildFS(lap ? this.conf.remote_files : this.conf.files), tmux: {} },
      laptop: { fs: buildLaptopFS(lap ? this.conf.files : this.conf.remote_files), tmux: {} },
    };
    this.fs = this.machines[this.host0].fs;
    var start = this.conf.cwd ? normPath(this.conf.cwd, HOME) : HOME;
    var r = walk(this.fs, start, true);
    this.stack = [];
    this.jobs = [];
    this.forwards = [];
    this.nextPid = 52107;
    this.tmuxSeq = 0;
    this.pending = null;
    this.note = "";
    this.queue = [];
    this.deadScreens = [];
    this.enter(mkCtx(this.host0, r && r.node.type === "d" ? start : HOME));
    this.history = [];
    this.status = 0;
    this.ticks = 0;
    this.lastOutput = "";
    this.lastLine = "";
    this.clearScreen = false;
    this.app = null;
    this.vim = null; // the open editor's state, for task checks
    this.lastEx = "";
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
    if (this.pending) return this.pending.q;
    if (this.ctx.fg) return "";
    var c = this.cwd;
    if (c === HOME) c = "~";
    else if (c.indexOf(HOME + "/") === 0) c = "~" + c.slice(HOME.length);
    return "alice@" + this.host + ":" + c + "$ ";
  };
  // Save the current shell's state into its context object / make another context the current shell.
  Shell.prototype.stash = function () {
    var c = this.ctx;
    c.cwd = this.cwd;
    c.env = this.env;
    c.exported = this.exported;
    c.aliases = this.aliases;
  };
  Shell.prototype.enter = function (c) {
    this.ctx = c;
    this.host = c.host;
    this.fs = this.machines[c.host].fs;
    this.cwd = c.cwd;
    this.env = c.env;
    this.exported = c.exported;
    this.aliases = c.aliases;
  };
  // Every shell from the outermost to the current one.
  Shell.prototype.chain = function () {
    this.stash();
    return this.stack.concat([this.ctx]);
  };
  // Which screen the terminal shows: "main", or a tmux session's own screen.
  Shell.prototype.screenKey = function () {
    var L = this.stack.concat([this.ctx]);
    for (var i = 0; i < L.length; i++) if (L[i].tmux) return L[i].tmux.key;
    return "main";
  };
  Shell.prototype.tmuxNow = function () {
    var L = this.stack.concat([this.ctx]);
    for (var i = 0; i < L.length; i++) if (L[i].tmux) return L[i].tmux;
    return null;
  };
  // Throw away shells (an ssh logout, a killed tmux session): their foreground jobs and port forwards end.
  Shell.prototype.discard = function (ctxs) {
    var self = this;
    ctxs.forEach(function (c) {
      if (c.fg) {
        c.fg.alive = false;
        c.fg = null;
      }
    });
    this.jobs = this.jobs.filter(function (j) {
      return j.alive;
    });
    this.forwards = this.forwards.filter(function (f) {
      return ctxs.indexOf(f.ctx) < 0;
    });
    return self;
  };
  // Leave the current shell for the one below it.
  Shell.prototype.popTo = function (i) {
    var L = this.chain();
    this.discard(L.slice(i + 1));
    this.stack = L.slice(0, i);
    this.enter(L[i]);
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
  // Expand one word in bash's order: braces, then ~ and $VARS, then splitting the values of unquoted variables at
  // spaces, then globs against the filesystem. Returns a list of strings. In an assignment (NAME=word) bash skips
  // braces, splitting and globs.
  Shell.prototype.expand = function (word, assign) {
    var self = this;
    if (!assign) {
      var alts = braces(word);
      if (alts.length > 1)
        return alts.reduce(function (all, w) {
          return all.concat(self.expandOne(w, false));
        }, []);
    }
    return this.expandOne(word, assign);
  };
  Shell.prototype.expandOne = function (word, assign) {
    var self = this;
    var fields = [],
      cur = null;
    function add(s, pat, glob) {
      cur = cur || { str: "", pat: "", glob: false };
      cur.str += s;
      cur.pat += pat;
      if (glob) cur.glob = true;
    }
    pieces(word).forEach(function (p, idx) {
      var s = p.s;
      if (p.q === 0 && idx === 0) {
        if (s === "~" || s.indexOf("~/") === 0) s = HOME + s.slice(1);
        else if (assign)
          s = s.replace(/^(\w+=)~(?=\/|$)/, function (m, name) {
            return name + HOME;
          });
      }
      if (p.q !== 1)
        s = s.replace(/\$(\{(\w+)\}|(\w+)|\?)/g, function (m, a, b, c) {
          if (m === "$?") return String(self.status);
          var v = self.env[b || c];
          return v === undefined ? "" : v;
        });
      if (p.q !== 0 || assign) return add(s, s.replace(/[*?[\]]/g, "\\$&"), false);
      // typed spaces have already separated the words, so a space here comes from a variable's value
      s.split(/[ \t\n]+/).forEach(function (part, k) {
        if (k && cur) {
          fields.push(cur);
          cur = null;
        }
        if (part) add(part, part, /[*?[]/.test(part));
      });
    });
    if (cur) fields.push(cur);
    return fields.reduce(function (all, f) {
      var m = f.glob ? self.glob(f.pat) : [];
      return all.concat(m.length ? m : [f.str]);
    }, []);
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
    this.note = "";
    this.noteOnly = false;
    if (this.pending) {
      this.noteOnly = true;
      // the line answers a question a command asked (ssh's "continue connecting (yes/no)?")
      var pq = this.pending;
      this.pending = null;
      this.lastLine = line;
      var pio = { sh: this, stdin: null, tty: true, out: function (t) { show(t); }, err: function (t) { show(t, true); } };
      this.status = pq.fn(line.replace(/^\s+|\s+$/g, ""), pio) || 0;
      this.lastOutput = shown.map(function (s) { return s.text; }).join("");
      return { out: shown, code: this.status };
    }
    if (this.ctx.fg && /\S/.test(line) && !/^\s*(exit|logout|tmux\s+detach(-client)?)\s*$/.test(line)) {
      // a program runs in the foreground: what you type goes to it, not to the shell
      this.lastLine = line;
      this.noteOnly = true;
      this.lastOutput = "";
      this.note = this.ctx.fg.kind === "tunnel"
        ? T("ssh -N is holding this terminal open for the tunnel. Press Ctrl-C to close the tunnel and get the prompt back.")
        : T("train.py is running in the foreground, so what you type goes to it, not to the shell. Ctrl-C stops it") + (this.tmuxNow() ? T("; Ctrl-b then d detaches from tmux and leaves it running.") : T("; exit here simulates closing the laptop (the connection drops)."));
      return { out: [], code: this.status };
    }
    var full = recall(line, this.history);
    if (full.miss) {
      show("bash: " + full.miss + ": event not found\n", true);
      this.noteOnly = true;
      this.note = T("There is no such line in the history. Type history to see the lines with their numbers.");
      this.lastLine = line;
      this.lastOutput = shown[0].text;
      this.status = 1;
      return { out: shown, code: 1 };
    }
    if (full.line !== line) {
      line = full.line; // like bash, show the command that is about to run
      show(line + "\n");
    }
    if (/\S/.test(line)) {
      this.history.push(line);
      if (this.history.length > 500) this.history.shift();
    }
    this.lastLine = line;
    try {
      this.runLists(parse(tokenize(line)), show);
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
  Shell.prototype.runLists = function (lists, show) {
    var skip = false;
    for (var i = 0; i < lists.length; i++) {
      if (this.app) break; // a full-screen program now owns the terminal
      if (!skip) this.status = this.runPipeline(lists[i].cmds, show);
      var sep = lists[i].sep;
      skip = (sep === "&&" && this.status !== 0) || (sep === "||" && this.status === 0);
    }
  };
  // History expansion: !! is the last command, !$ its last word, !12 number 12 in history. Not inside single quotes.
  function recall(line, hist) {
    var out = "",
      quoted = false;
    for (var i = 0; i < line.length; i++) {
      var ch = line.charAt(i),
        m = line.slice(i).match(/^!(!|\$|\d+)/);
      if (ch === "'") quoted = !quoted;
      if (!m || quoted || line.charAt(i - 1) === "\\" || (line.charAt(i - 1) === "[" && line.indexOf("]", i) > 0)) {
        out += ch;
        continue;
      }
      var last = hist[hist.length - 1];
      var got = m[1] === "!" ? last : m[1] === "$" ? last && last.replace(/\s+$/, "").split(/\s+/).pop() : hist[+m[1] - 1];
      if (got === undefined) return { miss: m[0] };
      out += got;
      i += m[0].length - 1;
    }
    return { line: out };
  }
  Shell.prototype.runPipeline = function (cmds, show) {
    var self = this;
    var stdin = null;
    var code = 0;
    for (var i = 0; i < cmds.length; i++) {
      var c = cmds[i];
      var argv = [],
        lead = true; // NAME=word before the command, or after export, is an assignment
      c.argv.forEach(function (w) {
        var p0 = pieces(w)[0];
        var isAssign = !!p0 && p0.q === 0 && /^[A-Za-z_]\w*=/.test(p0.s);
        lead = lead && isAssign;
        argv = argv.concat(self.expand(w, lead || (isAssign && argv[0] === "export")));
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
      var only = argv.map(function (x) {
        return x.match(/^([A-Za-z_]\w*)=([\s\S]*)$/);
      });
      if (only.every(Boolean)) {
        // nothing but assignments: they set the shell's own variables
        for (var j = 0; j < only.length; j++) this.env[only[j][1]] = only[j][2];
        return 0;
      }
      // VAR=x cmd: cmd sees VAR in its environment; the shell's own variables are unchanged afterwards
      var oldEnv = this.env,
        oldExp = this.exported;
      this.env = {};
      this.exported = {};
      for (var k in oldEnv) this.env[k] = oldEnv[k];
      for (k in oldExp) this.exported[k] = oldExp[k];
      this.env[m[1]] = m[2];
      this.exported[m[1]] = 1;
      var ctx0 = this.ctx;
      try {
        return this.runCommand(argv.slice(1), io);
      } finally {
        if (this.ctx === ctx0) {
          this.env = oldEnv;
          this.exported = oldExp;
        }
      }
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
      if (REAL.indexOf(name) >= 0) return real(io, name);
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
          parts.push(name + T(": set a shell variable"));
          return;
        }
        var cm = COMMANDS[name];
        if (!cm) {
          parts.push(name + (REAL.indexOf(name) >= 0 ? ": " + T("try this one on a real machine") : T(": not a command this shell knows")));
          return;
        }
        var fl = [];
        function flag(k, phrase) {
          var t = phrase && k + " " + TT(phrase);
          if (t && fl.indexOf(t) < 0) fl.push(t);
          return !!t;
        }
        var opts = w.slice(1);
        if (name === "xargs" || name === "watch") {
          // the rest of the line belongs to the command they run
          for (var oi = 0; oi < opts.length && opts[oi].charAt(0) === "-"; oi++) if (/^-[nPILsd]$/.test(opts[oi])) oi++;
          opts = opts.slice(0, oi);
        }
        opts.forEach(function (a) {
          if (name === "echo" || a.charAt(0) !== "-") return;
          var key = a.split("=")[0];
          if (flag(key, cm.flags[key]) || a.charAt(1) === "-") return;
          // single letters, up to the value glued to one of them (-A1, -k2, -I{})
          for (var j = 1; j < a.length && /[A-Za-z0-9]/.test(a.charAt(j)); j++)
            if (!flag("-" + a.charAt(j), cm.flags[a.charAt(j)] || cm.flags["-" + a.charAt(j)]) && !/[A-Za-z]/.test(a.charAt(j))) break;
        });
        parts.push(w.join(" ") + ": " + T(cm.desc) + (fl.length ? " (" + fl.join(", ") + ")" : ""));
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
          var d = { ">": T("write output to ") + t + T(" (replacing it)"), ">>": T("append output to ") + t, "2>": t === "/dev/null" ? T("throw error messages away") : T("send errors to ") + t, "2>&1": T("send errors where the output goes"), "<": T("read input from ") + t, "&>": T("send output and errors to ") + t }[r.op];
          if (d) parts.push(r.op + (r.word ? " " + t : "") + ": " + d);
        });
      });
    });
    if (lists.length > 1 && line.indexOf("&&") >= 0) parts.push(T("&&: run the next command only if the previous one succeeded"));
    var s = parts.join("; ");
    if (line.indexOf("|") >= 0 && line.indexOf("||") < 0) s = T("Pipeline, each output feeds the next command. ") + s;
    if (this.note) s = this.noteOnly || !s ? this.note : s + ". " + this.note;
    return s;
  };

  // ----- ssh: keys, logging in from the laptop to gpu01, port forwards, copying files (all simulated) -----
  var B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  function fakeB64(seed, n) {
    var h = 7;
    for (var i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) % 2147483647;
    h = h || 1;
    var s = "";
    for (i = 0; i < n; i++) {
      h = (h * 48271) % 2147483647;
      s += B64.charAt(h % 64);
    }
    return s;
  }
  // the "randomart" picture ssh-keygen draws: a random walk over a 17x9 board
  function randomArt(seed, title) {
    var W = 17,
      Hh = 9,
      cnt = [],
      i;
    for (i = 0; i < W * Hh; i++) cnt.push(0);
    var x = 8,
      y = 4,
      bits = fakeB64(seed + "art", 32);
    for (i = 0; i < bits.length * 2; i++) {
      var v = B64.indexOf(bits.charAt(i >> 1));
      var d = i & 1 ? v & 3 : (v >> 2) & 3;
      x = Math.max(0, Math.min(W - 1, x + (d & 1 ? 1 : -1)));
      y = Math.max(0, Math.min(Hh - 1, y + (d & 2 ? 1 : -1)));
      cnt[y * W + x]++;
    }
    var sym = " .o+=*BOX@%&#/^";
    var out = "+" + title + "+\n";
    for (var r = 0; r < Hh; r++) {
      var row = "";
      for (var c = 0; c < W; c++) {
        var k = r * W + c;
        row += r === 4 && c === 8 ? "S" : r === y && c === x ? "E" : sym.charAt(Math.min(cnt[k], sym.length - 1));
      }
      out += "|" + row + "|\n";
    }
    return out + "+----[SHA256]-----+\n";
  }
  var GPU01_NAMES = { gpu01: 1, "gpu01.example.edu": 1, "10.0.0.5": 1 };
  var HOSTKEY = "AAAAC3NzaC1lZDI1NTE5AAAAIHq8w1Zr2b5nQ0k9pVtY3cUe7LxJm4sFhD6oRaGiN2Bw";
  var HOSTFP = "SHA256:p1F8sK3vQ9yXzR2mT6wLc0bN7dHjE4uA5gVoYiKqZxs";
  // Run fn with the current shell looking at another machine's filesystem (paths relative to its home).
  function onHost(sh, host, fn) {
    var fs0 = sh.fs,
      cwd0 = sh.cwd;
    sh.fs = sh.machines[host].fs;
    sh.cwd = HOME;
    try {
      return fn();
    } finally {
      sh.fs = fs0;
      sh.cwd = cwd0;
    }
  }
  function ensureSshDir(sh) {
    var r = walk(sh.fs, HOME + "/.ssh", true);
    if (!r) walk(sh.fs, HOME, true).node.kids[".ssh"] = mkNode("d", { mode: "rwx------", mtime: sh.now() });
  }
  function fileText(sh, p) {
    var r = walk(sh.fs, normPath(p, sh.cwd), true);
    return r && r.node.type === "f" ? r.node.content : null;
  }
  // ~/.ssh/config: the options for one host name (the first value of each option wins, as in ssh).
  function sshConfig(sh, name) {
    var t = fileText(sh, HOME + "/.ssh/config") || "";
    var on = true,
      o = {};
    t.split("\n").forEach(function (l) {
      var m = l.replace(/#.*/, "").match(/^\s*(\S+?)\s*(?:=|\s)\s*(.+?)\s*$/);
      if (!m) return;
      var key = m[1].toLowerCase();
      if (key === "host") {
        on = m[2].split(/\s+/).some(function (p) {
          return globRe(p).test(name);
        });
        return;
      }
      if (on && o[key] === undefined) o[key] = m[2];
    });
    return o;
  }
  // Work out where "ssh ARG" goes: user, real host name, which simulated machine, options from ~/.ssh/config.
  function sshTarget(sh, arg, opt) {
    var user = null,
      name = arg;
    var at = arg.lastIndexOf("@");
    if (at >= 0) {
      user = arg.slice(0, at);
      name = arg.slice(at + 1);
    }
    var cfg = sshConfig(sh, name);
    var real = cfg.hostname || name;
    return {
      name: name,
      host: real,
      user: (opt && opt.l) || user || cfg.user || "alice",
      jump: (opt && opt.J) || cfg.proxyjump || null,
      identity: (opt && opt.i) || cfg.identityfile || null,
      forward: cfg.localforward || null,
      machine: GPU01_NAMES[real.toLowerCase()] ? "gpu01" : real.toLowerCase() === "gateway.example.edu" ? "gateway" : null,
    };
  }
  function pubKeyOf(sh, priv) {
    var t = fileText(sh, priv + ".pub");
    return t ? t.split(/\s+/).slice(0, 2).join(" ") : null;
  }
  // Connect to t (from sshTarget): host-key question, then key login unless how === "password".
  // Calls then(io) once connected; returns an exit code (or 0 while waiting for the yes/no answer).
  function sshConnect(sh, io, t, prog, how, then) {
    if (sh.host !== "laptop") {
      if (t.machine === "gpu01") {
        io.err(T("(practice shell: you are already on gpu01. The ssh exercises start on the laptop; exit goes back to it.)") + "\n");
        return 255;
      }
      io.err("ssh: Could not resolve hostname " + t.host + ": Name or service not known\n");
      return 255;
    }
    if (t.jump && !GPU01_NAMES[t.jump.replace(/^.*@/, "")] && t.jump.replace(/^.*@/, "") !== "gateway.example.edu" && !sshConfig(sh, t.jump.replace(/^.*@/, "")).hostname) {
      io.err("ssh: Could not resolve hostname " + t.jump.replace(/^.*@/, "") + ": Name or service not known\nConnection closed by UNKNOWN port 65535\n");
      return 255;
    }
    if (!t.machine) {
      io.err("ssh: Could not resolve hostname " + t.host + ": Name or service not known\n");
      return 255;
    }
    if (t.machine === "gateway") {
      io.err(T("(practice shell: gateway.example.edu is only simulated as a jump host, as in ProxyJump gateway.example.edu. Connect to gpu01.)") + "\n");
      return 255;
    }
    function auth(io2) {
      if (t.user !== "alice") {
        io2.err(t.user + "@" + t.host + ": Permission denied (publickey,password).\n");
        sh.note = T("There is no account ") + t.user + T(" on gpu01 in this practice; your user name there is alice.");
        return 255;
      }
      if (how !== "password") {
        var ids = t.identity ? [t.identity.replace(/^~(?=\/)/, HOME)] : [HOME + "/.ssh/id_ed25519", HOME + "/.ssh/id_rsa"];
        var ak = onHost(sh, "gpu01", function () {
          return fileText(sh, HOME + "/.ssh/authorized_keys") || "";
        });
        var ok = false;
        ids.forEach(function (p) {
          var r = walk(sh.fs, normPath(p, sh.cwd), true);
          if (ok || !r || r.node.type !== "f") return;
          if (/^r[w-]-------$/.test(r.node.mode) === false) {
            var oct = r.node.mode.replace(/(...)/g, function (m3) {
              return String((m3.charAt(0) !== "-" ? 4 : 0) + (m3.charAt(1) !== "-" ? 2 : 0) + (m3.charAt(2) !== "-" ? 1 : 0));
            });
            io2.err("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n@         WARNING: UNPROTECTED PRIVATE KEY FILE!          @\n@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\nPermissions 0" + oct + " for '" + p + "' are too open.\nIt is required that your private key files are NOT accessible by others.\nThis private key will be ignored.\nLoad key \"" + p + "\": bad permissions\n");
            return;
          }
          var pub = pubKeyOf(sh, p);
          if (pub && ak.indexOf(pub) >= 0) ok = true;
        });
        if (!ok) {
          io2.err(t.user + "@" + t.host + "'s password: \n" + t.user + "@" + t.host + ": Permission denied (publickey,password).\n" + (prog === "scp" ? "scp: Connection closed\n" : prog === "rsync" ? "rsync: connection unexpectedly closed (0 bytes received so far) [sender]\nrsync error: unexplained error (code 255) at io.c(231) [sender=3.2.7]\n" : ""));
          sh.note = T("gpu01 does not have your public key yet, so ssh fell back to a password. Password login is not simulated in this practice shell: make a key with ssh-keygen and install it with ssh-copy-id alice@gpu01.");
          return 255;
        }
      }
      return then(io2);
    }
    var kh = fileText(sh, HOME + "/.ssh/known_hosts") || "";
    var known = kh.split("\n").some(function (l) {
      return l.split(/\s+/)[0].split(",").indexOf(t.host) >= 0;
    });
    if (known) return auth(io);
    io.out("The authenticity of host '" + t.host + " (10.0.0.5)' can't be established.\nED25519 key fingerprint is " + HOSTFP + ".\nThis key is not known by any other names.\n");
    function ask(q) {
      sh.pending = {
        q: q,
        fn: function (ans, io2) {
          if (ans === "yes" || ans === HOSTFP) {
            ensureSshDir(sh);
            sh.writeFile(HOME + "/.ssh/known_hosts", t.host + " ssh-ed25519 " + HOSTKEY + "\n", true);
            io2.err("Warning: Permanently added '" + t.host + "' (ED25519) to the list of known hosts.\n");
            sh.note = T("You accepted gpu01's host key; it is now in ~/.ssh/known_hosts, so ssh will not ask again (and would warn loudly if the key ever changed).");
            return auth(io2);
          }
          if (ans === "no") {
            io2.err("Host key verification failed.\n");
            return 255;
          }
          ask("Please type 'yes', 'no' or the fingerprint: ");
          return 0;
        },
      };
    }
    ask("Are you sure you want to continue connecting (yes/no/[fingerprint])? ");
    sh.note = T("ssh has never seen gpu01 before and asks you to confirm its host key. Type yes and press Enter.");
    return 0;
  }

  def("ssh-keygen", "make a key pair for ssh: a private key that stays on this machine and a .pub public key", { t: "key type (ed25519 is the modern default)", C: "a comment, usually you@machine", f: "where to save the key", N: "the passphrase (empty: none)", R: "forget this machine's host key (its line in known_hosts)" }, function (a, io) {
    var sh = io.sh;
    var other = a.join(" ").match(/(?:^|\s)(-[lpFHEB]f?)(?=\s|$)/);
    if (other) return real(io, "ssh-keygen " + other[1]);
    var g = getopts(a, { arg: "tCfNbR", bool: "qy" }, "ssh-keygen");
    if (g.bad) return io.err(g.bad + "\nusage: ssh-keygen [-q] [-t ed25519 | rsa] [-C comment] [-f output_keyfile] [-N new_passphrase]\n"), 1;
    if (g.o.R !== undefined) {
      var khf = HOME + "/.ssh/known_hosts",
        old = fileText(sh, khf);
      if (old === null) return io.err("Cannot stat " + khf + ": No such file or directory\n"), 255;
      var kept = lines(old).filter(function (l, i) {
        if (l.split(" ")[0].split(",").indexOf(g.o.R) < 0) return true;
        io.out("# Host " + g.o.R + " found: line " + (i + 1) + "\n");
        return false;
      });
      if (kept.length === lines(old).length) {
        io.err("Host " + g.o.R + " not found in " + khf + "\n");
        sh.note = T("known_hosts lists machines by their address (the HostName), not by a nickname from ~/.ssh/config. cat ~/.ssh/known_hosts shows the names.");
        return 0;
      }
      sh.writeFile(khf + ".old", old, false);
      sh.writeFile(khf, kept.length ? kept.join("\n") + "\n" : "", false);
      io.out(khf + " updated.\nOriginal contents retained as " + khf + ".old\n");
      sh.note = T("The next ssh asks about the host key again. Do this only after the admin confirms that the key really changed.");
      return 0;
    }
    var type = (g.o.t || "ed25519").toLowerCase();
    if (type !== "ed25519" && type !== "rsa") return io.err("unknown key type " + type + "\n"), 1;
    var file = g.o.f ? normPath(g.o.f, sh.cwd) : HOME + "/.ssh/id_" + type;
    var comment = g.o.C !== undefined ? g.o.C : "alice@" + sh.host;
    if (!g.o.q) io.out("Generating public/private " + type + " key pair.\n");
    if (!g.o.f && !g.o.q) io.out("Enter file in which to save the key (" + file + "): \n");
    if (walk(sh.fs, file, true)) {
      io.out(file + " already exists.\nOverwrite (y/n)? n\n");
      sh.note = T("A key is already there; ssh-keygen will not replace it unless you say y. Overwriting a key locks you out of every machine that only knows the old one.");
      return 1;
    }
    if (!g.o.f) ensureSshDir(sh);
    sh.keySeq = (sh.keySeq || 0) + 1;
    var seed = sh.host + type + sh.keySeq + comment;
    var pub = type === "ed25519" ? "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI" + fakeB64(seed, 43) : "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABgQ" + fakeB64(seed, 520);
    var priv = "-----BEGIN OPENSSH PRIVATE KEY-----\n" + fakeB64(seed + "p1", 70) + "\n" + fakeB64(seed + "p2", 70) + "\n" + fakeB64(seed + "p3", 70) + "\n" + fakeB64(seed + "p4", 36) + "\n-----END OPENSSH PRIVATE KEY-----\n";
    var e = sh.writeFile(file, priv, false) || sh.writeFile(file + ".pub", pub + " " + comment + "\n", false);
    if (e) return io.err("Saving key \"" + file + "\" failed: " + e.replace(/^.*: /, "") + "\n"), 1;
    walk(sh.fs, file, true).node.mode = "rw-------";
    if (!g.o.q) {
      if (g.o.N === undefined) io.out("Enter passphrase (empty for no passphrase): \nEnter same passphrase again: \n");
      io.out("Your identification has been saved in " + file + "\nYour public key has been saved in " + file + ".pub\nThe key fingerprint is:\nSHA256:" + fakeB64(seed + "fp", 43) + " " + comment + "\nThe key's randomart image is:\n" + randomArt(seed, type === "ed25519" ? "--[ED25519 256]--" : "---[RSA 3072]----"));
    }
    sh.note = T("Two files: ") + file + T(" (private, mode 600, never leaves this machine) and ") + file + T(".pub (public, safe to copy anywhere). In this practice the passphrase questions are answered with Enter (no passphrase).");
  });
  def("ssh-copy-id", "install your public key on a server, so ssh logs in with the key instead of a password", { i: "which public key file" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { arg: "ipo", bool: "fn" }, "ssh-copy-id");
    if (g.bad || g.rest.length !== 1) return io.err((g.bad ? g.bad + "\n" : "") + "Usage: /usr/bin/ssh-copy-id [-f] [-n] [-i [identity_file]] [-p port] [user@]hostname\n"), 1;
    var cand = g.o.i ? [g.o.i.replace(/\.pub$/, "")] : [HOME + "/.ssh/id_ed25519", HOME + "/.ssh/id_rsa"];
    var key = null,
      src = null;
    cand.forEach(function (p) {
      var k = !key && pubKeyOf(sh, p);
      if (k) {
        key = k;
        src = normPath(p, sh.cwd) + ".pub";
      }
    });
    if (!key) {
      io.err("/usr/bin/ssh-copy-id: ERROR: No identities found\n");
      sh.note = T("There is no public key to copy yet. Make one first with ssh-keygen -t ed25519.");
      return 1;
    }
    var t = sshTarget(sh, g.rest[0]);
    io.err("/usr/bin/ssh-copy-id: INFO: Source of key(s) to be installed: \"" + src + "\"\n");
    return sshConnect(sh, io, t, "ssh-copy-id", "password", function (io2) {
      io2.err("/usr/bin/ssh-copy-id: INFO: attempting to log in with the new key(s), to filter out any that are already installed\n");
      var line = fileText(sh, src) || key + "\n";
      var done = onHost(sh, "gpu01", function () {
        ensureSshDir(sh);
        var ak = fileText(sh, HOME + "/.ssh/authorized_keys");
        if (ak !== null && ak.indexOf(key) >= 0) return false;
        sh.writeFile(HOME + "/.ssh/authorized_keys", line, true);
        walk(sh.fs, HOME + "/.ssh/authorized_keys", true).node.mode = "rw-------";
        return true;
      });
      if (!done) {
        io2.err("\n/usr/bin/ssh-copy-id: WARNING: All keys were skipped because they already exist on the remote system.\n\t\t(if you think this is a mistake, you may want to use -f option)\n\n");
        return 0;
      }
      io2.err("/usr/bin/ssh-copy-id: INFO: 1 key(s) remain to be installed -- if you are prompted now it is to install the new keys\n");
      io2.out(t.user + "@" + t.host + "'s password: \n\nNumber of key(s) added: 1\n\nNow try logging into the machine, with:   \"ssh '" + t.user + "@" + t.host + "'\"\nand check to make sure that only the key(s) you wanted were added.\n\n");
      sh.note = T("ssh-copy-id logged in once with your password (simulated here: no password is typed or stored) and appended your public key to ~/.ssh/authorized_keys on gpu01. From now on ssh uses the key.");
      return 0;
    });
  });
  // -L specs: "8888:localhost:8888" (or the "8888 localhost:8888" of a LocalForward line)
  function parseFwd(spec) {
    var m = String(spec).match(/^(?:(localhost|127\.0\.0\.1|\*):)?(\d+)[:\s]+([\w.-]+):(\d+)$/);
    return m ? { spec: spec, lport: m[2], rhost: m[3], rport: m[4] } : null;
  }
  function fwdLine(f, host) {
    var to = f.rhost === "localhost" || f.rhost === "127.0.0.1" ? host + ":" + f.rport : f.rhost + ":" + f.rport + " (via " + host + ")";
    return "Forwarding localhost:" + f.lport + " -> " + to + "\n";
  }
  def("ssh", "log in to another machine over the network (here: from the laptop to gpu01); exit comes back", { L: "forward a port: -L 8888:localhost:8888 makes port 8888 on the server reachable as localhost:8888 here", N: "no remote shell: only keep the port forward open (Ctrl-C closes it)", J: "jump through another host first (ProxyJump)", i: "use this private key", p: "port (default 22)", l: "user name on the server" }, function (a, io) {
    var sh = io.sh;
    var o = { L: [] },
      rest = [];
    for (var i = 0; i < a.length; i++) {
      var x = a[i];
      if (rest.length || x.charAt(0) !== "-" || x === "-") {
        rest.push(x);
        continue;
      }
      for (var j = 1; j < x.length; j++) {
        var ch = x.charAt(j);
        if ("LJiplopFRDWw".indexOf(ch) >= 0) {
          var v = x.slice(j + 1) || a[++i];
          if (v === undefined) return io.err("ssh: option requires an argument -- " + ch + "\n"), 255;
          if (ch === "L") o.L.push(v);
          else o[ch] = v;
          break;
        } else if ("NtTvACXYqf46gknsx".indexOf(ch) >= 0) o[ch] = true;
        else return io.err("ssh: illegal option -- " + ch + "\nusage: ssh [-46AaCfGgKkMNnqsTtVvXxYy] [-i identity_file] [-J destination] [-L address] [-l login_name] [-p port] destination [command [argument ...]]\n"), 255;
      }
    }
    if (!rest.length) return io.err("usage: ssh [-46AaCfGgKkMNnqsTtVvXxYy] [-i identity_file] [-J destination] [-L address] [-l login_name] [-p port] destination [command [argument ...]]\n"), 255;
    var t = sshTarget(sh, rest[0], o);
    var specs = o.L.slice();
    if (t.forward) specs.push(t.forward);
    var fw = [];
    for (i = 0; i < specs.length; i++) {
      var f = parseFwd(specs[i]);
      if (!f) return io.err("Bad local forwarding specification '" + specs[i] + "'\n"), 255;
      fw.push(f);
    }
    var cmd = rest.slice(1).join(" ");
    return sshConnect(sh, io, t, "ssh", "key", function (io2) {
      var via = t.jump ? T(" (through ") + t.jump + T(", the ProxyJump hop)") : "";
      if (cmd) {
        if (/^\s*(tmux|vim?|top|nvtop|watch)\b/.test(cmd) && !o.t) {
          io2.err(/^\s*tmux/.test(cmd) ? "open terminal failed: not a terminal\n" : "Pseudo-terminal will not be allocated because stdin is not a terminal.\n");
          sh.note = T("A command given to ssh runs without a terminal. Full-screen programs need one: add -t (ssh -t gpu01 tmux attach) or log in first.");
          return 1;
        }
        // run one command on gpu01 and come straight back
        var below = sh.chain();
        var c = mkCtx("gpu01", HOME, { login: true });
        sh.stack = below;
        sh.enter(c);
        var code = 0;
        try {
          parse(tokenize(cmd)).forEach(function (l) {
            code = sh.runPipeline(l.cmds, function (txt, err) {
              if (txt) (err ? io2.err : io2.out)(txt);
            });
          });
        } finally {
          sh.popTo(below.length - 1);
        }
        sh.note = T("ssh ran ") + cmd + T(" on gpu01") + via + T(" and printed its output here; you stayed on the laptop.");
        return code;
      }
      if (o.N) {
        var job = { kind: "tunnel", alive: true, ctx: sh.ctx, screen: sh.screenKey() };
        sh.ctx.fg = job;
        fw.forEach(function (f2) {
          sh.forwards.push({ lport: f2.lport, rport: f2.rport, rhost: f2.rhost, host: t.host, ctx: sh.ctx, job: job });
          io2.out(fwdLine(f2, t.host));
        });
        sh.note = T("ssh -N opens no shell on gpu01: it only holds the tunnel") + via + T(". While it runs, http://localhost:") + (fw[0] ? fw[0].lport : "PORT") + T(" in the laptop's browser reaches gpu01. Ctrl-C closes it.");
        return 0;
      }
      var last = sh.lastLogin || "Sun Dec  6 09:12:44 2026";
      var d = new Date(sh.now());
      sh.lastLogin = DAYS[d.getUTCDay()] + " " + MONTHS[d.getUTCMonth()] + " " + pad(d.getUTCDate(), 2) + " " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()) + " 2026";
      io2.out("Welcome to Ubuntu 22.04.4 LTS (GNU/Linux 5.15.0-91-generic x86_64)\n\nLast login: " + last + " from 10.0.0.15\n");
      var nc = mkCtx("gpu01", HOME, { login: true, from: t.host });
      sh.stack = sh.chain();
      sh.enter(nc);
      fw.forEach(function (f2) {
        sh.forwards.push({ lport: f2.lport, rport: f2.rport, rhost: f2.rhost, host: t.host, ctx: nc });
        io2.out(fwdLine(f2, t.host));
      });
      sh.note = T("You are now logged in to gpu01") + via + T(": the prompt says alice@gpu01 and commands run there, on its files. exit (or Ctrl-D) goes back to the laptop.") + (fw.length ? T(" The port forward lasts as long as this login: open http://localhost:") + fw[0].lport + T(" in the laptop's browser.") : "");
      return 0;
    });
  });
  function exitCmd(a, io) {
    var sh = io.sh,
      c = sh.ctx;
    if (c.fg && c.fg.kind === "train") {
      sh.note = c.tmux ? T("train.py is running in the foreground, so exit goes to it, not to the shell. Ctrl-C stops it; Ctrl-b then d detaches and leaves it running.") : "";
      if (c.tmux) return 0;
    }
    if (c.tmux) {
      sh.tmuxClose(c.tmux, io);
      sh.note = T("exit closed the only shell in the tmux session, so the session ended. To leave it running instead, detach with Ctrl-b then d.");
      return 0;
    }
    if (c.login) {
      var killed = c.fg && c.fg.kind === "train";
      sh.popTo(sh.stack.length - 1);
      io.out("logout\nConnection to " + (c.from || "gpu01") + " closed.\n");
      sh.note = killed
        ? T("The ssh connection closed while train.py ran in that login shell, so it got the hangup signal and died with it. Log in again: it is gone. Long jobs belong inside tmux.")
        : T("Back on the laptop: the prompt says alice@laptop again.");
      return 0;
    }
    io.out("logout\n" + T("(This practice terminal stays open. Press Reset to start over.)") + "\n");
  }
  def("exit", "leave the current shell: ends an ssh login (back to the laptop) or a tmux session", {}, exitCmd);
  def("logout", "leave a login shell, like exit", {}, exitCmd);

  // Copy between the two machines' filesystems (or within one). mode "scp" or "rsync".
  // Returns {err} or {items: [[path, size, isDir]], total}.
  function xfer(sh, sHost, sPath, dHost, dPath, rec, mode) {
    function absOn(host, p) {
      return host === sh.host ? normPath(p, sh.cwd) : normPath(p === "" ? "." : p, HOME);
    }
    var sfs = sh.machines[sHost].fs,
      dfs = sh.machines[dHost].fs;
    var sa = absOn(sHost, sPath),
      r = walk(sfs, sa, true);
    if (!r) return { err: (mode === "rsync" ? "link_stat \"" + sa + "\" failed" : sPath) + ": No such file or directory" };
    var node = r.node;
    if (node.type === "d" && !rec) return { skip: true, err: mode === "rsync" ? "skipping directory " + basename(sa) : sPath + ": not a regular file" };
    var contents = mode === "rsync" && node.type === "d" && /\/$/.test(sPath);
    var da = absOn(dHost, dPath),
      d = walk(dfs, da, true);
    var now = sh.now();
    if (!d && node.type === "d" && mode === "rsync") {
      var pp = walk(dfs, dirname(da), true);
      if (pp && pp.node.type === "d" && canWrite(pp.node)) {
        pp.node.kids[basename(da)] = mkNode("d", { mtime: now });
        d = walk(dfs, da, true);
      }
    }
    var parent, name;
    if (d && d.node.type === "d") {
      parent = d.node;
      name = basename(sa);
    } else {
      var p = walk(dfs, dirname(da), true);
      if (!p || p.node.type !== "d") return { err: (mode === "rsync" ? "mkdir \"" + da + "\" failed" : dPath) + ": No such file or directory", dst: true };
      parent = p.node;
      name = basename(da);
    }
    if (!canWrite(parent)) return { err: dPath + ": Permission denied", dst: true };
    var items = [],
      total = 0;
    function list(n, path) {
      if (n.type === "d") {
        items.push([path + "/", 0, true]);
        Object.keys(n.kids)
          .sort()
          .forEach(function (k) {
            list(n.kids[k], path + "/" + k);
          });
      } else {
        items.push([path, nodeSize(n), false]);
        total += nodeSize(n);
      }
    }
    if (contents) {
      items.push(["./", 0, true]);
      Object.keys(node.kids)
        .sort()
        .forEach(function (k) {
          parent.kids[k] = copyNode(node.kids[k], now);
          list(node.kids[k], k);
        });
    } else {
      parent.kids[name] = copyNode(node, now);
      list(node, name);
    }
    return { items: items, total: total };
  }
  function remoteArg(s) {
    var m = s.match(/^(?:([^@\/:]+)@)?([^\/:]+):(.*)$/);
    return m ? { who: (m[1] ? m[1] + "@" : "") + m[2], path: m[3] } : null;
  }
  function commas(n) {
    return String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }
  // shared by scp and rsync: work out the remote side, connect, then copy each source
  function copyCmd(io, prog, srcs, dst, rec, opt, report) {
    var sh = io.sh;
    var rd = remoteArg(dst),
      rs = srcs.map(remoteArg);
    var remote = rd || rs.filter(Boolean)[0];
    if (rd && rs.some(Boolean)) return io.err(prog === "rsync" ? "The source and destination cannot both be remote.\nrsync error: syntax or usage error (code 1) at main.c(1428) [Receiver=3.2.7]\n" : T("(practice shell: copying between two remote hosts is not simulated)") + "\n"), 1;
    function run(io2) {
      var code = 0,
        all = [];
      srcs.forEach(function (s, i) {
        var other = remote ? "gpu01" : sh.host;
        var res = rd ? xfer(sh, sh.host, s, other, rd.path, rec, prog) : rs[i] ? xfer(sh, other, rs[i].path, sh.host, dst, rec, prog) : xfer(sh, sh.host, s, sh.host, dst, rec, prog);
        if (res.err) {
          if (res.skip && prog === "rsync") io2.out(res.err + "\n");
          else {
            io2.err(prog + ": " + res.err + "\n");
            code = prog === "rsync" ? 23 : 1;
          }
          return;
        }
        all.push(res);
      });
      report(io2, all, !rd && rs.some(Boolean));
      if (code === 23) io2.err("rsync error: some files/attrs were not transferred (see previous errors) (code 23) at main.c(1338) [sender=3.2.7]\n");
      return code;
    }
    if (!remote) return run(io);
    var t = sshTarget(sh, remote.who, opt);
    return sshConnect(sh, io, t, prog, "key", function (io2) {
      var c = run(io2);
      sh.note = (rd ? T("Copied from this machine to gpu01") : T("Copied from gpu01 to this machine")) + T(" over ssh (same keys, same ~/.ssh/config names). A path after the colon is relative to your home directory on gpu01.");
      return c;
    });
  }
  def("scp", "copy files to or from another machine over ssh: scp FILE gpu01:DIR/ or scp gpu01:FILE .", { r: "copy directories, recursively", P: "port" }, function (a, io) {
    var g = getopts(a, { bool: "rpqCv346", arg: "PiFoJ" }, "scp");
    if (g.bad || g.rest.length < 2) return io.err((g.bad ? g.bad + "\n" : "") + "usage: scp [-346ABCOpqRrsTv] [-F ssh_config] [-i identity_file] [-J destination] [-P port] source ... target\n"), 1;
    return copyCmd(io, "scp", g.rest.slice(0, -1), g.rest[g.rest.length - 1], !!g.o.r, { i: g.o.i, J: g.o.J }, function (io2, all) {
      if (g.o.q) return;
      all.forEach(function (res) {
        res.items.forEach(function (it) {
          if (it[2]) return;
          var n = it[1];
          var sz = n < 10000 ? String(n) : n < 10485760 ? Math.round(n / 1024) + "KB" : Math.round(n / 1048576) + "MB";
          var sec = Math.round(n / 117000000);
          io2.out(pad(basename(it[0]), 46, true) + " 100% " + pad(sz, 5) + " " + pad(n < 1000000 ? (n / 307).toFixed(1) + "KB/s" : "111.6MB/s", 10) + "   " + two(Math.floor(sec / 60)) + ":" + two(sec % 60) + "    \n");
        });
      });
    });
  });
  def("rsync", "copy or update files, locally or over ssh; only sends what changed (rsync -avP SRC gpu01:DST)", { a: "archive: recursive, keep times and permissions", v: "verbose: list each file", P: "show progress and keep partial files", z: "compress on the way", r: "recursive", n: "dry run: only show what would be copied", "--delete": "delete files at the destination that the source no longer has" }, function (a, io) {
    var g = getopts(a, { bool: "avPzrhnuc", arg: "e" }, "rsync");
    if (g.bad || g.rest.length < 2) return io.err((g.bad ? g.bad + "\n" : "") + "rsync error: syntax or usage error (code 1) at main.c(1554) [client=3.2.7]\nusage: rsync [OPTION]... SRC [SRC]... [USER@]HOST:DEST\n"), 1;
    var v = g.o.v,
      prog = g.o.P || g.o["--progress"];
    if (g.o.n) {
      io.out(T("(practice shell: --dry-run lists nothing here; run without -n to copy)") + "\n");
      return 0;
    }
    return copyCmd(io, "rsync", g.rest.slice(0, -1), g.rest[g.rest.length - 1], !!(g.o.a || g.o.r), {}, function (io2, all, pulling) {
      var n = 0,
        tot = 0,
        files = 0;
      all.forEach(function (res) {
        n += res.items.length;
        tot += res.total;
      });
      if (v) io2.out((pulling ? "receiving" : "sending") + " incremental file list\n");
      var left = n;
      all.forEach(function (res) {
        res.items.forEach(function (it) {
          left--;
          if (v || prog) io2.out(it[0] + "\n");
          if (prog && !it[2]) {
            files++;
            io2.out(pad(commas(it[1]), 14) + " 100%" + pad(it[1] < 1000000 ? (it[1] / 1024 / 0.01).toFixed(2) + "kB/s" : "111.62MB/s", 14) + "    0:00:" + two(Math.round(it[1] / 117000000)) + " (xfr#" + files + ", to-chk=" + left + "/" + n + ")\n");
          }
        });
      });
      if (v) {
        var sent = tot + 60 * n + 120;
        io2.out("\nsent " + commas(pulling ? 46 * n + 30 : sent) + " bytes  received " + commas(pulling ? sent : 46 * n + 30) + " bytes  " + commas(((sent + 46 * n) / 0.5).toFixed(2)) + " bytes/sec\ntotal size is " + commas(tot) + "  speedup is " + (tot / (sent + 46 * n + 30)).toFixed(2) + "\n");
      }
    });
  });
  def("chmod", "change a file's permissions, e.g. chmod 600 FILE (owner read/write only) or chmod u+x FILE", { R: "also everything inside a directory" }, function (a, io) {
    var sh = io.sh;
    var g = getopts(a, { bool: "Rv" }, "chmod");
    if (g.bad) return io.err(g.bad + "\n"), 1;
    if (g.rest.length < 2) return io.err("chmod: missing operand\nTry 'chmod --help' for more information.\n"), 1;
    var spec = g.rest[0],
      code = 0;
    function apply(n) {
      var m = n.mode.split("");
      if (/^[0-7]{3,4}$/.test(spec)) {
        var d = spec.slice(-3);
        m = [];
        for (var i = 0; i < 3; i++) {
          var v = parseInt(d.charAt(i), 10);
          m.push(v & 4 ? "r" : "-", v & 2 ? "w" : "-", v & 1 ? "x" : "-");
        }
      } else {
        var ok = spec.split(",").every(function (part) {
          var mm = part.match(/^([ugoa]*)([-+=])([rwx]*)$/);
          if (!mm) return false;
          var who = mm[1] === "" || mm[1].indexOf("a") >= 0 ? "ugo" : mm[1];
          who.split("").forEach(function (w) {
            var base = { u: 0, g: 3, o: 6 }[w];
            "rwx".split("").forEach(function (p, j) {
              var has = mm[3].indexOf(p) >= 0;
              if (mm[2] === "=") m[base + j] = has ? p : "-";
              else if (has) m[base + j] = mm[2] === "+" ? p : "-";
            });
          });
          return true;
        });
        if (!ok) return false;
      }
      n.mode = m.join("");
      if (g.o.R && n.type === "d") for (var k in n.kids) apply(n.kids[k]);
      return true;
    }
    g.rest.slice(1).forEach(function (p) {
      var r = sh.lookup(p, true);
      if (!r) {
        io.err("chmod: cannot access '" + p + "': No such file or directory\n");
        code = 1;
      } else if (r.node.owner !== "alice") {
        io.err("chmod: changing permissions of '" + p + "': Operation not permitted\n");
        code = 1;
      } else if (!apply(r.node)) {
        io.err("chmod: invalid mode: '" + spec + "'\nTry 'chmod --help' for more information.\n");
        code = 1;
      }
    });
    return code;
  });

  // ----- tmux and long-running jobs -----
  // A tmux session keeps its shells (contexts) and its own screen. Detaching stores the shells in the session;
  // attaching puts them back on top of the current shell. Jobs (python train.py) belong to the shell that
  // started them: when an ssh login ends, its jobs die; jobs inside tmux survive because tmux keeps the shell.
  function fmtDate(ms) {
    var d = new Date(ms);
    return DAYS[d.getUTCDay()] + " " + MONTHS[d.getUTCMonth()] + " " + pad(d.getUTCDate(), 2) + " " + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + ":" + two(d.getUTCSeconds()) + " " + d.getUTCFullYear();
  }
  // queue text for a screen ("main" or a tmux session's); the widget shows it on that screen
  Shell.prototype.emit = function (screen, text) {
    this.queue.push({ screen: screen, text: text });
  };
  Shell.prototype.tmuxIndex = function (L, sess) {
    for (var i = 0; i < L.length; i++) if (L[i].tmux === sess) return i;
    return -1;
  };
  Shell.prototype.tmuxDetach = function () {
    var sess = this.tmuxNow();
    if (!sess) return null;
    var L = this.chain();
    var i = this.tmuxIndex(L, sess);
    sess.ctxs = L.slice(i);
    sess.attached = false;
    sess.used = this.ticks;
    this.stack = L.slice(0, i - 1);
    this.enter(L[i - 1]);
    return sess;
  };
  Shell.prototype.tmuxAttach = function (sess) {
    var L = this.chain();
    var cs = sess.ctxs;
    this.stack = L.concat(cs.slice(0, -1));
    this.enter(cs[cs.length - 1]);
    sess.ctxs = null;
    sess.attached = true;
    sess.used = this.ticks;
    // time passed while you were away: running jobs have moved on
    this.tick(sess.key);
  };
  Shell.prototype.tmuxClose = function (sess, io) {
    if (sess.attached) {
      var L = this.chain();
      this.popTo(this.tmuxIndex(L, sess) - 1);
      if (io) io.out("[exited]\n");
    } else this.discard(sess.ctxs || []);
    delete this.machines[sess.host].tmux[sess.name];
    this.deadScreens.push(sess.key);
  };
  var EPOCHS = 20;
  function epochLine(job) {
    var e = job.epoch;
    var tl = 2.3 * Math.exp(-0.32 * e) + 0.31,
      vl = 2.1 * Math.exp(-0.3 * e) + 0.45,
      acc = 0.86 - 0.5 * Math.exp(-0.35 * e);
    return "epoch " + pad(e, 2) + "/" + EPOCHS + "  train_loss " + tl.toFixed(4) + "  val_loss " + vl.toFixed(4) + "  val_acc " + acc.toFixed(4) + "  (" + (41 + ((e * 7) % 5) / 10).toFixed(1) + "s)\n";
  }
  // Move every running job one epoch on (or only the jobs on one screen). Output goes to the job's screen.
  Shell.prototype.tick = function (onlyScreen) {
    var self = this;
    this.jobs.forEach(function (j) {
      if (!j.alive || j.kind !== "train" || (onlyScreen && j.screen !== onlyScreen)) return;
      j.epoch++;
      var t = epochLine(j);
      if (j.epoch >= EPOCHS) {
        t += "Training finished: best val_acc " + (0.86 - 0.5 * Math.exp(-0.35 * EPOCHS)).toFixed(4) + ", saved checkpoints/best.pt\n";
        j.alive = false;
        if (j.ctx.fg === j) j.ctx.fg = null;
      }
      self.emit(j.screen, t);
    });
    this.jobs = this.jobs.filter(function (j) {
      return j.alive;
    });
  };
  Shell.prototype.running = function () {
    return this.jobs.some(function (j) {
      return j.alive && j.kind === "train";
    });
  };
  // Ctrl-C: stop the foreground program. Returns the text it prints, or null when nothing was running.
  Shell.prototype.interrupt = function () {
    var j = this.ctx.fg;
    if (!j) return null;
    j.alive = false;
    this.ctx.fg = null;
    this.discard([]);
    if (j.kind === "tunnel") {
      var ports = [];
      this.forwards = this.forwards.filter(function (f) {
        if (f.job === j) ports.push("localhost:" + f.lport);
        return f.job !== j;
      });
      this.note = T("Tunnel closed: ") + (ports.join(", ") || T("the forwarded port")) + T(" no longer reaches gpu01.");
      return "";
    }
    this.note = T("Ctrl-C sent SIGINT: Python stopped the training with a KeyboardInterrupt and the prompt is back.");
    return "Traceback (most recent call last):\n  File \"" + j.file + "\", line 11, in <module>\n    loss.backward()\nKeyboardInterrupt\n";
  };
  Shell.prototype.killJob = function (j, sig) {
    j.alive = false;
    if (j.ctx.fg === j) j.ctx.fg = null;
    this.discard([]);
    this.emit(j.screen, sig === "9" || sig === "KILL" ? "Killed\n" : "Terminated\n");
  };
  function tmuxCtx(sh, sess) {
    var c = mkCtx(sh.host, sh.cwd, { tmux: sess });
    var k;
    for (k in sh.env) c.env[k] = sh.env[k];
    for (k in sh.exported) c.exported[k] = sh.exported[k];
    for (k in sh.aliases) c.aliases[k] = sh.aliases[k];
    c.env.TMUX = "/tmp/tmux-1000/default,4123,0";
    c.exported.TMUX = 1;
    return c;
  }
  def("tmux", "keep shells running on the server after you disconnect: tmux new -s NAME, tmux ls, tmux attach -t NAME; Ctrl-b then d detaches", { s: "session name", t: "target session", d: "detached: create it without attaching", A: "attach if the session already exists" }, function (a, io) {
    var sh = io.sh;
    var M = sh.machines[sh.host].tmux;
    var SUB = { new: "new", "new-session": "new", ls: "ls", "list-sessions": "ls", a: "attach", at: "attach", attach: "attach", "attach-session": "attach", detach: "detach", "detach-client": "detach", "kill-session": "kill", "kill-server": "killall" };
    var sub = SUB[a[0] || "new"];
    if (/^(send(-keys)?|capture-pane|split-window|splitw|new-window|neww|rename-(session|window)|kill-(window|pane)|select-(window|pane|layout)|list-(windows|panes|keys)|source(-file)?|set(-option)?|show-options|display(-message)?|has-session|swap-window|resize-pane|pipe-pane)$/.test(a[0])) return real(io, "tmux " + a[0]);
    if (!sub) return io.err("unknown command: " + a[0] + "\n"), 1;
    var g = getopts(a.slice(1), { arg: "stnc", bool: "dA" }, "tmux");
    if (g.bad) return io.err(g.bad.replace(/^tmux: /, "") + "\nusage: tmux " + a[0] + " [-t target-session]\n"), 1;
    var names = Object.keys(M).sort(function (x, y) {
      return M[x].created - M[y].created;
    });
    var nested = "sessions should be nested with care, unset $TMUX to force\n";
    var none = "no server running on /tmp/tmux-1000/default\n";
    function find(n) {
      if (!names.length) return io.err(none), null;
      if (n === undefined) return null;
      if (!M[n]) return io.err("can't find session: " + n + "\n"), null;
      return M[n];
    }
    if (sub === "new") {
      var name = g.o.s;
      if (name === undefined) for (var k = 0; M[(name = String(k))]; k++);
      if (M[name] && g.o.A && !sh.tmuxNow()) return COMMANDS.tmux.run(["attach", "-t", name], io); // new -A: attach if it exists
      if (M[name]) return io.err("duplicate session: " + name + "\n"), 1;
      if (sh.tmuxNow() && !g.o.d) return io.err(nested), 1;
      var sess = { name: name, host: sh.host, key: "tmux" + ++sh.tmuxSeq, created: sh.now(), used: sh.ticks, ctxs: null, attached: false };
      M[name] = sess;
      var c = tmuxCtx(sh, sess);
      if (g.o.d) {
        sess.ctxs = [c];
        sh.note = TT("Session ") + name + T(" was created in the background. tmux attach -t ") + name + T(" opens it.");
        return 0;
      }
      sh.stack = sh.chain();
      sh.enter(c);
      sess.attached = true;
      sh.note = T("You are inside tmux session ") + name + T(" (see the green status bar). Programs started here keep running after you detach (Ctrl-b then d) or lose the connection.");
      return 0;
    }
    if (sub === "ls") {
      if (!names.length) return io.err(none), 1;
      names.forEach(function (n) {
        io.out(n + ": 1 windows (created " + fmtDate(M[n].created) + ")" + (M[n].attached ? " (attached)" : "") + "\n");
      });
      sh.note = T("tmux ls lists the sessions on ") + sh.host + T(". Each keeps running whether or not you are attached.");
      return 0;
    }
    if (sub === "attach") {
      var s2;
      if (g.o.t !== undefined) s2 = find(g.o.t);
      else if (!names.length) return io.err("no sessions\n"), 1;
      else
        s2 = names
          .map(function (n) {
            return M[n];
          })
          .filter(function (x) {
            return !x.attached;
          })
          .sort(function (x, y) {
            return y.used - x.used;
          })[0];
      if (!s2) return 1;
      if (sh.tmuxNow()) return io.err(nested), 1;
      sh.tmuxAttach(s2);
      sh.note = T("Back in session ") + s2.name + T(": everything that ran while you were away is on its screen.");
      return 0;
    }
    if (sub === "detach") {
      var d = sh.tmuxDetach();
      if (!d) return io.err("no current client\n"), 1;
      io.out("[detached (from session " + d.name + ")]\n");
      sh.note = T("Detached: session ") + d.name + T(" keeps running on ") + d.host + T(" without you. (In a real terminal, press Ctrl-b then d.) tmux attach -t ") + d.name + T(" gets back to it.");
      return 0;
    }
    if (sub === "kill") {
      var s3 = g.o.t !== undefined ? find(g.o.t) : sh.tmuxNow() || find(names[names.length - 1]);
      if (!s3) return 1;
      sh.tmuxClose(s3, io);
      sh.note = TT("Session ") + s3.name + T(" is gone, and so is everything that was running in it.");
      return 0;
    }
    if (!names.length) return io.err(none), 1;
    names.forEach(function (n) {
      sh.tmuxClose(M[n], io);
    });
    return 0;
  });

  // ----- GPUs as programs see them -----
  // CUDA_VISIBLE_DEVICES (only when exported) picks and renumbers the GPUs a program can use.
  function visibleGpus(sh) {
    if (sh.host !== "gpu01") return [];
    if (!sh.exported.CUDA_VISIBLE_DEVICES || sh.env.CUDA_VISIBLE_DEVICES === undefined) return [0, 1];
    var out = [];
    var parts = sh.env.CUDA_VISIBLE_DEVICES.split(",");
    for (var i = 0; i < parts.length; i++) {
      var p = parts[i].replace(/^\s+|\s+$/g, "");
      if (!/^\d+$/.test(p) || +p >= GPUS.length || out.indexOf(+p) >= 0) break;
      out.push(+p);
    }
    return out;
  }
  // The GPUs right now: the fixed picture plus alice's running training jobs.
  function gpuView(sh) {
    var gs = GPUS.map(function (x) {
      var y = {};
      for (var k in x) y[k] = x[k];
      return y;
    });
    var procs = [{ gpu: 1, pid: 48213, mem: 71212, user: "bob" }];
    sh.jobs.forEach(function (j) {
      if (!j.alive || j.kind !== "train") return;
      var y = gs[j.gpu];
      y.used += 18342;
      y.util = Math.min(100, y.util + 91);
      y.pwr = Math.min(y.cap, y.pwr + 228);
      y.temp = Math.min(83, y.temp + 24);
      procs.push({ gpu: j.gpu, pid: j.pid, mem: 18338, user: "alice" });
    });
    procs.sort(function (p, q) {
      return p.gpu - q.gpu;
    });
    return { gpus: gs, procs: procs };
  }
  // split "a, f(b, c), 'x,y'" at top-level commas
  function topCommas(s) {
    var out = [],
      cur = "",
      depth = 0,
      q = "";
    for (var i = 0; i < s.length; i++) {
      var ch = s.charAt(i);
      if (q) {
        if (ch === q) q = "";
      } else if (ch === '"' || ch === "'") q = ch;
      else if (ch === "(") depth++;
      else if (ch === ")") depth--;
      else if (ch === "," && depth === 0) {
        out.push(cur);
        cur = "";
        continue;
      }
      cur += ch;
    }
    out.push(cur);
    return out;
  }
  // python -c "import torch; print(...)": the few torch.cuda questions people ask a new machine
  function torchOneLiner(sh, code, io) {
    var m = code.match(/^\s*import torch\s*[;\n]\s*print\s*\((.*)\)\s*;?\s*$/);
    if (!m) return null;
    var vis = visibleGpus(sh);
    var vals = [],
      err = null;
    var ok = topCommas(m[1]).every(function (x) {
      x = x.replace(/^\s+|\s+$/g, "");
      var n;
      if (/^torch\.cuda\.device_count\(\)$/.test(x)) vals.push(String(vis.length));
      else if (/^torch\.cuda\.is_available\(\)$/.test(x)) vals.push(vis.length ? "True" : "False");
      else if (/^torch\.cuda\.current_device\(\)$/.test(x)) {
        if (!vis.length) err = err || "RuntimeError: No CUDA GPUs are available";
        vals.push("0");
      } else if ((n = x.match(/^torch\.cuda\.get_device_name\((\d*)\)$/))) {
        var idx = n[1] === "" ? 0 : +n[1];
        if (!vis.length) err = err || "RuntimeError: No CUDA GPUs are available";
        else if (idx >= vis.length) err = err || "AssertionError: Invalid device id";
        else vals.push(GPUS[vis[idx]].name);
      } else if (x === "torch.__version__") vals.push("2.3.1+cu121");
      else if (x === "torch.version.cuda") vals.push("12.1");
      else if ((n = x.match(/^(["'])(.*)\1$/))) vals.push(n[2]);
      else return false;
      return true;
    });
    if (!ok) return null;
    if (err) {
      io.err("Traceback (most recent call last):\n  File \"<string>\", line 1, in <module>\n" + err + "\n");
      return 1;
    }
    io.out(vals.join(" ") + "\n");
    var cv = sh.exported.CUDA_VISIBLE_DEVICES ? sh.env.CUDA_VISIBLE_DEVICES : undefined;
    sh.note =
      sh.host !== "gpu01"
        ? T("The laptop has no NVIDIA GPU, so PyTorch sees none.")
        : cv === undefined
        ? T("CUDA_VISIBLE_DEVICES is not set") + (sh.env.CUDA_VISIBLE_DEVICES !== undefined ? T(" in the environment (you set it without export, so python cannot see it)") : "") + T(", so PyTorch sees every GPU, numbered 0 to ") + (vis.length - 1) + "."
        : "CUDA_VISIBLE_DEVICES=" + cv + T(": PyTorch sees ") + vis.length + T(" GPU(s)") + (vis.length ? T(" and renumbers them from 0, so its cuda:0 is physical GPU ") + vis[0] : "") + ".";
    return 0;
  }
  ["python", "python3"].forEach(function (n) {
    def(n, "run Python: here only python train.py (a simulated training run) and python -c \"import torch; print(...)\" checks", { c: "run the code given as an argument" }, function (a, io) {
      var sh = io.sh;
      if (a[0] === "--version" || a[0] === "-V") return io.out("Python 3.10.12\n"), 0;
      if (a[0] === "-c" && a[1] !== undefined) {
        var r = torchOneLiner(sh, a[1], io);
        if (r !== null) return r;
        io.err(n + T(": this practice shell only understands python -c \"import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))\" and close variants.") + "\n");
        return 1;
      }
      if (a[0] && /\.py$/.test(a[0])) {
        var p = normPath(a[0], sh.cwd);
        var f = walk(sh.fs, p, true);
        if (!f) return io.err(n + ": can't open file '" + p + "': [Errno 2] No such file or directory\n"), 2;
        if (basename(p) === "train.py") {
          var vis = visibleGpus(sh);
          if (!vis.length) {
            io.err("Traceback (most recent call last):\n  File \"" + p + "\", line 6, in <module>\n    model = VisionTransformer(image_size=cfg['image_size']).cuda()\n" + (sh.host !== "gpu01" ? "RuntimeError: Found no NVIDIA driver on your system. Please check that you have an NVIDIA GPU and installed a driver from http://www.nvidia.com/Download/index.aspx\n" : "RuntimeError: No CUDA GPUs are available\n"));
            sh.note = sh.host !== "gpu01" ? T("The laptop has no GPU: training runs on gpu01. Log in with ssh first.") : T("CUDA_VISIBLE_DEVICES hides every GPU from this program.");
            return 1;
          }
          var job = { kind: "train", pid: sh.nextPid++, ctx: sh.ctx, screen: sh.screenKey(), epoch: 0, alive: true, gpu: vis[0], file: p, cmd: n + " " + a.join(" "), start: sh.ticks };
          sh.ctx.fg = job;
          sh.jobs.push(job);
          io.out("Using cuda:0 (" + GPUS[vis[0]].name + ", physical GPU " + vis[0] + ")\nLoaded CIFAR-10: 50000 train / 10000 test images\nTraining for " + EPOCHS + " epochs, one line per epoch\n");
          sh.note = T("train.py runs in the foreground (PID ") + job.pid + T("): a line appears every few seconds and the prompt comes back only when it ends. Ctrl-C stops it.") + (sh.tmuxNow() ? T(" Ctrl-b then d detaches and leaves it running inside tmux.") : sh.ctx.login ? T(" If this ssh connection closes now, the job dies with it.") : "");
          return 0;
        }
      }
      io.err(n + T(": this practice shell cannot run programs. Read the code with cat") + (a[0] ? " " + a[0] : "") + TT(" instead.") + "\n");
      return 1;
    });
  });
  def("gpustat", "one line per GPU: temperature, utilisation, memory and whose processes use it", { c: "show the command of each process", p: "show the PID of each process" }, function (a, io) {
    var sh = io.sh;
    if (sh.host !== "gpu01") return io.err("Error on querying NVIDIA devices. Use --debug flag to see more details.\n"), 1;
    var g = getopts(a, { bool: "cpuP", arg: "i" }, "gpustat");
    var v = gpuView(sh);
    io.out(pad(sh.host, 26, true) + fmtDate(sh.now()) + "  550.90.07\n");
    v.gpus.forEach(function (x) {
      var who = v.procs
        .filter(function (p) {
          return p.gpu === x.index;
        })
        .map(function (p) {
          return p.user + (g.o.c ? ":python" : "") + (g.o.p ? "/" + p.pid : "") + "(" + p.mem + "M)";
        })
        .join(" ");
      io.out("[" + x.index + "] " + x.name + " | " + x.temp + "°C, " + pad(x.util, 3) + " % | " + pad(x.used, 5) + " / " + x.total + " MB |" + (who ? " " + who : "") + "\n");
    });
  });
  def("nvtop", "live, full-screen GPU monitor (not simulated here: use watch -n 1 nvidia-smi or gpustat)", {}, function (a, io) {
    io.err("nvtop: " + T("full-screen monitors are not simulated in this practice shell. Try watch -n 1 nvidia-smi, or gpustat.") + "\n");
    return 1;
  });
  // watch: a full-screen view showing the command's output (one refresh), until Ctrl-C
  function watchApp(sh, cmdline, secs, text) {
    var app = {},
      inp,
      finish;
    function stop() {
      if (finish) finish();
    }
    app.mount = function (box, done, api) {
      finish = done;
      box.style.position = "relative";
      var head = "Every " + secs.toFixed(1) + "s: " + cmdline;
      var right = sh.host + ": " + fmtDate(sh.now());
      htmlEl("div", { style: "white-space: pre; overflow-x: auto;" }, box, head + "   " + right + "\n\n" + text);
      inp = htmlEl("input", {
        type: "text",
        autocomplete: "off",
        "aria-label": T("watch is running: press Ctrl-C to stop"),
        style: "position: absolute; left: 0; top: 0; width: 1px; height: 1px; opacity: 0; border: 0; padding: 0; margin: 0; font-size: 16px;",
      }, box);
      inp.addEventListener("keydown", function (e) {
        if ((e.ctrlKey && (e.key === "c" || e.key === "C")) || e.key === "q") {
          e.preventDefault();
          stop();
        }
      });
      var b = htmlEl("button", { type: "button", class: "nbw-btn" }, box, T("Ctrl-C (stop watch)"));
      b.addEventListener("click", stop);
      box.addEventListener("click", function () {
        app.focus();
      });
      api.say(T("watch reruns ") + cmdline + TT(" every ") + secs.toFixed(1) + T(" s (this practice view shows one refresh). Press Ctrl-C to stop and get the prompt back."));
    };
    app.focus = function () {
      try {
        inp.focus();
      } catch (e) {}
    };
    app.stop = stop;
    return app;
  }
  def("watch", "rerun a command every few seconds, full screen (watch -n 1 nvidia-smi); Ctrl-C stops it", { n: "seconds between runs" }, function (a, io) {
    var sh = io.sh;
    var secs = 2,
      i = 0;
    for (; i < a.length && a[i].charAt(0) === "-"; i++) {
      var m = a[i].match(/^(?:-n|--interval=?)(.*)$/);
      if (m) {
        var v = m[1] !== "" ? m[1] : a[++i];
        if (!/^\d+(\.\d+)?$/.test(v || "")) return io.err("watch: failed to parse argument: '" + v + "'\n"), 1;
        secs = Math.max(0.1, parseFloat(v));
      } else if (!/^-[dtc]$/.test(a[i])) return io.err("watch: invalid option -- '" + a[i].slice(1) + "'\n"), 1;
    }
    var cmd = a.slice(i).join(" ");
    if (!cmd) return io.err("Usage:\n watch [options] command\n"), 1;
    var buf = "";
    parse(tokenize(cmd)).forEach(function (l) {
      sh.runPipeline(l.cmds, function (t) {
        if (t) buf += t;
      });
    });
    if (!io.tty || !sh.takeOver) {
      io.out(buf);
      return 0;
    }
    sh.takeOver(watchApp(sh, cmd, secs, buf));
    return 0;
  });

  // ---------- the widget ----------
  // config: files ({path: content}, adds or replaces files on the starting machine; a path ending in / makes a directory),
  // cwd (start directory), host ("gpu01", the default, or "laptop": where the terminal starts),
  // remote_files (like files, for the other machine), tasks ([{prompt, hint, check}]).
  // check: {type: "cwd", path} | {type: "exists", path, kind: "file"|"dir"} | {type: "output_contains", text} | {type: "output_not_contains", text} |
  //        {type: "command_matches", regex} | {type: "file_contains", path, text} | {type: "file_not_contains", path, text}
  //        | {type: "editor_open", path} | {type: "editor_closed"} | {type: "mode", value: "normal"|"insert"|"visual"|...}
  //        | {type: "vim_ex", regex} (the last : command typed in the editor, e.g. "^q!$")
  //        | {type: "host", value: "laptop"|"gpu01"} | {type: "env", name, value} (an exported variable)
  //        | {type: "forward", port} (an ssh -L port forward is open) | {type: "tmux", name, attached: true|false}
  //        | {type: "job_running", in_tmux: true|false, value: false (no job running)}
  //        exists, file_contains and file_not_contains take an optional host (default: the current machine).
  //        or an array of checks that must all pass.
  window.NBWidgets.register("terminal", function (root, c) {
    var sh = new Shell({ files: c.files, cwd: c.cwd, host: c.host, remote_files: c.remote_files });
    var tasks = Array.isArray(c.tasks) ? c.tasks : [];
    var taskIdx = 0;
    var MAXLINES = 400;

    var taskBox = htmlEl("div", { class: "nbw-out", style: "text-align: left; margin: 0 0 0.4rem; font-size: 0.9rem;" }, root);
    var term = htmlEl("div", {
      class: "nbw-text",
      role: "log",
      "aria-label": T("Practice terminal"),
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
      "aria-label": T("Command line"),
      style: "flex: 1 1 auto; min-width: 4em; border: 0; outline: none; padding: 0; margin: 0; background: transparent; color: inherit; font-family: inherit; font-size: 16px; line-height: inherit;",
    }, inLine);
    var appBox = htmlEl("div", { style: "display: none;" }, term);
    // tmux's status bar, shown while you are inside a session
    var statusBar = htmlEl("div", { class: "nbw-c5", "aria-label": T("tmux status bar"), style: "display: none; white-space: pre; overflow: hidden; margin-top: 0.3rem;" }, term);
    var tools = H.controls(root);
    tools.className += " nbw-buttons";
    var hintBtn = null;
    if (tasks.length)
      hintBtn = H.button(tools, "Hint", function () {
        var t = tasks[taskIdx];
        if (t) say(t.hint ? T("Hint: ") + t.hint : T("No hint for this task."));
        else say(T("All tasks are done."));
        focusInput();
      });
    H.button(tools, "Reset", function () {
      reset();
      focusInput();
    });
    var out = H.readout(root);

    function focusInput() {
      try {
        if (app && app.focus) app.focus();
        else input.focus();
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
        taskBox.textContent = T("Type help to see the commands you can try.");
        return;
      }
      if (taskIdx >= tasks.length) {
        taskBox.textContent = T("\u2713 All ") + tasks.length + T(" tasks done. Keep exploring, or press Reset to start again.");
        return;
      }
      var b = htmlEl("b", {}, taskBox, TT("Task ") + (taskIdx + 1) + TT(" of ") + tasks.length + ": ");
      taskBox.appendChild(document.createTextNode(tasks[taskIdx].prompt || ""));
      var done = htmlEl("div", { style: "font-size: 0.8rem;" }, taskBox);
      done.textContent = tasks
        .map(function (t, i) {
          return i < taskIdx ? "\u2713" : i === taskIdx ? "\u25b8" : "\u00b7";
        })
        .join(" ");
      return b;
    }
    function fsOf(ch) {
      return ch.host && sh.machines[ch.host] ? sh.machines[ch.host].fs : sh.fs;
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
          r = walk(fsOf(ch), normPath(ch.path, HOME), true);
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
          r = walk(fsOf(ch), normPath(ch.path, HOME), true);
          var has = !!(r && r.node.type === "f" && r.node.content.indexOf(ch.text) >= 0);
          if (ch.type === "file_contains") return has;
          return !!(r && r.node.type === "f") && !has;
        case "editor_open":
          return !!sh.vim && (!ch.path || sh.vim.path === normPath(ch.path, HOME));
        case "editor_closed":
          return !sh.vim;
        case "mode":
          // "normal", "insert", "visual", "visual line", "command" (typing after : or /), or "closed"
          return (sh.vim ? sh.vim.mode : "closed") === ch.value;
        case "host":
          return sh.host === ch.value;
        case "env":
          return !!sh.exported[ch.name] && (ch.value === undefined || sh.env[ch.name] === ch.value);
        case "forward":
          return sh.forwards.some(function (f) {
            return ch.port === undefined || String(f.lport) === String(ch.port);
          });
        case "tmux":
          // a tmux session exists (name optional); attached: true/false if given
          var found = [];
          for (var h in sh.machines)
            for (var nm in sh.machines[h].tmux) if (ch.name === undefined || nm === ch.name) found.push(sh.machines[h].tmux[nm]);
          return found.some(function (s) {
            return ch.attached === undefined || s.attached === ch.attached;
          });
        case "job_running":
          // value false: no training job is running; in_tmux: true/false narrows where
          var jr = sh.jobs.some(function (j) {
            return j.alive && j.kind === "train" && (ch.in_tmux === undefined || (j.screen !== "main") === ch.in_tmux);
          });
          return ch.value === false ? !jr : jr;
        case "vim_ex":
          try {
            return new RegExp(ch.regex).test(sh.lastEx);
          } catch (e) {
            return false;
          }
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
        addLine(TT("\u2713 Task ") + taskIdx + TT(" done") + (taskIdx < tasks.length ? T(". Next: ") + (tasks[taskIdx].prompt || "") : T(". All tasks done!")), "nbw-c2");
        drawTasks();
      }
    }
    // Each tmux session has its own screen (scrollback); the others are kept as detached fragments.
    var screens = {},
      curScreen = "main";
    function syncScreen() {
      var k = sh.screenKey();
      if (k !== curScreen) {
        var frag = document.createDocumentFragment();
        while (scroll.firstChild) frag.appendChild(scroll.firstChild);
        screens[curScreen] = frag;
        if (screens[k]) scroll.appendChild(screens[k]);
        delete screens[k];
        curScreen = k;
      }
      sh.deadScreens.forEach(function (d) {
        delete screens[d];
      });
      sh.deadScreens = [];
      sh.queue.forEach(function (q) {
        if (q.screen === curScreen) return addText(q.text);
        var f = screens[q.screen] || (screens[q.screen] = document.createDocumentFragment());
        lines(q.text).forEach(function (l) {
          htmlEl("div", {}, f, l === "" ? "\u00a0" : l);
        });
      });
      sh.queue = [];
      var sess = sh.tmuxNow();
      statusBar.style.display = sess ? "" : "none";
      if (sess) {
        var d = new Date(sh.now());
        var left = "[" + sess.name + "] 0:" + (sh.ctx.fg ? "python" : "bash") + "*";
        var right = '"' + sh.host + '" ' + two(d.getUTCHours()) + ":" + two(d.getUTCMinutes()) + " " + two(d.getUTCDate()) + "-" + MONTHS[d.getUTCMonth()] + "-" + String(d.getUTCFullYear()).slice(2);
        statusBar.textContent = left + pad("", Math.max(2, 64 - left.length - right.length)) + right;
      }
    }
    // a running job prints a line every few seconds
    var timer = null;
    function stopTimer() {
      if (timer) window.clearInterval(timer);
      timer = null;
    }
    function tickNow() {
      sh.tick();
      syncScreen();
      showPrompt();
      scrollDown();
      checkTask();
      if (!sh.running()) stopTimer();
    }
    function ensureTimer() {
      if (!sh.running()) stopTimer();
      else if (!timer && window.setInterval) timer = window.setInterval(tickNow, 5000);
    }
    function afterKey() {
      syncScreen();
      say(sh.note);
      showPrompt();
      scrollDown();
      checkTask();
      ensureTimer();
    }
    function runLine(line) {
      addLine(sh.prompt() + line);
      var res = sh.run(line);
      syncScreen();
      ensureTimer();
      if (sh.clearScreen) clear(scroll);
      res.out.forEach(function (o) {
        addText(o.text);
      });
      if (/\S/.test(line)) {
        var ex = "";
        try {
          ex = sh.explain(sh.lastLine);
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
    // Screen takeover for full-screen programs (the editor): app.mount(box, done, api) draws into box and reads
    // its own keys; it calls done() to give the screen back. api: say(text) sets the readout line,
    // changed() re-checks the current task, focus() puts keyboard focus back on the app. app.focus() is optional.
    var app = null;
    function closeApp() {
      app = null;
      sh.app = null;
      clear(appBox);
      appBox.style.display = "none";
      inLine.style.display = "";
      scroll.style.display = "";
    }
    sh.takeOver = function (a) {
      app = a;
      sh.app = a;
      inLine.style.display = "none";
      scroll.style.display = "none";
      appBox.style.display = "";
      clear(appBox);
      a.mount(
        appBox,
        function () {
          if (app !== a) return;
          closeApp();
          showPrompt();
          scrollDown();
          focusInput();
          checkTask();
        },
        { say: say, changed: checkTask, focus: focusInput }
      );
      focusInput();
    };

    var hpos = 0,
      draft = "",
      prefix = false;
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
      if (prefix && k !== "Control" && k !== "Shift") {
        // the key after tmux's prefix Ctrl-b
        prefix = false;
        e.preventDefault();
        if (k === "d" || k === "D") {
          var s0 = sh.tmuxDetach();
          if (s0) {
            syncScreen();
            addLine("[detached (from session " + s0.name + ")]");
            sh.lastOutput = "[detached (from session " + s0.name + ")]\n";
            sh.note = T("Detached: session ") + s0.name + T(" keeps running on ") + s0.host + T(", and so does anything inside it. tmux attach -t ") + s0.name + T(" gets back to it.");
            afterKey();
          }
        } else say("Ctrl-b " + k + T(": in this practice tmux only Ctrl-b d (detach) is simulated."));
        return;
      }
      if (e.ctrlKey && !e.altKey && !e.metaKey && (k === "b" || k === "B") && sh.tmuxNow()) {
        e.preventDefault();
        prefix = true;
        say(T("tmux prefix Ctrl-b: now press d to detach."));
        return;
      }
      if (e.ctrlKey && !e.altKey && !e.metaKey && (k === "d" || k === "D") && input.value === "") {
        e.preventDefault();
        if (!sh.ctx.fg && !sh.pending) runLine("exit");
        return;
      }
      if (e.ctrlKey && !e.altKey && !e.metaKey && (k === "c" || k === "C") && (sh.ctx.fg || sh.pending) && input.selectionStart === input.selectionEnd) {
        e.preventDefault();
        addLine(sh.prompt() + input.value + "^C");
        input.value = "";
        sh.note = "";
        if (sh.pending) sh.pending = null;
        else addText(sh.interrupt() || "");
        sh.lastOutput = "";
        afterKey();
        return;
      }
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
      if (app) closeApp();
      stopTimer();
      sh.reset();
      screens = {};
      curScreen = "main";
      statusBar.style.display = "none";
      taskIdx = 0;
      hpos = 0;
      clear(scroll);
      input.value = "";
      drawTasks();
      showPrompt();
      say(T("Click the terminal and type a command, then press Enter. Up/Down recall earlier commands, Tab completes names."));
    }
    reset();
    // for tests: run lines programmatically
    root.nbTermRun = function (line) {
      var res = runLine(line);
      return { out: sh.lastOutput, code: res.code, cwd: sh.cwd, task: taskIdx, explain: out.textContent };
    };
    root.nbTermShell = sh;
    root.nbTermTick = function (n) {
      for (var i = 0; i < (n || 1); i++) tickNow();
    };
    root.nbTermStatus = function () {
      return statusBar.style.display === "none" ? "" : statusBar.textContent;
    };
  });
})();
