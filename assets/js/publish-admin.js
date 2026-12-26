// The site owner's switch between "not published" and "published", on every blog post and notebook note.
// It uses the GitHub sign-in that the editor at /admin/ keeps in this browser. Visitors never see the bar, and GitHub
// refuses the commit unless the token can write to the repository. One click is one commit that sets `published:` in the
// file's header (for a note, in both languages); the public site then redeploys.
(function () {
  var REPO = "Tointech/tointech.github.io",
    BRANCH = "main"; // same as in admin/config.yml
  var box = document.getElementById("publish-bar");
  if (!box) return;

  var preview = !box.hidden; // the owner's own copy (bin/preview), where hidden entries are shown too
  var icon = box.querySelector(".nb-status-icon"),
    text = box.querySelector(".nb-status-text");
  text.setAttribute("role", "status");

  function token() {
    try {
      var user = JSON.parse(localStorage.getItem("sveltia-cms.user"));
      return user && user.backendName === "github" && user.token;
    } catch (e) {
      return null;
    }
  }
  function signIn(message) {
    text.appendChild(document.createTextNode(" " + message + " "));
    var a = document.createElement("a");
    a.href = box.getAttribute("data-signin");
    a.textContent = "Sign in";
    text.appendChild(a);
    box.hidden = false;
  }
  if (!token()) {
    if (preview) signIn("To change this:");
    return;
  }

  var path = box.getAttribute("data-path"),
    paths = [path];
  if (/^_notebooks(_vi)?\//.test(path)) {
    var rel = path.replace(/^_notebooks(_vi)?\//, "");
    paths = ["_notebooks/" + rel, "_notebooks_vi/" + rel];
  } else if (/^_pages\/notebooks-/.test(path)) {
    var name = path.replace(/(-vi)?\.md$/, "");
    paths = [name + ".md", name + "-vi.md"];
  }
  var live = null; // as on GitHub now

  function api(query, variables) {
    return fetch("https://api.github.com/graphql", {
      method: "POST",
      cache: "no-store",
      headers: { Authorization: "Bearer " + token(), "Content-Type": "application/json" },
      body: JSON.stringify({ query: query, variables: variables }),
    }).then(function (r) {
      if (r.status === 401) throw new Error("signin");
      return r.json().then(function (j) {
        if (!r.ok || j.errors) throw new Error((j.errors && j.errors[0].message) || j.message || "GitHub error " + r.status);
        return j.data;
      });
    });
  }

  function read() {
    var two = paths.length > 1;
    var vars = { o: REPO.split("/")[0], r: REPO.split("/")[1], b: "refs/heads/" + BRANCH, a: BRANCH + ":" + paths[0] };
    if (two) vars.c = BRANCH + ":" + paths[1];
    return api(
      "query($o:String!,$r:String!,$b:String!,$a:String!" + (two ? ",$c:String!" : "") + "){repository(owner:$o,name:$r){viewerPermission " +
        "ref(qualifiedName:$b){target{oid}} a:object(expression:$a){...F}" + (two ? " c:object(expression:$c){...F}" : "") + "}} " +
        "fragment F on Blob{text isTruncated}",
      vars
    ).then(function (d) {
      var repo = d.repository;
      if (!repo || !repo.ref || !repo.a) throw new Error("This page is not on GitHub yet. Push it first.");
      return { canWrite: /^(ADMIN|MAINTAIN|WRITE)$/.test(repo.viewerPermission), head: repo.ref.target.oid, files: two ? [repo.a, repo.c] : [repo.a] };
    });
  }

  // The header only, never the text. No `published:` line means not published (see _config.yml).
  function header(file) {
    var m = !file.isTruncated && /^---\r?\n[\s\S]*?\r?\n---\r?\n/.exec(file.text || "");
    if (!m) throw new Error("This file has no readable header.");
    return m[0];
  }
  function isLive(file) {
    return /\npublished:[ \t]*true[ \t]*(#.*)?\r?\n/.test(header(file));
  }
  function withState(file, to) {
    var h = header(file),
      line = /\npublished:[^\r\n]*/;
    var next = line.test(h) ? h.replace(line, "\npublished: " + to) : h.replace(/\r?\n---\r?\n$/, "\npublished: " + to + "\n---\n");
    return next + file.text.slice(h.length);
  }
  function base64(s) {
    var bin = "";
    new TextEncoder().encode(s).forEach(function (b) {
      bin += String.fromCharCode(b);
    });
    return btoa(bin);
  }

  function commit(to) {
    // Read again first, so that edits made since the page opened are kept.
    return read().then(function (now) {
      var additions = [];
      now.files.forEach(function (file, i) {
        if (file && isLive(file) !== to) additions.push({ path: paths[i], contents: base64(withState(file, to)) });
      });
      if (!additions.length) return;
      return api("mutation($input:CreateCommitOnBranchInput!){createCommitOnBranch(input:$input){commit{oid}}}", {
        input: {
          branch: { repositoryNameWithOwner: REPO, branchName: BRANCH },
          expectedHeadOid: now.head, // GitHub refuses if someone pushed in between
          message: { headline: (to ? "Publish " : "Unpublish ") + paths[0].replace(/^.*\//, "").replace(/\.md$/, "") },
          fileChanges: { additions: additions },
        },
      });
    });
  }

  function show(message, busy) {
    var old = box.querySelector(".nb-status-btn");
    if (old) old.remove();
    icon.textContent = live ? "🌐" : "🔒";
    text.innerHTML = live ? "<strong>Published.</strong> Everyone can read this." : "<strong>Not published.</strong> It is not on the public site.";
    if (!message && String(live) !== box.getAttribute("data-published")) message = "Saved. The public site changes in a few minutes.";
    box.classList.toggle("nb-is-live", live);
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "nb-status-btn" + (live ? " nb-status-undo" : "");
    btn.title = "Only you see this button";
    btn.disabled = !!busy;
    btn.textContent = busy ? "Saving…" : live ? "Unpublish" : "Publish";
    btn.addEventListener("click", function () {
      var to = !live;
      show("", true);
      commit(to).then(function () {
        live = to;
        show();
      }, fail);
    });
    box.appendChild(btn);
    if (message) text.appendChild(document.createTextNode(" " + message));
    box.hidden = false;
  }
  function fail(e) {
    if (e.message === "signin") return signIn("Your GitHub sign-in has expired.");
    if (live === null) {
      text.appendChild(document.createTextNode(" " + e.message));
      box.hidden = false;
    } else show("Not saved: " + e.message);
  }

  read().then(function (now) {
    if (!now.canWrite) return;
    live = now.files.every(function (f) {
      return !f || isLive(f);
    });
    show();
  }, fail);
})();
