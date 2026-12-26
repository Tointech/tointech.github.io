// Notebooks: the site owner's switch between 🌱 seed (not reviewed yet) and 🍃 leaf (reviewed), on each note page.
// It uses the GitHub sign-in that the editor at /admin/ (Sveltia CMS) keeps in this browser, and shows nothing without one.
// Hiding the button is only for tidiness: GitHub itself refuses the commit unless the token can write to the repository.
// One click makes one commit that sets `status:` in the English note and its Vietnamese twin; the site then redeploys.
(function () {
  var OWNER = "Tointech",
    REPO = "tointech.github.io",
    BRANCH = "main"; // same as in admin/config.yml
  var box = document.getElementById("nb-status-bar");
  if (!box) return;

  function token() {
    try {
      var user = JSON.parse(localStorage.getItem("sveltia-cms.user"));
      return user && user.backendName === "github" && user.token;
    } catch (e) {
      return null;
    }
  }
  if (!token()) return;

  var rel = box.getAttribute("data-path").replace(/^_notebooks(_vi)?\//, "");
  var paths = ["_notebooks/" + rel, "_notebooks_vi/" + rel];
  var name = rel.replace(/^.*\//, "").replace(/\.md$/, "");
  var status = null; // on GitHub now; the page itself may be a few minutes behind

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

  // The branch's newest commit and both files as they are there.
  function read() {
    return api(
      "query($o:String!,$r:String!,$b:String!,$en:String!,$vi:String!){repository(owner:$o,name:$r){viewerPermission " +
        "ref(qualifiedName:$b){target{oid}} en:object(expression:$en){...F} vi:object(expression:$vi){...F}}} " +
        "fragment F on Blob{text isTruncated}",
      { o: OWNER, r: REPO, b: "refs/heads/" + BRANCH, en: BRANCH + ":" + paths[0], vi: BRANCH + ":" + paths[1] }
    ).then(function (d) {
      var repo = d.repository;
      if (!repo || !repo.ref || !repo.en) throw new Error("This note was not found on GitHub.");
      return { canWrite: /^(ADMIN|MAINTAIN|WRITE)$/.test(repo.viewerPermission), head: repo.ref.target.oid, files: [repo.en, repo.vi] };
    });
  }

  // Splits a note around the value of `status:` in its front matter (never in the text).
  function parse(file) {
    var front = !file.isTruncated && /^---\r?\n[\s\S]*?\r?\n---\r?\n/.exec(file.text || "");
    var m = front && /^([\s\S]*?\nstatus:[ \t]*)([\w-]+)([\s\S]*)$/.exec(front[0]);
    if (!m) throw new Error("No status line found in this note's header.");
    return { before: m[1], status: m[2], after: m[3] + file.text.slice(front[0].length) };
  }

  function base64(text) {
    var bin = "";
    new TextEncoder().encode(text).forEach(function (b) {
      bin += String.fromCharCode(b);
    });
    return btoa(bin);
  }

  function commit(to) {
    // Read again first, so that edits made since the page opened are kept.
    return read().then(function (now) {
      var additions = [];
      now.files.forEach(function (file, i) {
        if (!file) return; // no translation yet
        var p = parse(file);
        if (p.status !== to) additions.push({ path: paths[i], contents: base64(p.before + to + p.after) });
      });
      if (!additions.length) return;
      return api("mutation($input:CreateCommitOnBranchInput!){createCommitOnBranch(input:$input){commit{oid}}}", {
        input: {
          branch: { repositoryNameWithOwner: OWNER + "/" + REPO, branchName: BRANCH },
          expectedHeadOid: now.head, // GitHub refuses if someone pushed in between
          message: { headline: "Notebook: mark " + name + " as " + to },
          fileChanges: { additions: additions },
        },
      });
    });
  }

  var icon = box.querySelector(".nb-status-icon"),
    text = box.querySelector(".nb-status-text"),
    draft = text.innerHTML; // the seed message, in the page's language
  text.setAttribute("role", "status");

  function show(message, busy) {
    var old = box.querySelector(".nb-status-btn");
    if (old) old.remove();
    var leaf = status === "leaf";
    if (status) {
      icon.textContent = leaf ? "🍃" : "🌱";
      text.innerHTML = leaf ? "<strong>Reviewed.</strong>" : draft;
      if (!message && status !== box.getAttribute("data-status")) message = "Saved. Visitors see it in a few minutes.";
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nb-status-btn" + (leaf ? " nb-status-undo" : "");
      btn.title = "Only you see this button";
      btn.disabled = !!busy;
      btn.textContent = busy ? "Saving…" : leaf ? "Back to seed" : "Mark as reviewed";
      btn.addEventListener("click", function () {
        var to = leaf ? "seed" : "leaf";
        show("", true);
        commit(to).then(function () {
          status = to;
          show();
        }, fail);
      });
      box.appendChild(btn);
    }
    if (message) text.appendChild(document.createTextNode(" " + message));
    box.hidden = false;
  }

  function fail(e) {
    if (e.message !== "signin") return show("Not saved: " + e.message);
    status = null;
    show("Your GitHub sign-in has expired. ");
    var a = document.createElement("a");
    a.href = box.getAttribute("data-signin");
    a.textContent = "Sign in again";
    text.appendChild(a);
  }

  read().then(
    function (now) {
      if (!now.canWrite) return;
      status = parse(now.files[0]).status;
      show();
    },
    function (e) {
      if (e.message === "signin") fail(e);
      else show("Could not read this note's status from GitHub: " + e.message);
    }
  );
})();
