// Notebooks: "Mark as read" ticks. A reviewed note (🍃 leaf) that a reader has read shows as 🌳 tree;
// a read draft (🌱 seed) keeps its 🌱 and gets a ✓, so it stays clear that it is not reviewed yet.
// Ticks live only in this reader's browser (localStorage), keyed by the note's URL; nothing is sent anywhere.
// The English and Vietnamese editions share ticks: a URL is stored without its /vi prefix (/vi/notebooks/x/ -> /notebooks/x/).
(function () {
  var KEY = "notebooks-reviewed";
  var TREE = "🌳";
  var VI = document.documentElement.lang === "vi";
  function L(en, vi) {
    return VI ? vi : en;
  }
  function norm(url) {
    return (url || "").replace(/^\/vi\/notebooks\//, "/notebooks/");
  }

  function load() {
    try {
      return JSON.parse(localStorage.getItem(KEY)) || {};
    } catch (e) {
      return {};
    }
  }
  function save(map) {
    try {
      localStorage.setItem(KEY, JSON.stringify(map));
    } catch (e) {
      /* private mode or storage full: ticks just won't persist */
    }
  }

  var reviewed = load();

  function paint() {
    document.querySelectorAll("[data-review-url]").forEach(function (el) {
      var on = !!reviewed[norm(el.getAttribute("data-review-url"))];
      var seed = el.classList.contains("nb-seed");
      el.classList.toggle("nb-is-reviewed", on);
      var icon = el.querySelector(".nb-toc-status");
      if (icon) {
        if (!icon.hasAttribute("data-icon")) {
          icon.setAttribute("data-icon", icon.textContent);
          icon.setAttribute("data-title", icon.getAttribute("title") || "");
        }
        icon.textContent = !on ? icon.getAttribute("data-icon") : seed ? icon.getAttribute("data-icon") + "✓" : TREE;
        var title = icon.getAttribute("data-title");
        if (on) title = seed ? title + L("; read by you", "; bạn đã đọc") : L("tree: read by you (saved in this browser)", "cây: bạn đã đọc (lưu trong trình duyệt này)");
        icon.setAttribute("title", title);
      }
      var name = el.querySelector(".nb-status-name");
      if (name) {
        if (!name.hasAttribute("data-name")) name.setAttribute("data-name", name.textContent);
        name.textContent = on && !seed ? L("tree", "cây") : name.getAttribute("data-name");
      }
    });

    document.querySelectorAll("[data-review-toggle]").forEach(function (btn) {
      var on = !!reviewed[norm(btn.getAttribute("data-review-toggle"))];
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.classList.toggle("nb-is-reviewed", on);
      var label = btn.querySelector(".nb-review-label");
      if (label) label.textContent = on ? L("Read ", "Đã đọc ") + (btn.classList.contains("nb-seed") ? "✓" : TREE) : L("Mark as read", "Đánh dấu đã đọc");
    });

    renderProgress();
  }

  // ---- Progress bar and reading history (notebooks index page only) ----

  function today() {
    var d = new Date();
    return dayKey(d);
  }
  function dayKey(d) {
    var m = d.getMonth() + 1,
      day = d.getDate();
    return d.getFullYear() + "-" + (m < 10 ? "0" : "") + m + "-" + (day < 10 ? "0" : "") + day;
  }
  function parseDay(k) {
    var m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(k || "");
    return m ? new Date(+m[1], +m[2] - 1, +m[3]) : null;
  }
  function niceDay(k) {
    var d = parseDay(k);
    if (!d) return L("Earlier", "Trước đó");
    var t = parseDay(today());
    var diff = Math.round((t - d) / 86400000);
    if (diff === 0) return L("Today", "Hôm nay");
    if (diff === 1) return L("Yesterday", "Hôm qua");
    return d.toLocaleDateString(VI ? "vi-VN" : undefined, { weekday: "short", month: "short", day: "numeric", year: d.getFullYear() === t.getFullYear() ? undefined : "numeric" });
  }
  function esc(t) {
    var el = document.createElement("span");
    el.textContent = t;
    return el.innerHTML;
  }

  // Every note in the list, with its part (name + colour), number and title.
  function collectNotes() {
    var parts = [],
      notes = {};
    document.querySelectorAll("#nb-list .nb-part").forEach(function (sec) {
      var h = sec.querySelector(".nb-part-title");
      var dot = h && h.querySelector(".nb-dot");
      var a = h && h.querySelector("a");
      var num = h && h.querySelector(".nb-part-num");
      var name = a ? a.textContent.trim() : h ? h.textContent.replace(num ? num.textContent : "", "").trim() : "";
      var part = { name: name, num: num ? num.textContent.trim() : "", color: dot ? getComputedStyle(dot).backgroundColor : "", total: 0, done: 0 };
      sec.querySelectorAll("[data-review-url]").forEach(function (li) {
        var url = norm(li.getAttribute("data-review-url"));
        if (notes[url]) return;
        var link = li.querySelector("a");
        var n = li.querySelector(".nb-toc-num");
        notes[url] = { url: url, href: link ? link.getAttribute("href") : url, title: link ? link.textContent.trim() : url, num: n ? n.textContent.trim() : "", part: part };
        part.total++;
        if (reviewed[url]) part.done++;
      });
      if (part.total) parts.push(part);
    });
    return { parts: parts, notes: notes };
  }

  function renderProgress() {
    var btn = document.getElementById("nb-progress");
    if (!btn) return;
    var data = collectNotes();
    var total = 0,
      done = 0;
    data.parts.forEach(function (p) {
      total += p.total;
      done += p.done;
    });
    btn.hidden = !total;
    if (!total) return;
    var pct = Math.round((100 * done) / total);

    // Overall bar: one segment per part, its width the part's share of the book, filled by what you read.
    var bar = document.getElementById("nb-prog-bar");
    bar.innerHTML = data.parts
      .map(function (p) {
        return (
          '<span class="nb-prog-seg" style="flex-grow:' + p.total + ";--c:" + p.color + '" title="' + esc(p.num + " · " + p.name + ": " + p.done + L(" of ", "/") + p.total + L(" read", " đã đọc")) + '">' +
          '<span class="nb-prog-fill" style="width:' + (100 * p.done) / p.total + '%"></span></span>'
        );
      })
      .join("");
    document.getElementById("nb-prog-count").innerHTML = "<b>" + done + "</b>" + L(" of ", "/") + total + L(" read · ", " đã đọc · ") + pct + "%";

    var panel = document.getElementById("nb-history");
    if (!panel.hidden) panel.innerHTML = historyHTML(data, done, total);
  }

  function historyHTML(data, done, total) {
    var html = "";

    // Per part
    html += '<div class="nb-hist-parts">';
    data.parts.forEach(function (p) {
      html +=
        '<div class="nb-hist-part"><span class="nb-hist-part-name"><span class="nb-dot" style="background:' + p.color + '"></span>' + esc(p.name) + "</span>" +
        '<span class="nb-hist-part-bar"><span style="width:' + (100 * p.done) / p.total + "%;background:" + p.color + '"></span></span>' +
        '<span class="nb-hist-part-n">' + p.done + "/" + p.total + "</span></div>";
    });
    html += "</div>";

    // Activity over the last 16 weeks (one square per day, columns are weeks)
    var perDay = {},
      read = [];
    Object.keys(reviewed).forEach(function (url) {
      var n = data.notes[url];
      if (!n) return;
      var k = typeof reviewed[url] === "string" ? reviewed[url] : "";
      perDay[k] = (perDay[k] || 0) + 1;
      read.push({ note: n, day: k });
    });
    var weeks = 16,
      t = parseDay(today());
    var start = new Date(t);
    start.setDate(t.getDate() - t.getDay() - (weeks - 1) * 7);
    var cells = "",
      activeDays = 0,
      streak = 0,
      inStreak = true;
    for (var d = new Date(start); d <= t; d.setDate(d.getDate() + 1)) {
      var k = dayKey(d),
        c = perDay[k] || 0;
      if (c) activeDays++;
      var lvl = c === 0 ? 0 : c === 1 ? 1 : c <= 3 ? 2 : 3;
      cells += '<span class="nb-heat-cell nb-heat-' + lvl + '" title="' + esc(niceDay(k) + ": " + c + L(" note" + (c === 1 ? "" : "s"), " bài")) + '"></span>';
    }
    for (var s = new Date(t); inStreak; s.setDate(s.getDate() - 1)) {
      if (perDay[dayKey(s)]) streak++;
      else if (dayKey(s) !== today()) inStreak = false;
    }
    html +=
      '<div class="nb-hist-activity"><div class="nb-hist-sub">' + L("Activity, last " + weeks + " weeks", "Hoạt động " + weeks + " tuần qua") + "</div>" +
      '<div class="nb-heat">' + cells + "</div>" +
      '<div class="nb-hist-stats"><span><b>' + done + "</b>" + L(" of " + total + " notes", "/" + total + " bài") + "</span><span><b>" + activeDays + "</b>" + L(" active day" + (activeDays === 1 ? "" : "s"), " ngày có đọc") + "</span><span><b>" + streak + "</b>" + L(" day streak", " ngày liên tiếp") + "</span></div></div>";

    // History list, newest first, grouped by day
    read.sort(function (a, b) {
      return a.day < b.day ? 1 : a.day > b.day ? -1 : a.note.num.localeCompare(b.note.num, undefined, { numeric: true });
    });
    html += '<div class="nb-hist-list"><div class="nb-hist-sub">' + L("History", "Lịch sử") + "</div>";
    if (!read.length) html += '<p class="nb-hist-empty">' + L("Nothing yet. Open a note and press <b>Mark as read</b>; it will show up here.", "Chưa có gì. Mở một bài và bấm <b>Đánh dấu đã đọc</b>; bài đó sẽ hiện ở đây.") + "</p>";
    var last = null;
    read.forEach(function (r) {
      if (r.day !== last) {
        if (last !== null) html += "</ul>";
        html += '<div class="nb-hist-day">' + esc(niceDay(r.day)) + "</div><ul>";
        last = r.day;
      }
      html +=
        '<li><span class="nb-dot" style="background:' + r.note.part.color + '"></span><span class="nb-hist-num">' + esc(r.note.num) + '</span><a href="' + esc(r.note.href) + '">' + esc(r.note.title) + "</a>" +
        '<span class="nb-hist-partname">' + esc(r.note.part.name) + "</span></li>";
    });
    if (last !== null) html += "</ul>";
    html += "</div>";
    return html;
  }
  document.addEventListener("click", function (e) {
    var prog = e.target.closest && e.target.closest("#nb-progress");
    if (prog) {
      var panel = document.getElementById("nb-history");
      var open = panel.hidden;
      panel.hidden = !open;
      prog.setAttribute("aria-expanded", open ? "true" : "false");
      prog.classList.toggle("nb-prog-open", open);
      renderProgress();
      return;
    }
    var btn = e.target.closest && e.target.closest("[data-review-toggle]");
    if (!btn) return;
    var url = norm(btn.getAttribute("data-review-toggle"));
    reviewed = load();
    if (reviewed[url]) delete reviewed[url];
    else reviewed[url] = today();
    save(reviewed);
    paint();
  });

  // Keep several open tabs in step.
  window.addEventListener("storage", function (e) {
    if (e.key === KEY) {
      reviewed = load();
      paint();
    }
  });

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", paint);
  else paint();
})();
