// Notebooks: "Mark as read" ticks. A written note (🍃 leaf) that a reader has read shows as 🌳 tree.
// Ticks live only in this reader's browser (localStorage), keyed by the note's URL; nothing is sent anywhere.
(function () {
  var KEY = "notebooks-reviewed";
  var TREE = "🌳";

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
      var on = !!reviewed[el.getAttribute("data-review-url")];
      el.classList.toggle("nb-is-reviewed", on);
      var icon = el.querySelector(".nb-toc-status");
      if (icon) {
        if (!icon.hasAttribute("data-icon")) {
          icon.setAttribute("data-icon", icon.textContent);
          icon.setAttribute("data-title", icon.getAttribute("title") || "");
        }
        icon.textContent = on ? TREE : icon.getAttribute("data-icon");
        icon.setAttribute("title", on ? "tree: read by you (saved in this browser)" : icon.getAttribute("data-title"));
      }
      var name = el.querySelector(".nb-status-name");
      if (name) {
        if (!name.hasAttribute("data-name")) name.setAttribute("data-name", name.textContent);
        name.textContent = on ? "tree" : name.getAttribute("data-name");
      }
    });

    document.querySelectorAll("[data-review-toggle]").forEach(function (btn) {
      var on = !!reviewed[btn.getAttribute("data-review-toggle")];
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      btn.classList.toggle("nb-is-reviewed", on);
      var label = btn.querySelector(".nb-review-label");
      if (label) label.textContent = on ? "Read " + TREE : "Mark as read";
    });

    var progress = document.getElementById("nb-progress");
    if (progress) {
      var urls = {};
      document.querySelectorAll("#nb-list [data-review-url]").forEach(function (el) {
        urls[el.getAttribute("data-review-url")] = true;
      });
      var total = Object.keys(urls).length;
      var done = Object.keys(urls).filter(function (u) {
        return reviewed[u];
      }).length;
      progress.textContent = total ? "· you read " + done + " of " + total + " written" : "";
    }
  }

  document.addEventListener("click", function (e) {
    var btn = e.target.closest && e.target.closest("[data-review-toggle]");
    if (!btn) return;
    var url = btn.getAttribute("data-review-toggle");
    reviewed = load();
    if (reviewed[url]) delete reviewed[url];
    else reviewed[url] = new Date().toISOString().slice(0, 10);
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
