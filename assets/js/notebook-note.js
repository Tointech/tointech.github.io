// Note pages of the notebook (_layouts/notebook.liquid): the contents list (marks the section being read, folds on
// narrow windows), a link icon on every section heading, and figures that open enlarged.
(function () {
  var VI = document.documentElement.lang === "vi";
  function L(en, vi) {
    return VI ? vi : en;
  }
  var article = document.querySelector(".notebook-note article");
  if (!article) return;

  // Contents. Beside the text from 992px on (as in main.scss and _plugins/notebooks.rb), folded above it below that.
  var toc = document.querySelector(".nb-page-toc");
  if (toc) {
    var wide = window.matchMedia("(min-width: 992px)");
    var entries = [];
    var current = null;
    var queued = false;
    toc.querySelectorAll('a[href^="#"]').forEach(function (a) {
      var head = document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)));
      if (head) entries.push({ link: a, head: head });
    });

    // The section being read: the last heading above the upper part of the window; at the end of the page, the last one.
    var mark = function () {
      queued = false;
      var now = null;
      entries.forEach(function (e) {
        if (e.head.getBoundingClientRect().top < 140) now = e;
      });
      if (now && window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2) now = entries[entries.length - 1];
      if (now === current) return;
      if (current) current.link.removeAttribute("aria-current");
      current = now;
      if (!now) return;
      now.link.setAttribute("aria-current", "location");
      // A list longer than the window scrolls by itself to keep the marked entry in view; the page does not move.
      if (toc.scrollHeight > toc.clientHeight) {
        var box = toc.getBoundingClientRect();
        var row = now.link.getBoundingClientRect();
        if (row.top < box.top + 40) toc.scrollTop -= box.top + 40 - row.top;
        else if (row.bottom > box.bottom - 40) toc.scrollTop += row.bottom - box.bottom + 40;
      }
    };
    var queue = function () {
      if (queued) return;
      queued = true;
      window.requestAnimationFrame(mark);
    };
    window.addEventListener("scroll", queue, { passive: true });
    window.addEventListener("resize", queue);
    mark();

    wide.addEventListener("change", function () {
      toc.open = wide.matches;
    });
    toc.addEventListener("click", function (e) {
      if (!wide.matches && e.target.closest("a")) toc.open = false;
    });
  }

  // Link to a section: the icon after a heading puts the section in the address bar and copies the link.
  article.querySelectorAll("h2[id], h3[id]").forEach(function (h) {
    var a = document.createElement("a");
    var label = L("Copy a link to this section", "Chép liên kết tới mục này");
    a.className = "nb-anchor";
    a.href = "#" + h.id;
    a.title = label;
    a.setAttribute("aria-label", label);
    a.innerHTML = '<i class="fa-solid fa-link" aria-hidden="true"></i>';
    a.addEventListener("click", function (e) {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || !navigator.clipboard) return;
      navigator.clipboard.writeText(a.href).then(
        function () {
          a.setAttribute("data-copied", L("Link copied", "Đã chép liên kết"));
          a.setAttribute("aria-label", L("Link copied", "Đã chép liên kết"));
          setTimeout(function () {
            a.removeAttribute("data-copied");
            a.setAttribute("aria-label", label);
          }, 1600);
        },
        function () {} // no permission: the address bar still has the link
      );
    });
    h.appendChild(a);
  });

  // Figures: a click on the picture or on the icon in its caption opens it enlarged. It fits the window, but never gets
  // smaller than it is on a computer: on a phone the labels stay readable and the picture scrolls.
  var dialog = null;
  function enlarge(pic) {
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.className = "nb-zoom";
      dialog.setAttribute("aria-label", L("Enlarged figure", "Hình phóng to"));
      dialog.innerHTML =
        '<button type="button" class="nb-zoom-close"><i class="fa-solid fa-xmark" aria-hidden="true"></i></button><div class="nb-zoom-view nb-fig"></div>';
      dialog.firstChild.setAttribute("aria-label", L("Close", "Đóng"));
      dialog.addEventListener("click", function (e) {
        if (!e.target.closest(".nb-zoom-view > *")) dialog.close();
      });
      document.body.appendChild(dialog);
    }
    var shown = pic.getBoundingClientRect();
    var img = pic.tagName === "IMG";
    var drawn = parseFloat(pic.getAttribute("width")) || (img ? pic.naturalWidth : pic.viewBox.baseVal.width) || shown.width;
    var width = Math.min(window.innerWidth - 32, ((window.innerHeight - 96) * shown.width) / shown.height);
    // A photo or screenshot gets blurred beyond its own pixels; a drawing (SVG) does not.
    if (img && !/\.svg(\?|$)/.test(pic.src)) width = Math.min(width, pic.naturalWidth * 1.5);
    var copy = pic.cloneNode(true);
    copy.style.width = Math.round(Math.max(width, drawn)) + "px";
    var view = dialog.lastChild;
    view.textContent = "";
    view.appendChild(copy);
    dialog.showModal();
    view.scrollTo(0, 0);
  }
  article.querySelectorAll("figure.nb-fig").forEach(function (fig) {
    var pic = fig.querySelector("svg, img");
    if (!pic || fig.querySelector(".nb-widget") || pic.closest("a") || !window.HTMLDialogElement) return;
    var label = L("Enlarge the figure", "Phóng to hình");
    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "nb-zoom-btn";
    btn.title = label;
    btn.setAttribute("aria-label", label);
    btn.innerHTML = '<i class="fa-solid fa-expand" aria-hidden="true"></i>';
    btn.addEventListener("click", function () {
      enlarge(pic);
    });
    var caption = fig.querySelector("figcaption");
    if (caption) caption.insertBefore(btn, caption.firstChild);
    else fig.appendChild(btn);
    pic.classList.add("nb-zoomable");
    pic.addEventListener("click", function () {
      if (!String(window.getSelection())) enlarge(pic); // not when the reader has just selected a label
    });
  });
})();
