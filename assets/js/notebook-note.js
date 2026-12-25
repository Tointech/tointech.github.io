// Note pages of the notebook (_layouts/notebook.liquid): formulas that fit the text, and figures that open enlarged.
(function () {
  var VI = document.documentElement.lang === "vi";
  function L(en, vi) {
    return VI ? vi : en;
  }
  var article = document.querySelector(".notebook-note article");
  if (!article) return;

  // A displayed formula wider than the text gets smaller if three quarters of its size is enough to fit; otherwise it keeps
  // its size and scrolls.
  function fitFormulas() {
    var all = [].slice.call(article.querySelectorAll('mjx-container[display="true"]'));
    all.forEach(function (m) {
      m.style.fontSize = "";
    });
    var fits = all.map(function (m) {
      return m.clientWidth && m.scrollWidth > m.clientWidth + 1 ? (m.clientWidth - 2) / m.scrollWidth : 1;
    });
    all.forEach(function (m, i) {
      if (fits[i] < 1 && fits[i] >= 0.75) m.style.fontSize = Math.floor(parseFloat(getComputedStyle(m).fontSize) * fits[i] * 100) / 100 + "px";
    });
    wrapFormulas();
  }

  // A formula inside a sentence that is wider than the text continues on the next line: it may break before a relation or an
  // operator (MathJax gives those a "space") and after a comma. One without such a place, or with a piece that is still too
  // wide, scrolls.
  function wrapFormulas() {
    article.querySelectorAll("mjx-container.nb-wrap").forEach(unwrap);
    var wide = [].slice.call(article.querySelectorAll('mjx-container:not([display="true"])')).filter(function (m) {
      return m.clientWidth && m.scrollWidth > m.clientWidth + 1 && !m.closest("table");
    });
    wide.forEach(function (m) {
      var math = m.querySelector("mjx-math");
      [].slice.call(math ? math.children : []).forEach(function (part, i, parts) {
        var sign = part.tagName === "MJX-MO" && /^[34]$/.test(part.getAttribute("space"));
        var comma = i && parts[i - 1].querySelector(":scope > .mjx-c2C");
        if (!i || !(sign || comma)) return;
        var gap = document.createElement("span");
        gap.className = "nb-break";
        gap.textContent = "\u200b";
        math.insertBefore(gap, part);
      });
      if (m.querySelector(".nb-break")) m.classList.add("nb-wrap");
    });
    wide
      .filter(function (m) {
        if (!m.classList.contains("nb-wrap")) return false;
        var block = m.parentElement;
        while (getComputedStyle(block).display === "inline") block = block.parentElement;
        var edge = block.getBoundingClientRect().right + 1;
        return [].some.call(m.querySelector("mjx-math").children, function (part) {
          return part.getBoundingClientRect().right > edge;
        });
      })
      .forEach(unwrap);
  }
  function unwrap(m) {
    m.classList.remove("nb-wrap");
    m.querySelectorAll(".nb-break").forEach(function (gap) {
      gap.remove();
    });
  }
  window.addEventListener("load", function () {
    if (!window.MathJax || !MathJax.startup || !MathJax.startup.promise) return;
    var width = window.innerWidth;
    var later;
    MathJax.startup.promise.then(fitFormulas);
    window.addEventListener("resize", function () {
      if (window.innerWidth === width) return; // a phone's address bar only changes the height
      width = window.innerWidth;
      clearTimeout(later);
      later = setTimeout(fitFormulas, 150);
    });
    // Formulas in a closed answer have no width until it opens.
    article.querySelectorAll("details").forEach(function (d) {
      d.addEventListener("toggle", fitFormulas);
    });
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
