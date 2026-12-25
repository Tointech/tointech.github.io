// Note pages of the notebook (_layouts/notebook.liquid): formulas that fit the text, and figures that open enlarged.
(function () {
  var VI = document.documentElement.lang === "vi";
  function L(en, vi) {
    return VI ? vi : en;
  }
  var article = document.querySelector(".notebook-note article");
  if (!article) return;

  // Every formula shows in full, without a scrollbar. One wider than the text first gets a little smaller (on its own line)
  // or continues on the next line; it may break before a relation or an operator (MathJax gives those a "space") and after a
  // comma. What is still too wide after that gets as small as it needs to be. Tables scroll as a whole and are left alone.
  function fitFormulas() {
    var all = [].slice.call(article.querySelectorAll("mjx-container")).filter(function (m) {
      return !m.closest("table");
    });
    all.forEach(function (m) {
      m.style.fontSize = "";
      m.classList.remove("nb-wrap");
      m.querySelectorAll(".nb-break").forEach(function (gap) {
        gap.remove();
      });
    });
    var wide = [];
    all.forEach(function (m) {
      var room = m.offsetWidth && roomFor(m);
      var width = room && Math.max(m.scrollWidth, m.querySelector("mjx-math").getBoundingClientRect().width);
      if (room && width > room + 1) wide.push({ m: m, room: room, width: width });
    });
    wide.forEach(function (w) {
      var fits = w.room / w.width;
      if (!(w.m.getAttribute("display") === "true" && fits >= 0.75) && addBreaks(w.m)) fits = w.room / widestPiece(w.m);
      if (fits < 1) w.m.style.fontSize = Math.floor(parseFloat(getComputedStyle(w.m).fontSize) * fits * 98) / 100 + "px";
    });
    article.classList.add("nb-fitted"); // from here on no formula has a scrollbar
  }
  function roomFor(m) {
    if (m.getAttribute("display") === "true") return m.clientWidth;
    var block = m.parentElement;
    while (getComputedStyle(block).display === "inline") block = block.parentElement;
    var style = getComputedStyle(block);
    var glued = m.parentElement.className === "nb-glue" ? 0.8 * parseFloat(style.fontSize) : 0; // the punctuation
    return block.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - glued;
  }
  function addBreaks(m) {
    var math = m.querySelector("mjx-math");
    [].slice.call(math.children).forEach(function (part, i, parts) {
      var sign = part.tagName === "MJX-MO" && /^[34]$/.test(part.getAttribute("space"));
      var comma = i && parts[i - 1].querySelector(":scope > .mjx-c2C");
      if (!i || !(sign || comma)) return;
      var gap = document.createElement("span");
      gap.className = "nb-break";
      gap.textContent = "\u200b";
      math.insertBefore(gap, part);
    });
    if (!math.querySelector(".nb-break")) return false;
    m.classList.add("nb-wrap");
    return true;
  }
  function widestPiece(m) {
    var widest = 0;
    var left = null;
    [].forEach.call(m.querySelector("mjx-math").children, function (part) {
      if (part.className === "nb-break") {
        left = null;
        return;
      }
      var box = part.getBoundingClientRect();
      if (left === null) left = box.left;
      widest = Math.max(widest, box.right - left);
    });
    return widest;
  }
  window.addEventListener("load", function () {
    if (!window.MathJax || !MathJax.startup || !MathJax.startup.promise) return;
    var width = window.innerWidth;
    var later;
    MathJax.startup.promise.then(fitFormulas);
    window.addEventListener("resize", function () {
      if (window.innerWidth === width) return; // a phone's address bar only changes the height
      width = window.innerWidth;
      article.classList.remove("nb-fitted"); // keeps wide formulas inside the page until they are fitted again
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
