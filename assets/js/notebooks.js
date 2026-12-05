// Notebooks page: category filter, search, and the full graph (drawn by notebook-graph.js).
(function () {
  var dataEl = document.getElementById("nb-data");
  if (!dataEl) return;
  var data = JSON.parse(dataEl.textContent);
  var items = Array.prototype.slice.call(document.querySelectorAll("#nb-list li"));
  var catLinks = Array.prototype.slice.call(document.querySelectorAll(".nb-cat"));
  var search = document.getElementById("nb-search");
  var empty = document.getElementById("nb-empty");
  var graph = null;
  var lastFilter = "";

  function currentFilter() {
    return decodeURIComponent(location.hash.slice(1));
  }

  function matches(key, filter) {
    return !filter || key === filter || key.indexOf(filter + "/") === 0;
  }

  function nodeKey(n) {
    return n.subcategory ? n.category + "/" + n.subcategory : n.category;
  }

  function apply(refit) {
    var filter = currentFilter();
    var q = (search.value || "").trim().toLowerCase();
    var shown = 0;
    catLinks.forEach(function (a) {
      a.classList.toggle("active", a.dataset.filter === filter);
    });
    items.forEach(function (li) {
      var ok = matches(li.dataset.key, filter) && (!q || li.dataset.text.indexOf(q) > -1);
      li.hidden = !ok;
      if (ok) shown++;
    });
    empty.hidden = shown > 0;
    if (graph) {
      graph.filter(function (n) {
        if (n.missing) return !filter && !q;
        return matches(nodeKey(n), filter) && (!q || n.title.toLowerCase().indexOf(q) > -1);
      }, refit || filter !== lastFilter);
    }
    lastFilter = filter;
  }

  catLinks.forEach(function (a) {
    if (!a.dataset.filter)
      a.addEventListener("click", function (e) {
        e.preventDefault();
        history.pushState("", document.title, location.pathname + location.search);
        apply(true);
      });
  });
  window.addEventListener("hashchange", function () {
    apply(true);
  });
  search.addEventListener("input", function () {
    apply(false);
  });

  function start() {
    var box = document.getElementById("nb-graph");
    if (box && window.NBGraph) graph = window.NBGraph(box, data.graph, { categories: data.categories, cluster: true });
    apply(false);
  }
  if (document.readyState === "complete") start();
  else window.addEventListener("load", start);
})();
