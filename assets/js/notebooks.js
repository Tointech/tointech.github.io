// Notebooks page: category filter, search, and the linked-notes graph (d3 force layout).
(function () {
  var dataEl = document.getElementById("nb-data");
  if (!dataEl) return;
  var data = JSON.parse(dataEl.textContent);
  var cats = data.categories || {};
  var items = Array.prototype.slice.call(document.querySelectorAll("#nb-list li"));
  var catLinks = Array.prototype.slice.call(document.querySelectorAll(".nb-cat"));
  var search = document.getElementById("nb-search");
  var empty = document.getElementById("nb-empty");
  var graph = null;

  function currentFilter() {
    return decodeURIComponent(location.hash.slice(1));
  }

  function matches(key, filter) {
    return !filter || key === filter || key.indexOf(filter + "/") === 0;
  }

  function apply() {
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
    if (graph) graph.highlight(filter, q);
  }

  catLinks.forEach(function (a) {
    if (!a.dataset.filter)
      a.addEventListener("click", function (e) {
        e.preventDefault();
        history.pushState("", document.title, location.pathname + location.search);
        apply();
      });
  });
  window.addEventListener("hashchange", apply);
  search.addEventListener("input", apply);

  function color(cat) {
    return (cats[cat] && cats[cat].color) || "#888";
  }

  function nodeKey(n) {
    return n.subcategory ? n.category + "/" + n.subcategory : n.category;
  }

  function drawGraph() {
    var box = document.getElementById("nb-graph");
    if (!box || typeof d3 === "undefined") return;
    var nodes = data.graph.nodes.map(function (n) {
      return Object.assign({}, n);
    });
    var links = data.graph.links.map(function (l) {
      return Object.assign({}, l);
    });
    if (!nodes.length) return;

    var width = box.clientWidth || 500;
    var height = box.clientHeight || 340;
    var textColor = getComputedStyle(document.documentElement).getPropertyValue("--global-text-color").trim() || "#333";
    var lineColor = getComputedStyle(document.documentElement).getPropertyValue("--global-divider-color").trim() || "#ccc";

    var neighbors = {};
    nodes.forEach(function (n) {
      neighbors[n.id] = {};
    });
    links.forEach(function (l) {
      neighbors[l.source][l.target] = true;
      neighbors[l.target][l.source] = true;
    });

    function radius(n) {
      return (n.hub ? 7 : 4) + Math.sqrt(n.degree || 0) * 1.6;
    }

    var svg = d3.select(box).append("svg").attr("width", "100%").attr("height", height).attr("viewBox", [0, 0, width, height]);
    var world = svg.append("g");
    svg.call(
      d3
        .zoom()
        .scaleExtent([0.3, 4])
        .on("zoom", function (e) {
          world.attr("transform", e.transform);
        })
    );

    var link = world
      .append("g")
      .selectAll("line")
      .data(links)
      .join("line")
      .attr("stroke", lineColor)
      .attr("stroke-width", 1.2);

    var node = world
      .append("g")
      .selectAll("g")
      .data(nodes)
      .join("g")
      .style("cursor", "pointer")
      .on("click", function (e, d) {
        window.location.href = d.url;
      })
      .on("mouseenter", function (e, d) {
        focus(d);
      })
      .on("mouseleave", function () {
        focus(null);
      });

    node
      .append("circle")
      .attr("r", radius)
      .attr("fill", function (d) {
        return color(d.category);
      })
      .attr("stroke", "#fff")
      .attr("stroke-width", 1.2);

    var label = node
      .append("text")
      .text(function (d) {
        return d.title;
      })
      .attr("x", function (d) {
        return radius(d) + 3;
      })
      .attr("y", 3)
      .attr("font-size", function (d) {
        return d.hub ? 12 : 10;
      })
      .attr("font-weight", function (d) {
        return d.hub ? 700 : 400;
      })
      .attr("fill", textColor)
      .style("pointer-events", "none");

    var sim = d3
      .forceSimulation(nodes)
      .force(
        "link",
        d3
          .forceLink(links)
          .id(function (d) {
            return d.id;
          })
          .distance(55)
      )
      .force("charge", d3.forceManyBody().strength(-160))
      .force("center", d3.forceCenter(width / 2, height / 2))
      .force("x", d3.forceX(width / 2).strength(0.06))
      .force("y", d3.forceY(height / 2).strength(0.09))
      .force(
        "collide",
        d3.forceCollide().radius(function (d) {
          return radius(d) + 4;
        })
      );

    node.call(
      d3
        .drag()
        .on("start", function (e, d) {
          if (!e.active) sim.alphaTarget(0.3).restart();
          d.fx = d.x;
          d.fy = d.y;
        })
        .on("drag", function (e, d) {
          d.fx = e.x;
          d.fy = e.y;
        })
        .on("end", function (e, d) {
          if (!e.active) sim.alphaTarget(0);
          d.fx = null;
          d.fy = null;
        })
    );

    sim.on("tick", function () {
      link
        .attr("x1", function (d) {
          return d.source.x;
        })
        .attr("y1", function (d) {
          return d.source.y;
        })
        .attr("x2", function (d) {
          return d.target.x;
        })
        .attr("y2", function (d) {
          return d.target.y;
        });
      node.attr("transform", function (d) {
        return "translate(" + d.x + "," + d.y + ")";
      });
    });

    var state = { filter: "", q: "" };

    function inFilter(d) {
      var ok = matches(nodeKey(d), state.filter);
      if (ok && state.q) ok = d.title.toLowerCase().indexOf(state.q) > -1;
      return ok;
    }

    function focus(d) {
      node.style("opacity", function (n) {
        if (d) return n.id === d.id || neighbors[d.id][n.id] ? 1 : 0.15;
        return inFilter(n) ? 1 : 0.15;
      });
      link.style("opacity", function (l) {
        if (d) return l.source.id === d.id || l.target.id === d.id ? 1 : 0.08;
        return inFilter(l.source) && inFilter(l.target) ? 0.9 : 0.08;
      });
      label.style("opacity", function (n) {
        if (d) return n.id === d.id || neighbors[d.id][n.id] ? 1 : 0;
        return inFilter(n) ? 1 : 0;
      });
    }

    graph = {
      highlight: function (filter, q) {
        state.filter = filter;
        state.q = q;
        focus(null);
      },
    };
  }

  function start() {
    drawGraph();
    apply();
  }
  if (document.readyState === "complete") start();
  else window.addEventListener("load", start);
})();
