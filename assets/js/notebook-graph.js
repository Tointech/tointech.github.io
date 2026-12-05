// Shared graph drawing for the notebooks page and the local graph on each note page (needs d3).
// NBGraph(box, graph, options) draws graph = {nodes, links} into the element `box`.
// options:
//   categories  {key: {label, color, color_dark}} from _data/notebooks.yml
//   cluster     true: pull each category's notes together into an island
//   centerId    id (url) of the note to pin in the middle and ring (local graph)
// Returns { filter(fn, refit) } to dim nodes for which fn(node) is false.
window.NBGraph = function (box, graph, options) {
  var opts = options || {};
  var cats = opts.categories || {};
  var tip = box.querySelector(".nb-tip");
  if (typeof d3 === "undefined" || !graph.nodes.length) return null;

  function isDark() {
    return document.documentElement.getAttribute("data-theme") === "dark";
  }
  function cssVar(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }
  function color(cat) {
    var c = cats[cat];
    if (!c) return "#8a8a8a";
    return (isDark() && c.color_dark) || c.color || "#8a8a8a";
  }

  var nodes = graph.nodes.map(function (n) {
    return Object.assign({}, n);
  });
  var links = graph.links.map(function (l) {
    return Object.assign({}, l);
  });
  var width = box.clientWidth || 500;
  var height = box.clientHeight || 360;
  var byId = {};
  nodes.forEach(function (n) {
    byId[n.id] = n;
  });

  // A ghost node (note not written yet) sits with the category of the first note linking to it.
  links.forEach(function (l) {
    var t = byId[l.target];
    if (t && t.missing && !t.ghostOf && byId[l.source]) t.ghostOf = byId[l.source].category;
  });

  var anchors = {};
  if (opts.cluster) {
    var catNames = [];
    nodes.forEach(function (n) {
      if (!n.missing && catNames.indexOf(n.category) < 0) catNames.push(n.category);
    });
    catNames.sort();
    var ring = catNames.length > 1 ? Math.min(width, height) * 0.3 : 0;
    catNames.forEach(function (c, i) {
      var a = -Math.PI / 2 + (2 * Math.PI * i) / catNames.length;
      anchors[c] = { x: width / 2 + ring * Math.cos(a), y: height / 2 + ring * Math.sin(a) };
    });
  }
  function anchor(n) {
    return anchors[n.category || n.ghostOf] || { x: width / 2, y: height / 2 };
  }

  var center = opts.centerId ? byId[opts.centerId] : null;
  if (center) {
    center.fx = width / 2;
    center.fy = height / 2;
  }

  var neighbors = {};
  nodes.forEach(function (n) {
    neighbors[n.id] = {};
  });
  links.forEach(function (l) {
    if (l.kind === "hub") return;
    neighbors[l.source][l.target] = true;
    neighbors[l.target][l.source] = true;
  });

  function radius(n) {
    if (n.missing) return 3.5;
    return (n.hub ? 8 : 4.5) + Math.sqrt(n.degree || 0) * 1.5 + (n === center ? 2 : 0);
  }

  var svg = d3.select(box).insert("svg", ":first-child").attr("width", "100%").attr("height", height).attr("viewBox", [0, 0, width, height]);
  var world = svg.append("g");
  var currentK = 1;
  var zoom = d3
    .zoom()
    .scaleExtent([0.3, 4])
    .on("zoom", function (e) {
      currentK = e.transform.k;
      world.attr("transform", e.transform);
      render();
    });
  svg.call(zoom).on("dblclick.zoom", null);

  var link = world
    .append("g")
    .selectAll("line")
    .data(links)
    .join("line")
    .attr("stroke-width", function (l) {
      return l.kind === "link" ? 1.4 : 1;
    })
    .attr("stroke-dasharray", function (l) {
      return l.kind === "link" ? null : "3 3";
    });

  var hovered = null;
  var node = world
    .append("g")
    .selectAll("g")
    .data(nodes)
    .join("g")
    .style("cursor", function (d) {
      return d.missing ? "help" : d === center ? "default" : "pointer";
    })
    .on("click", function (e, d) {
      if (!d.missing && d !== center && !e.defaultPrevented) window.location.href = d.url;
    })
    .on("mouseenter", function (e, d) {
      hovered = d;
      showTip(e, d);
      render();
    })
    .on("mousemove", function (e, d) {
      showTip(e, d);
    })
    .on("mouseleave", function () {
      hovered = null;
      if (tip) tip.hidden = true;
      render();
    });

  var circle = node.append("circle").attr("r", radius);

  var label = node
    .append("text")
    .text(function (d) {
      return d.title;
    })
    .attr("x", function (d) {
      return radius(d) + 3;
    })
    .attr("y", 3.5)
    .attr("font-size", function (d) {
      return d.hub || d === center ? 12.5 : 10.5;
    })
    .attr("font-weight", function (d) {
      return d.hub || d === center ? 700 : 400;
    })
    .attr("font-style", function (d) {
      return d.missing ? "italic" : null;
    })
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
        .distance(function (l) {
          return l.kind === "link" ? (center ? 80 : 70) : 45;
        })
        .strength(function (l) {
          return l.kind === "hub" ? 0.12 : 0.35;
        })
    )
    .force("charge", d3.forceManyBody().strength(center ? -260 : -170))
    .force(
      "x",
      d3
        .forceX(function (d) {
          return anchor(d).x;
        })
        .strength(opts.cluster ? 0.12 : 0.05)
    )
    .force(
      "y",
      d3
        .forceY(function (d) {
          return anchor(d).y;
        })
        .strength(opts.cluster ? 0.12 : 0.07)
    )
    .force(
      "collide",
      d3.forceCollide().radius(function (d) {
        return radius(d) + 6;
      })
    )
    .stop();

  // Settle the layout before showing it, so the graph does not jump around on load.
  for (var i = 0; i < 300; i++) sim.tick();
  sim.on("tick", positions);
  positions();

  node.call(
    d3
      .drag()
      .on("start", function (e, d) {
        if (!e.active) sim.alphaTarget(0.25).restart();
        d.fx = d.x;
        d.fy = d.y;
      })
      .on("drag", function (e, d) {
        d.fx = e.x;
        d.fy = e.y;
      })
      .on("end", function (e, d) {
        if (!e.active) sim.alphaTarget(0);
        if (d !== center) {
          d.fx = null;
          d.fy = null;
        }
      })
  );

  function positions() {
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
  }

  function showTip(e, d) {
    if (!tip) return;
    var r = box.getBoundingClientRect();
    var sub;
    if (d.missing) {
      sub = "not written yet · linked from " + d.degree + (d.degree === 1 ? " note" : " notes");
    } else {
      var c = cats[d.category];
      sub = (c ? c.label : d.category) + (d.subcategory ? " › " + d.subcategory.replace(/-/g, " ") : "");
      sub += " · " + d.degree + (d.degree === 1 ? " link" : " links");
    }
    tip.innerHTML = "";
    var t = document.createElement("strong");
    t.textContent = d.title;
    var s = document.createElement("div");
    s.className = "nb-tip-sub";
    s.textContent = sub;
    tip.appendChild(t);
    tip.appendChild(s);
    tip.hidden = false;
    var x = e.clientX - r.left + 12;
    var y = e.clientY - r.top + 12;
    if (x + tip.offsetWidth > r.width) x = e.clientX - r.left - tip.offsetWidth - 12;
    if (y + tip.offsetHeight > r.height) y = e.clientY - r.top - tip.offsetHeight - 12;
    tip.style.left = Math.max(0, x) + "px";
    tip.style.top = Math.max(0, y) + "px";
  }

  var predicate = function () {
    return true;
  };

  function lit(n) {
    if (hovered) return n.id === hovered.id || !!neighbors[hovered.id][n.id];
    return predicate(n);
  }

  function render() {
    var text = cssVar("--global-text-color", "#333");
    var faint = cssVar("--global-text-color-light", "#888");
    var bg = cssVar("--global-bg-color", "#fff");
    var theme = cssVar("--global-theme-color", "#1a5fb4");
    var showAll = nodes.length <= 30 || currentK >= 1.3;

    circle
      .attr("fill", function (d) {
        return d.missing ? bg : color(d.category);
      })
      .attr("stroke", function (d) {
        return d.missing ? faint : d === center ? theme : bg;
      })
      .attr("stroke-width", function (d) {
        return d.missing ? 1.2 : d === center ? 3 : 1.5;
      })
      .attr("stroke-dasharray", function (d) {
        return d.missing ? "2 1.5" : null;
      });
    node.style("opacity", function (n) {
      return lit(n) ? 1 : 0.13;
    });
    label
      .attr("fill", function (d) {
        return d.missing ? faint : text;
      })
      .style("opacity", function (n) {
        if (!lit(n)) return 0;
        if (hovered) return 1;
        return showAll || n.hub || n === center || n.degree >= 4 ? 1 : 0;
      });
    link.attr("stroke", faint).style("opacity", function (l) {
      var on = hovered ? l.source.id === hovered.id || l.target.id === hovered.id : lit(l.source) && lit(l.target);
      if (!on) return 0.06;
      if (l.kind === "hub") return hovered ? 0.5 : 0.35;
      return l.kind === "link" ? 0.75 : 0.5;
    });
  }

  function fit(filterFn, animate) {
    var sel = nodes.filter(filterFn);
    if (!sel.length) sel = nodes;
    var x0 = d3.min(sel, function (d) {
        return d.x - radius(d);
      }),
      x1 = d3.max(sel, function (d) {
        return d.x + radius(d) + 80;
      }),
      y0 = d3.min(sel, function (d) {
        return d.y - radius(d) - 10;
      }),
      y1 = d3.max(sel, function (d) {
        return d.y + radius(d) + 10;
      });
    var legend = box.querySelector(".nb-graph-legend") ? 18 : 0;
    var pad = 24;
    var k = Math.min(2, 0.95 * Math.min((width - pad) / (x1 - x0 || 1), (height - pad - legend) / (y1 - y0 || 1)));
    var t = d3.zoomIdentity.translate(width / 2 - (k * (x0 + x1)) / 2, (height - legend) / 2 - (k * (y0 + y1)) / 2).scale(k);
    (animate ? svg.transition().duration(600) : svg).call(zoom.transform, t);
  }

  new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  fit(function () {
    return true;
  }, false);
  render();

  return {
    filter: function (fn, refit) {
      predicate =
        fn ||
        function () {
          return true;
        };
      render();
      if (refit) fit(predicate, true);
    },
  };
};

// Local graph on a note page: the note, its neighbours, and (optionally) their neighbours.
window.NBLocalGraph = function (box, graph, centerId, categories) {
  var depthButtons = box.parentNode.querySelectorAll("[data-depth]");

  function subgraph(depth) {
    var adj = {};
    graph.links.forEach(function (l) {
      (adj[l.source] = adj[l.source] || []).push(l.target);
      (adj[l.target] = adj[l.target] || []).push(l.source);
    });
    var keep = {};
    keep[centerId] = true;
    var frontier = [centerId];
    for (var d = 0; d < depth; d++) {
      var next = [];
      frontier.forEach(function (id) {
        (adj[id] || []).forEach(function (m) {
          if (!keep[m]) {
            keep[m] = true;
            next.push(m);
          }
        });
      });
      frontier = next;
    }
    return {
      nodes: graph.nodes.filter(function (n) {
        return keep[n.id];
      }),
      links: graph.links.filter(function (l) {
        return keep[l.source] && keep[l.target];
      }),
    };
  }

  function draw(depth) {
    var old = box.querySelector("svg");
    if (old) old.remove();
    window.NBGraph(box, subgraph(depth), { categories: categories, centerId: centerId });
    depthButtons.forEach(function (b) {
      b.classList.toggle("active", +b.dataset.depth === depth);
    });
  }

  depthButtons.forEach(function (b) {
    b.addEventListener("click", function () {
      draw(+b.dataset.depth);
    });
  });
  draw(1);
};
