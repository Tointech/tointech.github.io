// Notebooks page: category filter, search, and the linked-notes graph (d3 force layout).
(function () {
  var dataEl = document.getElementById("nb-data");
  if (!dataEl) return;
  var data = JSON.parse(dataEl.textContent);
  // Vietnamese front page (/vi/notebooks/): tooltip text and part names in Vietnamese.
  var VI = document.documentElement.lang === "vi";
  function L(en, vi) {
    return VI ? vi : en;
  }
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

  // Search ignores case and Vietnamese accents: "hoi quy" finds "hồi quy".
  function fold(s) {
    return (s || "")
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/đ/g, "d");
  }
  items.forEach(function (li) {
    li._text = fold(li.dataset.text);
  });

  // Full text of every note, split into sections ([id, heading, text]); written by SearchIndex in
  // _plugins/notebooks.rb and loaded the first time the reader types. A note found only in its text gets a line
  // under its row: the section it was found in (a link to it) and the words around the match.
  var full = null;
  var fullState = 0; // 0 not loaded, 1 loading, 2 done
  var byUrl = {};
  function loadFull() {
    if (fullState) return;
    fullState = 1;
    fetch(search.dataset.index)
      .then(function (r) {
        return r.json();
      })
      .then(function (notes) {
        notes.forEach(function (n) {
          n.folded = n.s.map(function (x) {
            return fold(x[1] + " " + x[2]);
          });
          n.folded = n.folded.map(function (t) {
            return t.replace(/\s+/g, " ");
          });
          n.all = n.folded.join(" ");
          byUrl[n.u] = n;
        });
        full = notes;
        fullState = 2;
        apply(false);
      })
      .catch(function () {
        fullState = 2;
      });
  }

  function bestSection(n, words) {
    var best = 0;
    var bestScore = -1;
    n.folded.forEach(function (t, i) {
      var score = words.filter(function (w) {
        return t.indexOf(w) > -1;
      }).length;
      if (score > bestScore) {
        best = i;
        bestScore = score;
      }
    });
    return best;
  }

  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // Excerpt of `text` around the first match, with every query word marked.
  function excerpt(text, words) {
    var folded = "";
    var map = [];
    for (var i = 0; i < text.length; i++) {
      var f = fold(text[i]);
      for (var j = 0; j < f.length; j++) {
        folded += f[j];
        map.push(i);
      }
    }
    map.push(text.length);
    var first = -1;
    words.forEach(function (w) {
      var k = folded.indexOf(w);
      if (k > -1 && (first < 0 || k < first)) first = k;
    });
    var at = first < 0 ? 0 : map[first];
    var from = Math.max(0, at - 70);
    var to = Math.min(text.length, at + 150);
    if (from > 0) from = text.indexOf(" ", from) + 1 || from;
    if (to < text.length) to = text.lastIndexOf(" ", to) > at ? text.lastIndexOf(" ", to) : to;
    var marks = [];
    words.forEach(function (w) {
      for (var k = folded.indexOf(w); k > -1; k = folded.indexOf(w, k + w.length)) {
        var a = map[k];
        var b = map[k + w.length];
        if (a >= from && b <= to) marks.push([a, b]);
      }
    });
    marks.sort(function (x, y) {
      return x[0] - y[0];
    });
    var html = "";
    var pos = from;
    marks.forEach(function (m) {
      if (m[0] < pos) return;
      html += esc(text.slice(pos, m[0])) + "<mark>" + esc(text.slice(m[0], m[1])) + "</mark>";
      pos = m[1];
    });
    html += esc(text.slice(pos, to));
    return (from > 0 ? "… " : "") + html + (to < text.length ? " …" : "");
  }

  function hitRow(li, n, words) {
    var i = bestSection(n, words);
    var sec = n.s[i];
    var row = document.createElement("li");
    row.className = "nb-hit";
    var href = (search.dataset.base || "") + n.u + (sec[0] ? "#" + sec[0] : "");
    row.innerHTML =
      '<a class="nb-hit-sec" href="' + esc(href) + '">' + esc(sec[1] || n.t) + "</a>" + '<span class="nb-hit-text">' + excerpt(sec[2], words) + "</span>";
    return row;
  }

  function apply(fromUser) {
    var filter = currentFilter();
    var q = (search.value || "").trim().toLowerCase();
    var fq = fold(q);
    var words = fq.split(/\s+/).filter(Boolean);
    var deep = fq.length >= 3;
    if (deep) loadFull();
    // Several words: if some notes contain them as a phrase ("hồi quy", "attention mask"), show only those;
    // otherwise notes that contain every word anywhere.
    if (deep && full && words.length > 1) {
      var phrase = words.join(" ");
      var any = full.some(function (n) {
        return n.all.indexOf(phrase) > -1;
      });
      if (any) words = [phrase];
    }
    var shown = 0;
    catLinks.forEach(function (a) {
      a.classList.toggle("active", a.dataset.filter === filter);
    });
    document.querySelectorAll("#nb-list .nb-hit").forEach(function (row) {
      row.remove();
    });
    items.forEach(function (li) {
      var inPart = matches(li.dataset.key, filter);
      var byTitle = !q || li._text.indexOf(fq) > -1;
      var n = !byTitle && inPart && deep && full && byUrl[li.dataset.url];
      var byText =
        n &&
        words.every(function (w) {
          return n.all.indexOf(w) > -1;
        });
      var ok = inPart && (byTitle || byText);
      li.hidden = !ok;
      if (ok) shown++;
      if (byText) li.insertAdjacentElement("afterend", hitRow(li, n, words));
    });
    // Hide chapters and parts with nothing left to show.
    document.querySelectorAll(".nb-chapter, .nb-part").forEach(function (box) {
      box.hidden = !box.querySelector("li:not([hidden])");
    });
    empty.hidden = shown > 0;
    if (graph) graph.highlight(filter, q, fromUser === true);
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

  function nodeKey(n) {
    if (n.missing) return "";
    return n.subcategory ? n.category + "/" + n.subcategory : n.category;
  }

  // Graph settings, changed from the ⚙ panel and kept in this browser.
  var DEFAULTS = { distance: 70, repel: 170, group: 0.12, size: 1, text: 1, labels: "auto", seeds: true, ghosts: true, hubLinks: true, big: false };
  var SETTINGS_KEY = "notebooks-graph-settings";
  function loadSettings() {
    var s = {};
    try {
      s = JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {};
    } catch (e) {}
    return Object.assign({}, DEFAULTS, s);
  }
  function saveSettings(s) {
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
    } catch (e) {}
  }

  function drawGraph() {
    var box = document.getElementById("nb-graph");
    var tip = document.getElementById("nb-tip");
    if (!box || typeof d3 === "undefined" || !data.graph.nodes.length) return;

    var opt = loadSettings();
    var svg, world, zoom, sim, link, node, circle, label;
    var nodes = [], links = [], neighbors = {};
    var width = 500, height = 360, currentK = 1;
    var hovered = null;
    var state = { filter: "", q: "" };
    var placed = {}; // last positions by id, kept when the graph is rebuilt

    function radius(n) {
      if (n.missing) return 3.5 * opt.size;
      return ((n.hub ? 8 : 4.5) + Math.sqrt(n.degree || 0) * 1.5) * opt.size;
    }

    // Which notes and lines to include, from the toggles.
    function pick() {
      var keep = {};
      nodes = data.graph.nodes
        .filter(function (n) {
          if (n.missing) return opt.ghosts;
          if (n.status === "seed" && !n.hub) return opt.seeds;
          return true;
        })
        .map(function (n) {
          keep[n.id] = true;
          var c = Object.assign({}, n);
          if (placed[n.id]) {
            c.x = placed[n.id].x;
            c.y = placed[n.id].y;
          }
          return c;
        });
      links = data.graph.links
        .filter(function (l) {
          if (l.kind === "hub" && !opt.hubLinks) return false;
          return keep[l.source] && keep[l.target];
        })
        .map(function (l) {
          return Object.assign({}, l);
        });
    }

    function anchorsFor() {
      var byId = {};
      nodes.forEach(function (n) {
        byId[n.id] = n;
      });
      // A ghost node (note not written yet) sits with the category of the first note linking to it.
      links.forEach(function (l) {
        var t = byId[l.target];
        if (t && t.missing && !t.category && byId[l.source]) t.ghostOf = byId[l.source].category;
      });
      // Each category gets an anchor point on a circle, so its notes form an island.
      var catNames = [];
      nodes.forEach(function (n) {
        if (!n.missing && catNames.indexOf(n.category) < 0) catNames.push(n.category);
      });
      catNames.sort();
      var anchors = {};
      var ring = catNames.length > 1 ? Math.min(width, height) * 0.3 : 0;
      catNames.forEach(function (c, i) {
        var a = -Math.PI / 2 + (2 * Math.PI * i) / catNames.length;
        anchors[c] = { x: width / 2 + ring * Math.cos(a), y: height / 2 + ring * Math.sin(a) };
      });
      return function (n) {
        return anchors[n.category || n.ghostOf] || { x: width / 2, y: height / 2 };
      };
    }

    function applyForces() {
      sim.force("link").distance(function (l) {
        return l.kind === "link" ? opt.distance : opt.distance * 0.65;
      });
      sim.force("charge").strength(-opt.repel);
      sim.force("x").strength(opt.group);
      sim.force("y").strength(opt.group);
      sim.force("collide").radius(function (d) {
        return radius(d) + 6;
      });
    }

    function sizeMarks() {
      circle.attr("r", radius);
      label
        .attr("x", function (d) {
          return radius(d) + 3;
        })
        .attr("font-size", function (d) {
          return (d.hub ? 12.5 : 10.5) * opt.text;
        });
    }

    function build(refit) {
      if (sim) sim.stop();
      if (svg) svg.remove();
      pick();
      width = box.clientWidth || 500;
      height = box.clientHeight || 360;
      var anchor = anchorsFor();
      neighbors = {};
      nodes.forEach(function (n) {
        neighbors[n.id] = {};
      });
      links.forEach(function (l) {
        if (l.kind === "hub") return;
        neighbors[l.source][l.target] = true;
        neighbors[l.target][l.source] = true;
      });

      svg = d3.select(box).insert("svg", ":first-child").attr("width", "100%").attr("height", height).attr("viewBox", [0, 0, width, height]);
      world = svg.append("g");
      zoom = d3
        .zoom()
        .scaleExtent([0.2, 5])
        .on("zoom", function (e) {
          currentK = e.transform.k;
          world.attr("transform", e.transform);
          render();
        });
      svg.call(zoom).on("dblclick.zoom", null);

      link = world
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

      node = world
        .append("g")
        .selectAll("g")
        .data(nodes)
        .join("g")
        .style("cursor", function (d) {
          return d.missing ? "help" : "pointer";
        })
        .on("click", function (e, d) {
          if (!d.missing && !e.defaultPrevented) window.location.href = d.url;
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
          tip.hidden = true;
          render();
        });

      circle = node.append("circle");
      label = node
        .append("text")
        .text(function (d) {
          return d.title;
        })
        .attr("y", 3.5)
        .attr("font-weight", function (d) {
          return d.hub ? 700 : 400;
        })
        .attr("font-style", function (d) {
          return d.missing || d.status === "seed" ? "italic" : null;
        })
        .style("pointer-events", "none");
      sizeMarks();

      sim = d3
        .forceSimulation(nodes)
        .force(
          "link",
          d3
            .forceLink(links)
            .id(function (d) {
              return d.id;
            })
            .strength(function (l) {
              return l.kind === "hub" ? 0.12 : 0.35;
            })
        )
        .force("charge", d3.forceManyBody())
        .force(
          "x",
          d3.forceX(function (d) {
            return anchor(d).x;
          })
        )
        .force(
          "y",
          d3.forceY(function (d) {
            return anchor(d).y;
          })
        )
        .force("collide", d3.forceCollide())
        .stop();
      applyForces();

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
            d.fx = null;
            d.fy = null;
          })
      );

      fit(refit ? inFilter : function () {
        return true;
      }, false);
      render();
    }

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
        placed[d.id] = { x: d.x, y: d.y };
        return "translate(" + d.x + "," + d.y + ")";
      });
    }

    function showTip(e, d) {
      var r = box.getBoundingClientRect();
      var sub;
      if (d.missing) {
        sub = L("not written yet · linked from " + d.degree + (d.degree === 1 ? " note" : " notes"), "chưa viết · được " + d.degree + " bài liên kết tới");
      } else {
        var c = cats[d.category];
        var lc = data.labels && data.labels[d.category];
        var chapter = d.subcategory && (lc && lc.chapter_titles && lc.chapter_titles[d.subcategory]);
        sub = (lc ? lc.label : c ? c.label : d.category) + (d.subcategory ? " › " + (chapter || d.subcategory.replace(/-/g, " ")) : "");
        sub += " · " + d.degree + L(d.degree === 1 ? " link" : " links", " liên kết");
        if (d.status === "seed") sub += L(" · 🌱 not written yet", " · 🌱 chưa viết");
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
      tip.style.left = x + "px";
      tip.style.top = y + "px";
    }

    function inFilter(d) {
      if (d.missing) return !state.filter && !state.q;
      var ok = matches(nodeKey(d), state.filter);
      if (ok && state.q) ok = d.title.toLowerCase().indexOf(state.q) > -1;
      return ok;
    }

    function lit(n) {
      if (hovered) return n.id === hovered.id || !!neighbors[hovered.id][n.id];
      return inFilter(n);
    }

    function showLabel(n) {
      if (opt.labels === "none") return false;
      if (opt.labels === "all") return true;
      if (opt.labels === "hubs") return n.hub;
      return nodes.length <= 30 || currentK >= 1.3 || n.hub || n.degree >= 4;
    }

    function render() {
      var text = cssVar("--global-text-color", "#333");
      var faint = cssVar("--global-text-color-light", "#888");
      var bg = cssVar("--global-bg-color", "#fff");

      circle
        .attr("fill", function (d) {
          if (d.missing) return bg;
          return color(d.category);
        })
        .attr("fill-opacity", function (d) {
          return d.status === "seed" && !d.hub ? 0.45 : 1;
        })
        .attr("stroke", function (d) {
          return d.missing ? faint : bg;
        })
        .attr("stroke-width", function (d) {
          return d.missing ? 1.2 : 1.5;
        })
        .attr("stroke-dasharray", function (d) {
          return d.missing ? "2 1.5" : null;
        });
      node.style("opacity", function (n) {
        return lit(n) ? 1 : 0.13;
      });
      label
        .attr("fill", function (d) {
          return d.missing || d.status === "seed" ? faint : text;
        })
        .style("opacity", function (n) {
          if (!lit(n)) return 0;
          if (hovered) return 1;
          return showLabel(n) ? 1 : 0;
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
      if (!sel.length) return;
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
      var pad = 24;
      var k = Math.min(2, 0.95 * Math.min((width - pad) / (x1 - x0 || 1), (height - pad - 18) / (y1 - y0 || 1)));
      var t = d3.zoomIdentity.translate(width / 2 - (k * (x0 + x1)) / 2, (height - 18) / 2 - (k * (y0 + y1)) / 2).scale(k);
      (animate ? svg.transition().duration(600) : svg).call(zoom.transform, t);
    }

    // Settings panel
    var form = document.getElementById("nb-controls");
    var gear = document.getElementById("nb-gear");
    var expand = document.getElementById("nb-expand");
    var LIVE = { distance: 1, repel: 1, group: 1 }; // forces: nudge the running layout
    var LOOK = { size: 1, text: 1, labels: 1 }; // appearance only
    function syncForm() {
      if (!form) return;
      Array.prototype.forEach.call(form.elements, function (el) {
        if (!el.name) return;
        if (el.type === "checkbox") el.checked = !!opt[el.name];
        else el.value = opt[el.name];
      });
      box.classList.toggle("nb-graph-big", !!opt.big);
      box.parentNode.classList.toggle("nb-top-big", !!opt.big);
      if (expand) expand.setAttribute("aria-pressed", opt.big ? "true" : "false");
    }
    if (form) {
      form.addEventListener("input", function (e) {
        var el = e.target;
        if (!el.name) return;
        opt[el.name] = el.type === "checkbox" ? el.checked : el.type === "range" ? parseFloat(el.value) : el.value;
        saveSettings(opt);
        if (LIVE[el.name]) {
          applyForces();
          sim.alpha(0.6).restart();
        } else if (LOOK[el.name]) {
          sizeMarks();
          if (el.name === "size") {
            applyForces();
            sim.alpha(0.3).restart();
          }
          render();
        } else {
          build(!!state.filter || !!state.q); // seeds / ghosts / hub lines change which nodes exist
        }
      });
      form.addEventListener("submit", function (e) {
        e.preventDefault();
      });
      document.getElementById("nb-reset").addEventListener("click", function () {
        var big = opt.big;
        opt = Object.assign({}, DEFAULTS, { big: big });
        saveSettings(opt);
        syncForm();
        placed = {};
        build(!!state.filter || !!state.q);
      });
    }
    if (gear)
      gear.addEventListener("click", function () {
        form.hidden = !form.hidden;
        gear.setAttribute("aria-expanded", form.hidden ? "false" : "true");
      });
    if (expand)
      expand.addEventListener("click", function () {
        opt.big = !opt.big;
        saveSettings(opt);
        syncForm();
        build(!!state.filter || !!state.q);
      });

    new MutationObserver(function () {
      render();
    }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    syncForm();
    build(false);

    graph = {
      highlight: function (filter, q, refit) {
        var changed = filter !== state.filter;
        state.filter = filter;
        state.q = q;
        render();
        if (changed || refit) fit(inFilter, true);
      },
    };
  }

  var started = false;
  function start() {
    if (started) return;
    started = true;
    drawGraph();
    apply(false);
  }
  if (document.readyState === "complete") start();
  else window.addEventListener("load", start);
})();
