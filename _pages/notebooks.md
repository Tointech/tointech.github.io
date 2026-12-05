---
layout: page
permalink: /notebooks/
title: notebooks
nav: true
nav_order: 5
---

{% assign notes = site.notebooks | sort: "title" %}
{% assign by_cat = notes | group_by: "category" | sort: "name" %}
{% assign cats = site.data.notebooks.categories %}
{% assign statuses = site.data.notebooks.statuses %}

<div class="nb-top">
  <aside class="nb-cats">
    <a href="#" class="nb-cat active" data-filter="">All notes <span class="nb-count">{{ notes.size }}</span></a>
    {% for group in by_cat %}
      {% assign c = cats[group.name] %}
      <a href="#{{ group.name }}" class="nb-cat" data-filter="{{ group.name }}">
        <span class="nb-dot" style="--c: {{ c.color | default: '#888' }}; --cd: {{ c.color_dark | default: c.color | default: '#888' }}"></span>{{ c.label | default: group.name }}
        <span class="nb-count">{{ group.size }}</span>
      </a>
      {% assign subs = group.items | where_exp: "n", "n.subcategory" | group_by: "subcategory" | sort: "name" %}
      {% for sub in subs %}
        <a href="#{{ group.name }}/{{ sub.name }}" class="nb-cat nb-sub" data-filter="{{ group.name }}/{{ sub.name }}">
          {{ sub.name | replace: '-', ' ' }} <span class="nb-count">{{ sub.size }}</span>
        </a>
      {% endfor %}
    {% endfor %}
  </aside>

  <div class="nb-graph" id="nb-graph" aria-label="Graph of linked notes">
    <div class="nb-tip" id="nb-tip" hidden></div>
    <div class="nb-graph-legend">
      <span><svg width="22" height="6"><line x1="0" y1="3" x2="22" y2="3" stroke="currentColor" stroke-width="1.5" /></svg> link</span>
      <span><svg width="22" height="6"><line x1="0" y1="3" x2="22" y2="3" stroke="currentColor" stroke-width="1" stroke-dasharray="3 3" /></svg> in category</span>
      <span><svg width="10" height="10"><circle cx="5" cy="5" r="3.5" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="2 1.5" /></svg> not written yet</span>
    </div>
  </div>
</div>

<div class="nb-list-head">
  <input type="search" id="nb-search" class="nb-search" placeholder="Search notes…" aria-label="Search notes">
  <span class="nb-legend">
    {% for s in statuses %}<span title="{{ s[1].label }}">{{ s[1].icon }} {{ s[0] }}</span>{% endfor %}
  </span>
</div>

<ul class="nb-list" id="nb-list">
  {% for n in notes %}
    {% assign c = cats[n.category] %}
    {% assign key = n.category %}
    {% if n.subcategory %}{% assign key = n.category | append: '/' | append: n.subcategory %}{% endif %}
    <li data-key="{{ key }}" data-text="{{ n.title | downcase }} {{ n.tags | join: ' ' | downcase }}">
      <span class="nb-item">
        <span class="nb-dot" style="--c: {{ c.color | default: '#888' }}; --cd: {{ c.color_dark | default: c.color | default: '#888' }}"></span>
        <a href="{{ n.url | relative_url }}">{{ n.title }}</a>
        {% if n.hub %}<span class="nb-hub">hub</span>{% endif %}
        <span class="nb-where">{{ c.label | default: n.category }}{% if n.subcategory %} › {{ n.subcategory | replace: '-', ' ' }}{% endif %}</span>
      </span>
      <span class="nb-right">
        {% if statuses[n.status] %}<span title="{{ statuses[n.status].label }}">{{ statuses[n.status].icon }}</span>{% endif %}
        <span class="nb-date">{{ n.updated | date: '%b %d, %Y' }}</span>
      </span>
    </li>
  {% endfor %}
</ul>
<p class="nb-empty" id="nb-empty" hidden>No notes match.</p>

<script id="nb-data" type="application/json">
  { "graph": {{ site.data.notebook_graph | jsonify }}, "categories": {{ cats | jsonify }} }
</script>
{% assign d3 = site.third_party_libraries.d3 %}{% assign d3_url = d3.url.js | replace: '{{version}}', d3.version %}
<script defer src="{{ d3_url }}" integrity="{{ d3.integrity.js }}" crossorigin="anonymous"></script>
<script defer src="{{ '/assets/js/notebook-graph.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/notebooks.js' | relative_url }}"></script>
