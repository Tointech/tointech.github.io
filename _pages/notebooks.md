---
layout: notebook-book
description: A comprehensive, linked notebook on AI, from the mathematics to machine learning to the systems that run it.
permalink: /notebooks/
title: notebook
nav: true
nav_order: 5
---

{% assign notes = site.notebooks %}
{% assign book = site.data.notebook_book %}
{% assign cats = site.data.notebooks.categories %}
{% assign statuses = site.data.notebooks.statuses %}
{% assign total = 0 %}{% for part in book %}{% assign total = total | plus: part.count %}{% endfor %}

<header class="post-header nb-book-header">
  <h1 class="post-title">{{ site.data.notebooks.book_title | default: 'AI Notebook' }}</h1>
</header>

<div class="nb-top">
  <aside class="nb-cats">
    <a href="#" class="nb-cat active" data-filter="">All notes <span class="nb-count">{{ total }}</span></a>
    {% for part in book %}
      <a href="#{{ part.key }}" class="nb-cat" data-filter="{{ part.key }}">
        <span class="nb-dot" style="--c: {{ part.color }}; --cd: {{ part.color_dark }}"></span><span class="nb-part-num">{{ part.num }}</span>{{ part.label }}
        <span class="nb-count">{{ part.count }}</span>
      </a>
      {% for ch in part.chapters %}
        <a href="#{{ ch.filter }}" class="nb-cat nb-sub" data-filter="{{ ch.filter }}">
          <span class="nb-ch-num">{{ ch.num }}</span>{{ ch.title }} <span class="nb-count">{{ ch.count }}</span>
        </a>
      {% endfor %}
    {% endfor %}
  </aside>

  <div class="nb-graph" id="nb-graph" aria-label="Graph of linked notes">
    <div class="nb-tip" id="nb-tip" hidden></div>
    <div class="nb-graph-tools">
      <button type="button" class="nb-graph-btn" id="nb-expand" title="Bigger graph" aria-pressed="false"><i class="fa-solid fa-expand"></i></button>
      <button type="button" class="nb-graph-btn" id="nb-gear" title="Graph settings" aria-expanded="false" aria-controls="nb-controls"><i class="fa-solid fa-sliders"></i></button>
    </div>
    <form class="nb-controls" id="nb-controls" hidden>
      <label>Spacing <input type="range" name="distance" min="20" max="220" step="5"></label>
      <label>Repulsion <input type="range" name="repel" min="20" max="700" step="10"></label>
      <label>Group by part <input type="range" name="group" min="0" max="0.4" step="0.02"></label>
      <label>Node size <input type="range" name="size" min="0.4" max="2" step="0.1"></label>
      <label>Text size <input type="range" name="text" min="0.6" max="1.6" step="0.1"></label>
      <label>Labels
        <select name="labels">
          <option value="auto">auto (zoom in for more)</option>
          <option value="all">all</option>
          <option value="hubs">hubs only</option>
          <option value="none">none</option>
        </select>
      </label>
      <label class="nb-check"><input type="checkbox" name="seeds"> 🌱 seeds (not written yet)</label>
      <label class="nb-check"><input type="checkbox" name="ghosts"> links to missing notes</label>
      <label class="nb-check"><input type="checkbox" name="hubLinks"> faint lines to hubs</label>
      <button type="button" class="nb-reset" id="nb-reset">Reset</button>
    </form>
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
    {% for s in statuses %}<span title="{{ s[1].label }}">{{ s[1].icon }} {{ s[1].short | default: s[0] }}</span>{% endfor %}
    {% assign rv = site.data.notebooks.read %}<span title="{{ rv.label }}">{{ rv.icon }} {{ rv.short }}</span>
  </span>
</div>

<div class="nb-prog-wrap">
  <button type="button" class="nb-prog" id="nb-progress" aria-expanded="false" aria-controls="nb-history" title="Your reading progress, saved in this browser. Click for your history." hidden>
    <span class="nb-prog-label">{{ site.data.notebooks.book_icon_svg }} Your progress</span>
    <span class="nb-prog-bar" id="nb-prog-bar"></span>
    <span class="nb-prog-count" id="nb-prog-count"></span>
    <i class="fa-solid fa-chevron-down nb-prog-chev"></i>
  </button>
  <div class="nb-history" id="nb-history" hidden></div>
</div>

<div class="nb-book" id="nb-list">
  {% for part in book %}
    <section class="nb-part" data-part="{{ part.key }}">
      <h2 class="nb-part-title">
        <span class="nb-dot" style="--c: {{ part.color }}; --cd: {{ part.color_dark }}"></span>
        <span class="nb-part-num">Part {{ part.num }}</span>
        {% if part.hub %}<a href="{{ part.hub.url | relative_url }}">{{ part.label }}</a>{% else %}{{ part.label }}{% endif %}
      </h2>
      {% for ch in part.chapters %}
        <div class="nb-chapter">
          <h3 class="nb-toc-row nb-chapter-title">
            <span class="nb-toc-num">{{ ch.num }}</span><a href="#{{ ch.filter }}">{{ ch.title }}</a>
          </h3>
          <ul class="nb-entries">
            {% for e in ch.entries %}
              {% assign st = statuses[e.status] %}
              <li data-key="{{ ch.filter }}" data-text="{{ e.text | escape }}"{% unless e.status == 'seed' %} data-review-url="{{ e.url }}"{% endunless %} class="nb-toc-row nb-depth-{{ e.depth }}{% if e.status == 'seed' %} nb-seed{% endif %}">
                <span class="nb-toc-num">{{ e.num }}</span>
                <a href="{{ e.url | relative_url }}">{{ e.title }}</a>
                <span class="nb-toc-dots"></span>
                {% if st %}<span class="nb-toc-status" title="{{ st.label }}">{{ st.icon }}</span>{% endif %}
                <span class="nb-date">{{ e.updated | date: '%b %d, %Y' }}</span>
              </li>
            {% endfor %}
          </ul>
        </div>
      {% endfor %}
    </section>
  {% endfor %}
</div>
<p class="nb-empty" id="nb-empty" hidden>No notes match.</p>

<script id="nb-data" type="application/json">
  { "graph": {{ site.data.notebook_graph | jsonify }}, "categories": {{ cats | jsonify }} }
</script>
{% assign d3 = site.third_party_libraries.d3 %}{% assign d3_url = d3.url.js | replace: '{{version}}', d3.version %}
<script defer src="{{ d3_url }}" integrity="{{ d3.integrity.js }}" crossorigin="anonymous"></script>
<script defer src="{{ '/assets/js/notebooks.js' | relative_url }}"></script>
<script defer src="{{ '/assets/js/notebook-review.js' | relative_url }}"></script>
