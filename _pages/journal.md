---
layout: page
permalink: /journal/
title: journal
nav: true
nav_order: 4
---

{% assign entries = site.journal | sort: "date" | reverse %}
{% if entries.size > 0 %}

<ul class="cv-list">
  {% for entry in entries %}
    <li>
      <a href="{{ entry.url | relative_url }}">{{ entry.title }}</a>
      <span class="cv-date">{{ entry.date | date: '%b %d, %Y' }}</span>
    </li>
  {% endfor %}
</ul>
{% else %}
No entries yet.
{% endif %}
