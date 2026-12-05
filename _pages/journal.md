---
layout: page
permalink: /journal/
title: journal
nav: true
nav_order: 4
---

{% assign entries = site.journal | sort: "date" | reverse %}
{% assign all_tags = entries | map: "tags" | join: "," | split: "," | uniq | sort %}

{% if entries.size > 0 %}

{% if all_tags.size > 0 %}

<p class="journal-tags">
  <a href="#" data-tag="" class="active">all</a>
  {% for tag in all_tags %}
    &middot; <a href="#{{ tag | slugify }}" data-tag="{{ tag | slugify }}"><i class="fa-solid fa-hashtag fa-xs"></i>{{ tag }}</a>
  {% endfor %}
</p>
{% endif %}

<ul class="cv-list journal-list">
  {% for entry in entries %}
    {% capture entry_tags %}{% for tag in entry.tags %} {{ tag | slugify }}{% endfor %}{% endcapture %}
    <li data-tags="{{ entry_tags | strip }}">
      <span>
        <a href="{{ entry.url | relative_url }}">{{ entry.title }}</a>
        {% for tag in entry.tags %}<span class="journal-tag">#{{ tag }}</span>{% endfor %}
      </span>
      <span class="cv-date">{{ entry.date | date: '%b %d, %Y' }}</span>
    </li>
  {% endfor %}
</ul>

<script>
  (function () {
    var links = document.querySelectorAll(".journal-tags a");
    var items = document.querySelectorAll(".journal-list li");
    function show() {
      var tag = decodeURIComponent(location.hash.slice(1));
      links.forEach(function (a) {
        a.classList.toggle("active", a.dataset.tag === tag);
      });
      items.forEach(function (li) {
        li.style.display = !tag || (" " + li.dataset.tags + " ").indexOf(" " + tag + " ") > -1 ? "" : "none";
      });
    }
    window.addEventListener("hashchange", show);
    links.forEach(function (a) {
      if (!a.dataset.tag)
        a.addEventListener("click", function (e) {
          e.preventDefault();
          history.pushState("", document.title, location.pathname);
          show();
        });
    });
    show();
  })();
</script>

{% else %}
No entries yet.
{% endif %}
