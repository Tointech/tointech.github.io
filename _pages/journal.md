---
layout: page
permalink: /journal/
title: journal
nav: true
nav_order: 5
---

{% assign entries = site.journal | sort: "date" | reverse %}
{% assign all_tags = entries | map: "tags" | join: "," | split: "," | uniq | sort %}
{% assign known = site.data.journal | map: "key" %}

{% if entries.size > 0 %}

<nav class="journal-cats" aria-label="Categories">
  <a href="#" data-cat="" class="active">all <span class="journal-count">{{ entries.size }}</span></a>
  {% for cat in site.data.journal %}
    {% assign in_cat = entries | where: "category", cat.key %}
    {% if in_cat.size > 0 %}
      <a href="#{{ cat.key }}" data-cat="{{ cat.key }}">{{ cat.label }} <span class="journal-count">{{ in_cat.size }}</span></a>
    {% endif %}
  {% endfor %}
</nav>

{% if all_tags.size > 0 %}

<p class="journal-tags">
  {% for tag in all_tags %}<a href="#{{ tag | slugify }}" data-tag="{{ tag | slugify }}"><i class="fa-solid fa-hashtag fa-xs"></i>{{ tag }}</a> {% endfor %}
</p>
{% endif %}

{% for cat in site.data.journal %}
{% assign in_cat = entries | where: "category", cat.key %}
{% if in_cat.size > 0 %}

<section class="journal-section" data-cat="{{ cat.key }}">
  <h2>{{ cat.label }}</h2>
  <p class="journal-section-desc">{{ cat.description }}</p>
  {% include journal-list.liquid entries=in_cat %}
</section>
{% endif %}
{% endfor %}

{% comment %} Entries with no category, or a misspelt one, are still listed {% endcomment %}
{% assign others = "" | split: "" %}
{% for entry in entries %}
{% unless known contains entry.category %}{% assign others = others | push: entry %}{% endunless %}
{% endfor %}
{% if others.size > 0 %}

<section class="journal-section" data-cat="">
  <h2>other</h2>
  {% include journal-list.liquid entries=others %}
</section>
{% endif %}

<script>
  // The address holds the filter: #category, #tag or #category/tag
  (function () {
    var cats = Array.from(document.querySelectorAll(".journal-cats a"));
    var tags = Array.from(document.querySelectorAll(".journal-tags a"));
    var sections = Array.from(document.querySelectorAll(".journal-section"));
    var state = { cat: "", tag: "" };

    function has(li, tag) {
      return (" " + li.dataset.tags + " ").indexOf(" " + tag + " ") > -1;
    }
    function read() {
      state = { cat: "", tag: "" };
      decodeURIComponent(location.hash.slice(1))
        .split("/")
        .forEach(function (part) {
          if (!part) return;
          if (cats.some((a) => a.dataset.cat === part)) state.cat = part;
          else if (tags.some((a) => a.dataset.tag === part)) state.tag = part;
        });
      show();
    }
    function show() {
      var inCat = [];
      sections.forEach(function (s) {
        var open = !state.cat || s.dataset.cat === state.cat;
        var shown = 0;
        s.querySelectorAll("li").forEach(function (li) {
          if (open) inCat.push(li);
          var ok = open && (!state.tag || has(li, state.tag));
          li.style.display = ok ? "" : "none";
          if (ok) shown++;
        });
        s.hidden = !shown;
      });
      cats.forEach((a) => a.classList.toggle("active", a.dataset.cat === state.cat));
      tags.forEach(function (a) {
        a.classList.toggle("active", a.dataset.tag === state.tag);
        // Offer only the tags used in the open category
        a.hidden = !inCat.some((li) => has(li, a.dataset.tag));
      });
    }
    function go(cat, tag) {
      var hash = [cat, tag].filter(Boolean).join("/");
      history.pushState("", document.title, location.pathname + (hash ? "#" + hash : ""));
      read();
    }
    cats.forEach(function (a) {
      a.addEventListener("click", function (e) {
        e.preventDefault();
        go(a.dataset.cat, "");
      });
    });
    tags.forEach(function (a) {
      a.addEventListener("click", function (e) {
        e.preventDefault();
        // A second click on the same tag clears it
        go(state.cat, state.tag === a.dataset.tag ? "" : a.dataset.tag);
      });
    });
    window.addEventListener("hashchange", read);
    window.addEventListener("popstate", read);
    read();
  })();
</script>

{% else %}
No entries yet.
{% endif %}
