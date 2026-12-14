---
layout: page
permalink: /travel/
title: travel
description: Places I have been, and what I remember of them.
nav: true
nav_order: 6
---

{% assign trips = site.travel | sort: "date" | reverse %}
{% if trips.size > 0 %}

<div class="trip-grid">
  {% for trip in trips %}
    <a class="trip-card" href="{{ trip.url | relative_url }}">
      {% include travel/picture.liquid trip=trip file=trip.cover alt=trip.cover_alt sizes="(max-width: 576px) 95vw, 450px" %}
      <span class="trip-card-title">{{ trip.title }}</span>
      <span class="trip-card-meta">{{ trip.place }} &middot; {{ trip.date | date: "%B %Y" }}</span>
    </a>
  {% endfor %}
</div>

{% else %}
No trips yet.
{% endif %}
