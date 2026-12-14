---
title: Sample trip
place: Place, Country
date: 2026-12-01
days: 3
cover: cover.jpg
cover_alt: Placeholder cover photo
stops: # points on the route map, in order; remove this list for a trip without a map
  - { name: Stop 1, lat: 21.03, lon: 105.85 }
  - { name: Stop 2, lat: 20.25, lon: 105.97 }
  - { name: Stop 3, lat: 20.95, lon: 107.08 }
---

_This is a placeholder. All text, photos and map points below are examples to show the layout._

Open with two or three sentences: why you went, who you went with, and what you expected before you arrived.

## Day 1: arriving

A short paragraph about the first day. One clear detail, such as a smell, a conversation or a wrong turn, says more than a list of every stop.

{% include travel/photos.liquid files="01.jpg | 02.jpg" captions="Two photos side by side | Each with a short caption" %}

## Day 2: the long walk

Write about the main day here. A single photo takes the full width, so keep that for the best one.

{% include travel/photos.liquid files="03.jpg" captions="One photo at full width" %}

Something that went wrong, or that surprised you, fits well here.

{% include travel/photos.liquid files="04.jpg | 05.jpg | 06.jpg" captions="Three upright photos | in one row | for phone pictures" shape="portrait" %}

## Day 3: going home

Close with what stayed with you after the trip. Two or three sentences are enough.
