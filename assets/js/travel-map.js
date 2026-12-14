// Route map on trip pages (_layouts/travel.liquid): numbered stops joined by a line.
// Clicking a stop, on the map or in the list below it, zooms to it; clicking it again shows the whole route.
(function () {
  var box = document.querySelector(".trip-map");
  var buttons = Array.from(document.querySelectorAll(".trip-stops button"));
  if (!box || !buttons.length || typeof L === "undefined") return;

  var points = buttons.map(function (b) {
    return [Number(b.dataset.lat), Number(b.dataset.lon)];
  });
  var calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // The wheel scrolls the page; zoom with the buttons, a double click or a pinch
  var map = L.map(box, { scrollWheelZoom: false });
  var active = -1;

  // Land shapes sit under the street map, so the route still has a background if the tiles cannot load
  map.createPane("land").style.zIndex = 150;
  fetch(box.dataset.land)
    .then(function (r) {
      return r.json();
    })
    .then(function (land) {
      L.geoJSON(land, { pane: "land", interactive: false, style: { color: "#8a9a8a", weight: 1, fillColor: "#f2efe6", fillOpacity: 1 } }).addTo(map);
    })
    .catch(function () {});
  L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
  }).addTo(map);

  if (points.length > 1) L.polyline(points, { color: "#1a5fb4", weight: 3, dashArray: "6 6", interactive: false }).addTo(map);

  var pins = points.map(function (p, i) {
    var name = buttons[i].textContent;
    var label = document.createElement("span");
    label.textContent = name;
    return L.marker(p, {
      icon: L.divIcon({ className: "trip-pin", html: String(i + 1), iconSize: [28, 28] }),
      alt: name,
    })
      .bindTooltip(label, { permanent: true, direction: "top", offset: [0, -14] })
      .on("click", function () {
        select(i);
      })
      .addTo(map);
  });

  function showAll(animate) {
    map.fitBounds(points, { padding: [55, 55], maxZoom: 11, animate: animate });
  }

  function select(i) {
    active = active === i ? -1 : i;
    buttons.forEach(function (b, j) {
      b.setAttribute("aria-pressed", String(j === active));
      pins[j].getElement().classList.toggle("active", j === active);
    });
    if (active < 0) showAll(!calm);
    else map.flyTo(points[active], 11, { animate: !calm, duration: 1 });
  }

  buttons.forEach(function (b, i) {
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", function () {
      select(i);
    });
  });
  showAll(false);
  map.on("resize", function () {
    if (active < 0) showAll(false);
  });
})();
