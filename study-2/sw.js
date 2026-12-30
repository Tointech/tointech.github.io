/* Static package only: keeps the page and its images, so that a dropped connection or a reload without internet does not stop the work.
   Pages and data come from the network first (a new package is seen at once); images never change under the same name, so the kept copy is used first. */
'use strict';
const BOX = 'quest-' + self.registration.scope;
self.addEventListener('install', e => { self.skipWaiting(); e.waitUntil(caches.open(BOX).then(c => c.addAll(['./', 'app.css', 'core.js', 'profile.js', 'data.js', 'offline.js', 'annot.js']))); });
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || !u.href.startsWith(self.registration.scope)) return;
  const name = u.origin + u.pathname, img = u.pathname.includes('/img/');
  const net = async () => { const r = await fetch(e.request); if (r.ok) { const c = r.clone(); e.waitUntil(caches.open(BOX).then(b => b.put(name, c)).catch(() => {})); } return r; };
  e.respondWith((async () => {
    const kept = () => caches.open(BOX).then(b => b.match(name));
    if (img) return await kept() || net();
    try { return await net(); } catch (x) { const k = await kept(); if (k) return k; throw x; }
  })());
});
