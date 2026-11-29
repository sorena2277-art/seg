// Offline cache: static files + model parts are cached after the first load (HTML is network-first).
const CACHE = 'seg-v1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(self.clients.claim()));
self.addEventListener('fetch', e => {
  const r = e.request;
  if (r.method !== 'GET' || new URL(r.url).origin !== location.origin) return;
  const isPage = r.mode === 'navigate' || r.url.endsWith('index.html') || r.url.endsWith('core.js');
  e.respondWith((async () => {
    const c = await caches.open(CACHE);
    if (isPage) { try { const n = await fetch(r); if (n.ok) c.put(r, n.clone()); return n; } catch (_) { return (await c.match(r)) || Response.error(); } }
    const hit = await c.match(r); if (hit) return hit;
    const n = await fetch(r); if (n.ok) c.put(r, n.clone()); return n;
  })());
});
