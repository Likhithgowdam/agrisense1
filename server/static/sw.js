// AgriSense service worker: keeps the app shell on the phone so it opens without signal.
// Live data (/api) always comes from the server; only the last field map and plots are kept as a fallback.
const SHELL = 'agrisense-shell-v5', DATA = 'agrisense-data-v1';
const SHELL_FILES = ['/', '/static/fonts/archivo.woff2', '/static/chart.umd.min.js', '/static/leaflet.js', '/static/leaflet.css',
                     '/static/icon-192.png', '/manifest.webmanifest'];
const KEEP_API = ['/api/boot', '/api/boot/weather', '/api/health/map', '/api/plots', '/api/health/followups', '/api/health/warnings'];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(SHELL).then(c => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => ![SHELL, DATA].includes(k)).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const req = e.request, url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== location.origin) return;     // uploads, reviews and map tiles go straight to the network
  if (req.mode === 'navigate' && url.pathname !== '/') return;             // reports, downloads and unknown addresses are not the app page
  if (req.mode === 'navigate') {                                          // the page: saved copy at once, the newest one fetched behind it
    const fresh = fetch(req).then(async r => {
      const html = await r.clone().text();
      if (!r.ok || !html.includes('id="chP-check"')) return r;            // not our page (e.g. the host's "waking up" screen): never save it
      const s = await caches.open(SHELL), old = await s.match('/');
      const changed = old && (await old.text()) !== html;
      await s.put('/', new Response(html, {headers: {'Content-Type': 'text/html; charset=utf-8'}}));
      if (changed) (await self.clients.matchAll({type: 'window'})).forEach(c => c.postMessage('new-version'));
      return r;
    });
    e.waitUntil(fresh.catch(() => {}));
    e.respondWith(caches.match('/').then(hit => hit || fresh));
    return;
  }
  if (url.pathname.startsWith('/static/')) {                              // scripts, styles, icons: cached copy now, refresh behind it
    e.respondWith(caches.match(req).then(hit => {
      const net = fetch(req).then(r => { if (r.ok) { const c = r.clone(); caches.open(SHELL).then(s => s.put(req, c)); } return r; });
      return hit || net;
    }));
    return;
  }
  if (KEEP_API.includes(url.pathname)) {                                  // field data: live, last good copy when offline
    e.respondWith(fetch(req).then(r => { if (r.ok) { const c = r.clone(); caches.open(DATA).then(s => s.put(req, c)); } return r; })
      .catch(() => caches.match(req).then(hit => hit || new Response(JSON.stringify({detail: 'Offline and no saved copy yet'}),
        {status: 503, headers: {'Content-Type': 'application/json'}}))));
  }
});
