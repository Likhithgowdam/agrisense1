// AgriSense service worker: keeps the app shell on the phone so it opens without signal.
// Live data (/api) always comes from the server; only the last field map and plots are kept as a fallback.
const SHELL = 'agrisense-shell-v2', DATA = 'agrisense-data-v1';
const SHELL_FILES = ['/', '/static/chart.umd.min.js', '/static/leaflet.js', '/static/leaflet.css',
                     '/static/icon-192.png', '/manifest.webmanifest'];
const KEEP_API = ['/api/health/map', '/api/plots', '/api/health/followups', '/api/health/warnings'];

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
  if (req.mode === 'navigate') {                                          // the page: newest from the server, cached copy without signal
    e.respondWith(fetch(req).then(r => { const c = r.clone(); caches.open(SHELL).then(s => s.put('/', c)); return r; })
      .catch(() => caches.match('/')));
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
