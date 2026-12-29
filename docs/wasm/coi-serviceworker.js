/* KataGomo service worker: COOP/COEP header injection + offline app-shell cache. */
const KG_CACHE = 'kg-offline-v7';
const KG_CORE = ['./b10gpu.html', './manifest.webmanifest', './icon-192.png', './icon-512.png', './icon-maskable-512.png', './apple-touch-icon.png'];

function withCOI(res) {
  const headers = new Headers(res.headers);
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Resource-Policy', 'cross-origin');
  return new Response(res.body, {status: res.status, statusText: res.statusText, headers});
}

async function putResponse(req, res) {
  if (!res || !res.ok || res.type !== 'basic' || req.method !== 'GET') return;
  try { const c = await caches.open(KG_CACHE); await c.put(req, res.clone()); } catch (_) {}
}

self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil(caches.open(KG_CACHE).then(c => Promise.all(KG_CORE.map(u => c.add(u).catch(() => {})))));
});
self.addEventListener('activate', e => {
  e.waitUntil((async () => {
    const keys = await caches.keys();
    await Promise.all(keys.filter(k => k.startsWith('kg-offline-') && k !== KG_CACHE).map(k => caches.delete(k)));
    await self.clients.claim();
  })());
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.cache === 'only-if-cached' && req.mode !== 'same-origin') return;
  e.respondWith((async () => {
    let url;
    try { url = new URL(req.url); } catch (_) { return withCOI(await fetch(req)); }
    if (req.method !== 'GET' || url.origin !== self.location.origin) return withCOI(await fetch(req));
    const path = url.pathname;
    const isHTML = req.mode === 'navigate' || path.endsWith('.html') || path.endsWith('/');
    const isWeight = /\/dist\/|\.wasm($|\?)/.test(path) || /\.(gz|bin|onnx)$/.test(path);
    if (isHTML) {
      try {
        const res = await fetch(req);
        await putResponse(req, res);
        return withCOI(res);
      } catch (_) {
        let hit = await caches.match(req, {ignoreSearch: true});
        if (!hit && path.endsWith('/b10gpu.html')) hit = await caches.match('./b10gpu.html');
        if (hit) return withCOI(hit);
        throw _;
      }
    }
    if (isWeight) {
      const hit = await caches.match(req);
      if (hit) return withCOI(hit);
      const res = await fetch(req);
      await putResponse(req, res);
      return withCOI(res);
    }
    // Static scripts, styles, icons and manifest: serve cached copy quickly, refresh in background.
    const hit = await caches.match(req);
    const net = fetch(req).then(async res => { await putResponse(req, res); return res; });
    if (hit) { net.catch(() => {}); return withCOI(hit); }
    try {
      const res = await net;
      return withCOI(res);
    } catch (err) {
      const fallback = await caches.match(req, {ignoreSearch: true});
      if (fallback) return withCOI(fallback);
      throw err;
    }
  })());
});
