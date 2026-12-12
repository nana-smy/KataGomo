/* Cross-Origin Isolation + b10 GPU hotfix service worker. */
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (event) => event.waitUntil(self.clients.claim()));
async function handle(req, url) {
  let target = req;
  if (url.pathname.endsWith('/engine-worker.js') && url.searchParams.get('v') === '30') {
    target = new Request(new URL('engine-worker.js?v=31', url).href, {cache:'reload', credentials:'same-origin'});
  }
  const response = await fetch(target);
  const headers = new Headers(response.headers);
  headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
  headers.set('Cross-Origin-Opener-Policy', 'same-origin');
  headers.set('Cross-Origin-Resource-Policy', 'same-origin');
  headers.delete('content-length');
  if (url.pathname.endsWith('/katago-b10gpu.html')) {
    let text = await response.text();
    text = text
      .replace("S.backend === 'ONNX' ? 'NANO' : (S.backend === 'WEBGPU' ? 'WEBGPU' : 'EIGEN')",
               "S.backend === 'ONNX' ? 'NANO' : (S.backend === 'WEBGPU-B10' ? 'B10 GPU' : (S.backend === 'WEBGPU' ? 'WEBGPU' : 'EIGEN'))")
      .replace("S.backend === 'ONNX' || S.backend === 'WEBGPU'",
               "S.backend === 'ONNX' || S.backend === 'WEBGPU' || S.backend === 'WEBGPU-B10'")
      .replace("'WEBGPU' ? 'WebGPU' : '本地估计'", "'WEBGPU' || S.backend === 'WEBGPU-B10' ? 'WebGPU' : '本地估计'")
      .replace("nnWorker: 'gpu-b10'}", "nnWorker: 'gpu-b10', globalIn: 19}");
    return new Response(text, {status: response.status, statusText: response.statusText, headers});
  }
  return new Response(response.body, {status: response.status, statusText: response.statusText, headers});
}
self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(handle(req, url).catch(() => fetch(req)));
});
