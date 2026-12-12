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
      .replace("nnWorker: 'gpu-b10'}", "nnWorker: 'gpu-b10', globalIn: 19}")
      .replace("$('turnDot').className = 'stoneDot black';", "$('turnDot').className = 'stoneDot ' + (side === 1 ? 'black' : 'white');")
      .replace("    if (S.cursor !== S.moves.length) { S.moves = S.moves.slice(0, S.cursor); S.redo = []; }\n    if (S.gameOver) return null;",
               "    if (S.gameOver && S.cursor === S.moves.length) return null;\n    if (S.cursor !== S.moves.length) { S.moves = S.moves.slice(0, S.cursor); S.redo = []; S.gameOver = false; }")
      .replace("    S.last = {x: m.x, y: m.y}; S.gameOver = false;\n    S.turn = currentSide(); updateAll(); maybeAI();",
               "    S.last = {x: m.x, y: m.y}; S.gameOver = false;\n    const rw = winAt(m.x, m.y, m.c);\n    if (rw.five) { S.gameOver = true; setStatus('<b>' + (m.c === 1 ? '黑棋' : '白棋') + '五连</b> · ' + S.moves.length + ' 手'); toast((m.c === 1 ? '黑棋' : '白棋') + '获胜'); }\n    else if (S.moves.length >= N * N) { S.gameOver = true; setStatus('棋盘已满 · 和棋'); }\n    S.turn = currentSide(); updateAll(); maybeAI();")
      .replace("const TOTAL = B10 ? 14466254 : 97489810, N = B10 ? 0 : 8;", "const TOTAL = B10 ? 14466254 : 97489810, PARTS = B10 ? 0 : 8;")
      .replace("!isLocal && N > 0", "!isLocal && PARTS > 0")
      .replace("for (let i = 0; i < N; i++) {\n              const r = await fetch(base", "for (let i = 0; i < PARTS; i++) {\n              const r = await fetch(base")
      .replace("        if (!buf) {\n          const res = await fetch(url);",
               "        if (!buf && !isLocal && B10) {\n          try {\n            const r = await fetch(SINGLE, {signal: AbortSignal.timeout(12000)});\n            if (r.ok) { const ab = await r.arrayBuffer(); if (ab.byteLength === TOTAL) { buf = new Uint8Array(ab); idbPut(buf.buffer); } }\n          } catch (_) {}\n        }\n        if (!buf) {\n          const res = await fetch(url);");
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
