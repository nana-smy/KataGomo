p='docs/wasm/index.html'
s=open(p).read()
if "nnWorker: 'onnx'" not in s:
    s=s.replace("worker = new Worker('engine-worker.js?v=23');", "worker = new Worker('engine-worker.js?v=24');")
    s=s.replace("setLoad('正在装载 KataGomo', '下载权重 0 / 93 MB', 5);", "setLoad('正在装载 KataGomo', '下载权重 0 / 14 MB', 5);")
    s=s.replace("        const url = 'dist/tworule_20x_b18.bin.gz';", "        const B10 = true;\n        const url = B10 ? 'dist/b10.txt.gz' : 'dist/tworule_20x_b18.bin.gz';")
    s=s.replace("        const TOTAL = 97489810, N = 8;", "        const TOTAL = B10 ? 14466254 : 97489810, N = B10 ? 0 : 8;")
    s=s.replace("        if (!buf && !isLocal) {", "        if (!buf && !isLocal && N > 0) {")
    s=s.replace("$('nnBadge').textContent = S.backend === 'WEBGPU' ? 'WEBGPU' : 'EIGEN';\n        $('nnBadge').classList.toggle('live', S.backend === 'WEBGPU');", "$('nnBadge').textContent = S.backend === 'ONNX' ? 'NANO' : (S.backend === 'WEBGPU' ? 'WEBGPU' : 'EIGEN');\n        $('nnBadge').classList.toggle('live', S.backend === 'ONNX' || S.backend === 'WEBGPU');")
    s=s.replace("worker.postMessage({type: 'init', model: 'dist/tworule_20x_b18.bin.gz', cfg: 'dist/gtp-wasm.cfg', board: N, threads: S.threads, modelBuffer: buf});", "worker.postMessage({type: 'init', model: 'dist/b10.txt.gz', cfg: 'dist/gtp-wasm.cfg', board: N, threads: S.threads, modelBuffer: S.modelBuffer, modelIsText: true, nnWorker: 'onnx'});")
    open(p,'w').write(s)
