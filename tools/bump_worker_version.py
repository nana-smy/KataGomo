import pathlib, re
p = pathlib.Path('docs/wasm/index.html')
s = p.read_text()
s = re.sub(r"engine-worker\.js\?v=[^\"']*", 'engine-worker.js?v=20261211h', s)
p.write_text(s)
print('worker cache key updated')
